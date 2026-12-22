"""Zero-dependency local HTTP server for the 1890s Riggs Baseline Inference & Reviewer App.

Runs on pure Python 3.12+ standard library (`http.server.ThreadingHTTPServer`) so
any community operator or non-programmer reviewer can launch and operate it locally
without FastAPI, cloud accounts, or shell scripting:

    python -m reviewer --graph-dir data/lexicon_graph --state-dir lexgym_runs/review_state --port 8765

Routes:
  GET  /                         -> Local web UI (1890s Baseline Inference + Cited Dictionary + Reviewer + Export)
  GET  /api/status               -> Entry counts, active inference backend, attribution notice
  GET  /api/search?q=...         -> Search cited dictionary entries (raw transcription beside normalized form)
  GET  /api/entry/<entry_id>     -> Inspect entry, citations, variants, and non-consensus review history
  POST /api/infer                -> Run 1890s Baseline Inference (offline Level 1 or optional live OpenAI-compatible/Tinker endpoint)
  POST /api/check-morphology     -> Run Riggs 1890 executable morphology & orthography rule checker
  POST /api/review               -> Submit review action (accept/correct/add_variant/mark_historical/restrict/reject/defer/explain)
  POST /api/withdraw             -> Permanently withdraw an entry via tombstone & quarantine dependent checkpoints
  POST /api/export               -> Export policy-permitted bundle with SHA-256 checksums
  GET  /api/dependencies         -> List registered checkpoints / artifacts and quarantine status
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from reviewer.inference import ATTRIBUTION_1890, Baseline1890Engine
from reviewer.store import REVIEW_ACTIONS, ReviewStore, ReviewerError

STATIC_DIR = Path(__file__).parent / "static"


def create_server(
    *,
    graph_dir: Path,
    state_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    endpoint_url: str | None = None,
    api_key: str | None = None,
    model_id: str | None = None,
) -> ThreadingHTTPServer:
    store = ReviewStore(graph_dir=graph_dir, state_dir=state_dir)
    engine = Baseline1890Engine(
        graph_dir=graph_dir,
        review_store=store,
        endpoint_url=endpoint_url,
        api_key=api_key,
        model_id=model_id,
    )

    class ReviewerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep logs free of sensitive query/review text
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if route in ("/", "/index.html"):
                html_path = STATIC_DIR / "index.html"
                raw = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if route == "/api/status":
                self._send_json(
                    {
                        "status": "ok",
                        "dakota_entries": len(engine.dakota),
                        "english_entries": len(engine.english),
                        "headword_keys": len(engine.by_plain),
                        "live_endpoint_configured": bool(engine.endpoint_url),
                        "live_model_id": engine.model_id if engine.endpoint_url else None,
                        "review_actions": list(REVIEW_ACTIONS),
                        "attribution": ATTRIBUTION_1890,
                        "graph_dir": str(graph_dir),
                        "state_dir": str(state_dir),
                    }
                )
                return

            if route == "/api/search":
                q = (qs.get("q") or [""])[0]
                limit = int((qs.get("limit") or ["25"])[0])
                hits = store.search(q, limit=min(max(1, limit), 100))
                self._send_json({"query": q, "count": len(hits), "results": hits})
                return

            if route.startswith("/api/entry/"):
                eid = urllib.parse.unquote(route[len("/api/entry/"):])
                try:
                    self._send_json(store.inspect_entry(eid))
                except ReviewerError as exc:
                    self._send_json({"error": str(exc)}, status=404)
                return

            if route == "/api/dependencies":
                self._send_json({"artifacts": store.list_artifact_dependencies()})
                return

            self._send_json({"error": f"Unknown route: {route}"}, status=404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON body: {exc}"}, status=400)
                return

            if route == "/api/infer":
                try:
                    res = engine.infer(
                        task=str(body.get("task", "gloss")),
                        query=str(body.get("query", "")),
                        pos=str(body.get("pos", "")),
                        level=int(body.get("level", 1)),
                        use_live_model=bool(body.get("use_live_model", False)),
                    )
                    self._send_json(res)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if route == "/api/check-morphology":
                form = str(body.get("form", ""))
                family = body.get("family")
                self._send_json(engine.check_morphology(form, family=family))
                return

            if route == "/api/review":
                try:
                    rec = store.submit_review(
                        entry_id=str(body.get("entry_id", "")),
                        action=str(body.get("action", "")),
                        reviewer_id=str(body.get("reviewer_id", "")),
                        proposed_gloss=body.get("proposed_gloss"),
                        variant_form=body.get("variant_form"),
                        prompt_text=body.get("prompt_text"),
                        model_attempt=body.get("model_attempt"),
                        narrative_correction=body.get("narrative_correction"),
                        reason=body.get("reason"),
                        downstream_permissions=body.get("downstream_permissions"),
                        retain_narrative=bool(body.get("retain_narrative", False)),
                    )
                    self._send_json(rec, status=201)
                except ReviewerError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if route == "/api/withdraw":
                try:
                    res = store.withdraw_entry(
                        str(body.get("entry_id", "")),
                        reviewer_id=str(body.get("reviewer_id", "custodian")),
                        reason=str(body.get("reason", "Withdrawn by custodian")),
                    )
                    self._send_json(res)
                except ReviewerError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if route == "/api/export":
                export_name = str(body.get("export_name", "permitted_export")).strip()
                safe_name = "".join(ch for ch in export_name if ch.isalnum() or ch in ("-", "_")) or "permitted_export"
                export_dir = state_dir / "exports" / safe_name
                manifest = store.export_permitted(export_dir)
                self._send_json({"export_dir": str(export_dir), "manifest": manifest})
                return

            self._send_json({"error": f"Unknown route: {route}"}, status=404)

    server = ThreadingHTTPServer((host, port), ReviewerHandler)
    server.store = store  # type: ignore[attr-defined]
    server.engine = engine  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local 1890s Riggs Baseline Inference & Reviewer App.")
    ap.add_argument("--graph-dir", default="data/lexicon_graph", help="Directory with dakota_entries.jsonl / english_entries.jsonl")
    ap.add_argument("--state-dir", default="lexgym_runs/review_state", help="Local directory for review history & exports")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--endpoint-url", default=os.environ.get("LEXGYM_INFERENCE_BASE_URL"))
    ap.add_argument("--model-id", default=os.environ.get("LEXGYM_INFERENCE_MODEL"))
    args = ap.parse_args(argv)

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    endpoint_url = args.endpoint_url or os.environ.get("LEXGYM_INFERENCE_BASE_URL")
    model_id = args.model_id or os.environ.get("LEXGYM_INFERENCE_MODEL")

    graph_dir = Path(args.graph_dir)
    if not (graph_dir / "dakota_entries.jsonl").is_file():
        print(f"ERROR: {graph_dir / 'dakota_entries.jsonl'} not found. Run build_graph or fixture first.")
        return 1

    srv = create_server(
        graph_dir=graph_dir,
        state_dir=Path(args.state_dir),
        host=args.host,
        port=args.port,
        endpoint_url=endpoint_url,
        model_id=model_id,
    )
    print(f"Dakota 1890 Baseline & Reviewer running at http://{args.host}:{args.port}")
    print(f"  Graph: {graph_dir.resolve()}")
    print(f"  State: {Path(args.state_dir).resolve()}")
    print(f"  Live inference endpoint: {endpoint_url or 'OFFLINE (Level 1 grounded 1890 baseline)'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
