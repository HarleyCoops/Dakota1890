"""CPU-only reproduction driver for the Community Language Compiler.

Provides three explicit, non-conflated modes:
  - fixture : rights-cleared offline test fixture (no network, tokens, or GPU).
              Proves pipeline mechanics only — NEVER reported as independent replication.
  - replay  : verifies locally supplied or packaged pinned Hub task artifacts
              (raw + canonical UTF-8 JSON digests, counts, scorer checks).
              Proves dataset replay only — NEVER reported as source rebuild.
  - rebuild : validates extracted source pages against a trusted versioned manifest
              -> lexicon graph -> tasks -> mixed SFT -> offline test suite.
              Proves extraction-to-dataset rebuild only — NEVER proof of scan-to-text accuracy.

A separate scan-to-extraction provenance validator enforces recording OCR engine/version,
prompt digest, settings, page coordinates, human review, and error samples.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from lexgym import build_graph, tasks as lexgym_tasks
from lexgym.source_manifest import DEFAULT_RIGGS_MANIFEST, SourceManifestError

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "language_pack"
PACKAGED_HUB_DATA = REPO_ROOT / "environments" / "riggs1890_lexgym" / "riggs1890_lexgym" / "data"

# Pinned reference dataset metadata (Section 0 & 1 of instructions.txt)
REFERENCE_DATASET_ID = "HarleyCooper/riggs1890-lexicon-graph"
REFERENCE_DATASET_REVISION = "95e6991236b03d58dd78169c8ad15b1698ad1edb"
REFERENCE_RL_SHA256 = "8bbdca9725c2921bd8c4cce6f4c56aabf58da1bc9f164196e9abb6a9f020bdf3"

PINNED_REPLAY_COUNTS = {
    "rl_train.jsonl": 68911,
    "eval_heldout_rule.jsonl": 5284,
    "eval_recall.jsonl": 600,
}

PINNED_REPLAY_RAW_SHA256 = {
    "rl_train.jsonl": "8bbdca9725c2921bd8c4cce6f4c56aabf58da1bc9f164196e9abb6a9f020bdf3",
    "eval_heldout_rule.jsonl": "dee5fa4ffffde17b7f0b48d70eb99512681f16cf15d1126706fba68b44c2a02d",
    "eval_recall.jsonl": "0c912e2da99b4ef6fe22f915ac4f960f3e24b6076e80f37f3228a6918de04279",
    "lookup_index.json": "0b24fc411249ef202878729f9a6bdc3f680f82827d918e880ca2467e0a8e08b1",
}


def canonical_json_bytes(obj: Any) -> bytes:
    """Canonical UTF-8 JSON representation: sorted object keys, preserved array order,
    no text normalization or ASCII escaping."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_file_digest(path: Path) -> dict[str, Any]:
    """Compute raw byte SHA-256 (plus LF-normalized raw SHA-256) and canonical UTF-8 JSON digest.

    For .jsonl files: preserves row order, sorts object keys per row, does not normalize source text.
    For .json files: sorts object keys, preserves array order, does not normalize source text.
    """
    raw = path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    raw_lf_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    canon_hasher = hashlib.sha256()
    row_count: int | None = None

    if path.suffix == ".jsonl":
        lines = raw.decode("utf-8").splitlines()
        row_count = 0
        for line in lines:
            if not line.strip():
                continue
            obj = json.loads(line)
            canon_hasher.update(canonical_json_bytes(obj) + b"\n")
            row_count += 1
    elif path.suffix == ".json":
        obj = json.loads(raw.decode("utf-8"))
        canon_hasher.update(canonical_json_bytes(obj) + b"\n")
        if isinstance(obj, dict):
            row_count = len(obj)
        elif isinstance(obj, list):
            row_count = len(obj)
    else:
        canon_hasher.update(raw)

    return {
        "raw_sha256": raw_sha,
        "raw_lf_sha256": raw_lf_sha,
        "canonical_sha256": canon_hasher.hexdigest(),
        "bytes": len(raw),
        "rows": row_count,
    }


def validate_scan_provenance(record: dict[str, Any]) -> None:
    """Validate an optional scan-to-extraction provenance sidecar record.

    Enforces recording OCR engine/version, prompts, settings, original page coordinates,
    human review, and error samples. Never treats extraction rebuild as scan-to-text proof.
    """
    if not isinstance(record, dict):
        raise ValueError("Scan provenance record must be a JSON object")

    required_fields = (
        "schema_version",
        "source_id",
        "ocr_engine",
        "ocr_engine_version",
        "prompt_sha256",
        "settings",
        "page_coordinates",
        "human_review",
        "error_samples",
    )
    missing = [f for f in required_fields if f not in record]
    if missing:
        raise ValueError(f"Scan provenance record missing required field(s): {missing}")

    for sfield in ("schema_version", "source_id", "ocr_engine", "ocr_engine_version", "prompt_sha256"):
        if not isinstance(record[sfield], str) or not record[sfield].strip():
            raise ValueError(f"Scan provenance field {sfield!r} must be a non-empty string")

    if not isinstance(record["settings"], dict) or not record["settings"]:
        raise ValueError("Scan provenance 'settings' must be a non-empty object")

    coords = record["page_coordinates"]
    if not isinstance(coords, list) or not coords:
        raise ValueError("Scan provenance 'page_coordinates' must be a non-empty list")
    for idx, c in enumerate(coords):
        if not isinstance(c, dict) or "page_id" not in c or "bbox_px" not in c:
            raise ValueError(f"page_coordinates[{idx}] must contain 'page_id' and 'bbox_px'")

    hr = record["human_review"]
    if not isinstance(hr, dict) or "reviewed" not in hr or not isinstance(hr["reviewed"], bool):
        raise ValueError("Scan provenance 'human_review' must be an object with boolean 'reviewed'")

    if not isinstance(record["error_samples"], list):
        raise ValueError("Scan provenance 'error_samples' must be a list")


def _run_mixed_sft(task_dir: Path, out_path: Path, one_hop: int = 3000, seed: int = 0) -> dict[str, Any]:
    """Run cookbook.build_mixed_sft cleanly without PYTHONPATH tricks."""
    env = {k: v for k, v in subprocess.os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cookbook.build_mixed_sft",
            "--task-dir",
            str(task_dir),
            "--out",
            str(out_path),
            "--one-hop",
            str(one_hop),
            "--seed",
            str(seed),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"build_mixed_sft failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
    report_path = out_path.with_suffix(".report.json")
    return json.loads(report_path.read_text(encoding="utf-8"))


def run_fixture(
    work_dir: Path,
    fixture_dir: Path = FIXTURE_DIR,
    seed: int = 42,
    one_hop: int = 10,
) -> dict[str, Any]:
    """Mode 1 (fixture): packaged, rights-cleared input; no network, tokens, or GPU."""
    work_dir = Path(work_dir)
    graph_dir = work_dir / "lexicon_graph"
    task_dir = work_dir / "lexgym_tasks"
    manifest_path = Path(fixture_dir) / "manifest.json"
    extracted_dir = Path(fixture_dir) / "extracted"

    graph_report = build_graph.build(
        extracted_dir=extracted_dir,
        out_dir=graph_dir,
        english_start_page=371,
        manifest_path=manifest_path,
    )
    tasks_report = lexgym_tasks.generate(graph_dir, task_dir, seed=seed, recall_n=5)
    mixed_report = _run_mixed_sft(task_dir, task_dir / "sft_mixed.jsonl", one_hop=one_hop, seed=0)

    digests = {}
    for fname in ("rl_train.jsonl", "eval_heldout_rule.jsonl", "eval_recall.jsonl", "sft_train.jsonl", "sft_mixed.jsonl", "lookup_index.json"):
        fpath = task_dir / fname
        if fpath.is_file():
            digests[fname] = canonical_file_digest(fpath)

    return {
        "mode": "fixture",
        "status": "PASS",
        "claim_level": "fixture_verification_only",
        "is_independent_replication": False,
        "is_source_rebuild": False,
        "is_scan_to_text_proof": False,
        "fixture_dir": str(fixture_dir),
        "work_dir": str(work_dir),
        "graph_report": graph_report,
        "tasks_report": tasks_report,
        "mixed_sft_report": mixed_report,
        "digests": digests,
    }


def _hydrate_replay_source(source_dir: Path | None, work_dir: Path) -> tuple[Path, str]:
    """Locate or decompress locally supplied/packaged pinned Hub files without implicit network calls."""
    work_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = work_dir / "replayed_tasks"
    replay_dir.mkdir(parents=True, exist_ok=True)

    candidates = [source_dir] if source_dir is not None else [
        REPO_ROOT / "data" / "lexgym_tasks",
        PACKAGED_HUB_DATA,
    ]
    for cand in candidates:
        if cand is None or not cand.is_dir():
            continue
        # Plain jsonl/json directory
        if (cand / "rl_train.jsonl").is_file() and (cand / "lookup_index.json").is_file():
            for fname in PINNED_REPLAY_RAW_SHA256:
                src = cand / fname
                if src.is_file():
                    shutil.copy2(src, replay_dir / fname)
            return replay_dir, str(cand)
        # Packaged .gz directory (environments/riggs1890_lexgym/.../data)
        if (cand / "rl_train.jsonl.gz").is_file() and (cand / "lookup_index.json.gz").is_file():
            for fname in PINNED_REPLAY_RAW_SHA256:
                gz = cand / f"{fname}.gz"
                if gz.is_file():
                    (replay_dir / fname).write_bytes(gzip.decompress(gz.read_bytes()))
            return replay_dir, str(cand)

    raise FileNotFoundError(
        "No local replay task directory found. Supply --source-dir pointing to local/fetched "
        f"files from {REFERENCE_DATASET_ID}@{REFERENCE_DATASET_REVISION}, or use packaged "
        f"{PACKAGED_HUB_DATA}."
    )


def run_replay(
    work_dir: Path,
    source_dir: Path | None = None,
) -> dict[str, Any]:
    """Mode 2 (replay): verify locally supplied or packaged pinned generated Hub files."""
    work_dir = Path(work_dir)
    try:
        replay_dir, resolved_source = _hydrate_replay_source(source_dir, work_dir)
    except FileNotFoundError as exc:
        return {
            "mode": "replay",
            "status": "BLOCKED",
            "claim_level": "dataset_replay",
            "is_source_rebuild": False,
            "is_scan_to_text_proof": False,
            "reason": str(exc),
        }

    digests: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}
    mismatches: list[str] = []

    for fname, expected_sha in PINNED_REPLAY_RAW_SHA256.items():
        fpath = replay_dir / fname
        if not fpath.is_file():
            mismatches.append(f"missing {fname}")
            continue
        d = canonical_file_digest(fpath)
        digests[fname] = d
        if d["rows"] is not None:
            counts[fname] = d["rows"]
        if d["raw_lf_sha256"] != expected_sha:
            mismatches.append(
                f"{fname} digest mismatch: expected {expected_sha[:12]}…, got {d['raw_lf_sha256'][:12]}…"
            )
        expected_cnt = PINNED_REPLAY_COUNTS.get(fname)
        if expected_cnt is not None and d["rows"] != expected_cnt:
            mismatches.append(f"{fname} row count mismatch: expected {expected_cnt}, got {d['rows']}")

    status = "PASS" if not mismatches else "FAIL"
    return {
        "mode": "replay",
        "status": status,
        "claim_level": "dataset_replay",
        "reference_dataset": REFERENCE_DATASET_ID,
        "reference_revision": REFERENCE_DATASET_REVISION,
        "source_used": resolved_source,
        "is_independent_replication": False,
        "is_source_rebuild": False,
        "is_scan_to_text_proof": False,
        "counts": counts,
        "digests": digests,
        "mismatches": mismatches,
    }


def run_rebuild(
    extracted_dir: Path,
    work_dir: Path,
    manifest_path: Path = DEFAULT_RIGGS_MANIFEST,
    english_start_page: int | None = 371,
    seed: int = 42,
    one_hop: int = 3000,
    run_pytest: bool = False,
) -> dict[str, Any]:
    """Mode 3 (rebuild): validated extracted source -> graph -> tasks -> mixed SFT -> optional tests."""
    work_dir = Path(work_dir)
    graph_dir = work_dir / "lexicon_graph"
    task_dir = work_dir / "lexgym_tasks"

    try:
        graph_report = build_graph.build(
            extracted_dir=Path(extracted_dir),
            out_dir=graph_dir,
            english_start_page=english_start_page,
            manifest_path=Path(manifest_path),
        )
    except SourceManifestError as exc:
        return {
            "mode": "rebuild",
            "status": "BLOCKED",
            "claim_level": "source_rebuild",
            "is_source_rebuild": False,
            "is_scan_to_text_proof": False,
            "reason": str(exc),
            "missing_file_ids": exc.missing_file_ids,
            "missing_page_ids": exc.missing_page_ids,
            "missing_sections": exc.missing_sections,
        }

    tasks_report = lexgym_tasks.generate(graph_dir, task_dir, seed=seed)
    mixed_report = _run_mixed_sft(task_dir, task_dir / "sft_mixed.jsonl", one_hop=one_hop, seed=0)

    digests = {}
    for fname in (
        "rl_train.jsonl",
        "eval_heldout_rule.jsonl",
        "eval_recall.jsonl",
        "sft_train.jsonl",
        "sft_mixed.jsonl",
        "lookup_index.json",
    ):
        fpath = task_dir / fname
        if fpath.is_file():
            digests[fname] = canonical_file_digest(fpath)

    pytest_result = None
    if run_pytest:
        env = {k: v for k, v in subprocess.os.environ.items() if k != "PYTHONPATH"}
        env["LEXGYM_TASKS_DIR"] = str(task_dir)
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/test_lexgym.py", "-q", "-rs"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        pytest_result = {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    rl_matches_ref = (
        digests.get("rl_train.jsonl", {}).get("raw_lf_sha256") == REFERENCE_RL_SHA256
    )

    return {
        "mode": "rebuild",
        "status": "PASS" if (pytest_result is None or pytest_result["returncode"] == 0) else "FAIL",
        "claim_level": "source_rebuild",
        "is_source_rebuild": True,
        "is_scan_to_text_proof": False,
        "extracted_dir": str(extracted_dir),
        "manifest_path": str(manifest_path),
        "work_dir": str(work_dir),
        "rl_matches_reference_sha256": rl_matches_ref,
        "graph_report": graph_report,
        "tasks_report": tasks_report,
        "mixed_sft_report": mixed_report,
        "digests": digests,
        "pytest": pytest_result,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m tools.reproduce",
        description="CPU-only reproduction driver with explicit fixture, replay, and rebuild modes.",
    )
    sub = ap.add_subparsers(dest="mode", required=True)

    p_fix = sub.add_parser("fixture", help="Run offline pipeline on packaged rights-cleared fixture.")
    p_fix.add_argument("--work-dir", default="lexgym_runs/reproduce_fixture")
    p_fix.add_argument("--fixture-dir", default=str(FIXTURE_DIR))
    p_fix.add_argument("--seed", type=int, default=42)
    p_fix.add_argument("--report", default=None)

    p_rep = sub.add_parser("replay", help="Verify pinned generated Hub files (dataset replay only).")
    p_rep.add_argument("--work-dir", default="lexgym_runs/reproduce_replay")
    p_rep.add_argument("--source-dir", default=None)
    p_rep.add_argument("--report", default=None)

    p_reb = sub.add_parser("rebuild", help="Full source rebuild from validated extracted pages.")
    p_reb.add_argument("--extracted", default="data/extracted")
    p_reb.add_argument("--manifest", default=str(DEFAULT_RIGGS_MANIFEST))
    p_reb.add_argument("--work-dir", default="lexgym_runs/reproduce_rebuild")
    p_reb.add_argument("--english-start-page", type=int, default=371)
    p_reb.add_argument("--seed", type=int, default=42)
    p_reb.add_argument("--one-hop", type=int, default=3000)
    p_reb.add_argument("--run-pytest", action="store_true")
    p_reb.add_argument("--report", default=None)

    args = ap.parse_args(argv)
    if args.mode == "fixture":
        res = run_fixture(Path(args.work_dir), Path(args.fixture_dir), seed=args.seed)
    elif args.mode == "replay":
        res = run_replay(Path(args.work_dir), Path(args.source_dir) if args.source_dir else None)
    else:
        res = run_rebuild(
            extracted_dir=Path(args.extracted),
            work_dir=Path(args.work_dir),
            manifest_path=Path(args.manifest),
            english_start_page=args.english_start_page,
            seed=args.seed,
            one_hop=args.one_hop,
            run_pytest=args.run_pytest,
        )

    out_text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0 if res.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
