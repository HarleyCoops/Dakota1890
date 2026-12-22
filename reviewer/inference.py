"""1890s Riggs Baseline Inference Engine (Levels 0, 1, and optional live neural backends).

Provides:
  - Level 0 (Archival Dictionary Search): exact cited entries from Riggs (1890), zero model.
  - Level 1 (Grounded Retrieval + Abstention Baseline): deterministic 1-hop & 2-hop lookup,
    orthographic normalization, two-witness English->Dakota corroboration, Riggs syllable/POS/
    inflection/root lookup, morphology checker (`lexgym/rules.py`), and honest abstention
    explicitly distinguishing absence from Riggs (1890) from absence in living Dakota.
  - Level 2–4 (Optional Neural Inference): connects to any configured OpenAI-compatible
    endpoint (local llama.cpp / vLLM / Ollama / Hugging Face Inference / Thinking Machines Tinker
    fine-tuned Riggs 1890 adapter) with automatic side-by-side archival citation & verifier scoring.
"""
from __future__ import annotations

import collections
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from lexgym.orthography import canon, loose, plain
from lexgym.rules import Lexicon, build_lexicon, check_form
from lexgym.scoring import SCORER_VERSION, extract_answer, score
from lexgym.tasks import LOOKUP_BUDGET, LOOKUP_SYSTEM_PROMPT, PROMPTS, SYSTEM_PROMPT, format_entry
from reviewer.store import ReviewStore

ATTRIBUTION_1890 = (
    "Historical baseline attributed to Stephen R. Riggs, A Dakota-English Dictionary (1890). "
    "Historical evidence is not a statement about contemporary usage; living Dakota speakers "
    "are the sole authorities on their language."
)

_LOOKUP_RE = re.compile(r"^\s*LOOKUP\s*:\s*(.+?)\s*$", re.I | re.M)


class Baseline1890Engine:
    """Offline-first 1890s Riggs baseline inference engine with optional neural backend."""

    def __init__(
        self,
        *,
        graph_dir: Path,
        review_store: ReviewStore | None = None,
        endpoint_url: str | None = None,
        api_key: str | None = None,
        model_id: str | None = None,
    ) -> None:
        self.graph_dir = Path(graph_dir)
        self.review_store = review_store
        self.endpoint_url = endpoint_url or os.environ.get("LEXGYM_INFERENCE_BASE_URL")
        self.api_key = api_key or os.environ.get("LEXGYM_INFERENCE_API_KEY") or os.environ.get("TINKER_API_KEY")
        self.model_id = model_id or os.environ.get(
            "LEXGYM_INFERENCE_MODEL",
            "tinker://551aa04a-f385-5fdc-825c-7f47cf3a769d:train:0/sampler_weights/final",
        )

        self.dakota: list[dict[str, Any]] = []
        self.english: list[dict[str, Any]] = []
        self.by_plain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        self.by_loose: dict[str, list[str]] = collections.defaultdict(list)
        self.by_english: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        self._load()
        self.lexicon: Lexicon = build_lexicon(
            [
                {
                    "entry_id": r["entry_id"],
                    "headword": r.get("headword") or r.get("headword_raw") or "",
                    "family": r.get("family") or r.get("plain") or "",
                    "inflected_forms": r.get("inflected_forms") or [],
                }
                for r in self.dakota
            ]
        )

    def _load(self) -> None:
        dak_p = self.graph_dir / "dakota_entries.jsonl"
        if dak_p.is_file():
            self.dakota = [json.loads(l) for l in dak_p.open(encoding="utf-8") if l.strip()]
        eng_p = self.graph_dir / "english_entries.jsonl"
        if eng_p.is_file():
            self.english = [json.loads(l) for l in eng_p.open(encoding="utf-8") if l.strip()]

        for r in self.dakota:
            p = r.get("plain") or plain(r.get("headword_raw") or "")
            if p:
                self.by_plain[p].append(r)
        for p in self.by_plain:
            self.by_loose[loose(p)].append(p)
        for r in self.english:
            en = (r.get("english") or "").strip().lower()
            if en:
                self.by_english[en].append(r)

    def _visible_entries(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.review_store is None:
            return entries
        return [
            e
            for e in entries
            if not self.review_store.is_withdrawn(e["entry_id"])
            and not self.review_store.is_restricted(e["entry_id"])
        ]

    def _citations(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for e in entries:
            revs = self.review_store.reviews_for(e["entry_id"]) if self.review_store else []
            out.append(
                {
                    "entry_id": e["entry_id"],
                    "page": e.get("page"),
                    "source_image": e.get("source_image"),
                    "headword_raw": e.get("headword_raw"),
                    "normalized": e.get("headword") or e.get("english"),
                    "pos": e.get("pos"),
                    "gloss": e.get("gloss") or e.get("definition_raw"),
                    "review_notes": [
                        {
                            "action": r["action"],
                            "proposed_gloss": r.get("proposed_gloss"),
                            "variant_form": r.get("variant_form"),
                            "reviewer_id": r["reviewer_id"],
                        }
                        for r in revs
                        if r["downstream_permissions"].get("local_display", True)
                    ],
                }
            )
        return out

    def _abstain(self, *, task: str, query: str, near: list[str] | None = None, steps: list[dict] | None = None) -> dict[str, Any]:
        hint = f" Near Riggs (1890) spellings: {', '.join(near[:5])}." if near else ""
        return {
            "task": task,
            "query": query,
            "level": 1,
            "backend": "offline_riggs1890_grounded_baseline",
            "abstained": True,
            "answer": None,
            "evidence_axis": "UNVERIFIED",
            "abstention_reason": (
                f"'{query}' was not found in Riggs (1890) for task '{task}'.{hint} "
                "Absence from this 1890 archival dictionary does NOT mean the word or form "
                "is absent from the living Dakota language."
            ),
            "near_matches": (near or [])[:5],
            "citations": [],
            "steps": steps or [],
            "attribution": ATTRIBUTION_1890,
            "scorer_version": SCORER_VERSION,
        }

    def check_morphology(self, form: str, family: str | None = None) -> dict[str, Any]:
        """Run executable Riggs 1890 morphology & orthography rule checker v0."""
        res = check_form(form, self.lexicon, family=family)
        return {**res, "attribution": ATTRIBUTION_1890}

    def infer(
        self,
        *,
        task: str,
        query: str,
        pos: str = "",
        level: int = 1,
        use_live_model: bool = False,
    ) -> dict[str, Any]:
        """Run grounded 1890s baseline inference (Level 1 offline) or optional live neural inference."""
        if task not in PROMPTS:
            raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(PROMPTS)}")

        if use_live_model:
            return self._infer_live_endpoint(task=task, query=query, pos=pos)

        q = (query or "").strip()
        if not q:
            return self._abstain(task=task, query=q)

        # Reverse English -> Dakota (two-witness preferred, single-witness labeled explicitly)
        if task == "en_to_dak":
            en_key = canon(q).replace("'", "").lower()
            matches = self._visible_entries(self.by_english.get(en_key, []))
            if pos:
                pos_matches = [m for m in matches if (m.get("pos") or "").strip().lower() == pos.strip().lower()]
                if pos_matches:
                    matches = pos_matches
            if not matches:
                return self._abstain(task=task, query=q)
            corroborated = []
            single_witness = []
            for m in matches:
                for f in m.get("attested_forms") or []:
                    if f not in corroborated:
                        corroborated.append(f)
                for f in m.get("dakota_forms") or []:
                    if f not in single_witness:
                        single_witness.append(f)
            if corroborated:
                return {
                    "task": task,
                    "query": q,
                    "level": level,
                    "backend": "offline_riggs1890_grounded_baseline",
                    "abstained": False,
                    "answer": ", ".join(corroborated),
                    "evidence_axis": "CORROBORATED",
                    "corroboration_note": "Attested in both halves of Riggs (1890) (single volume, two sections).",
                    "citations": self._citations(matches),
                    "steps": [{"type": "lookup", "query": en_key, "hits": len(matches)}],
                    "attribution": ATTRIBUTION_1890,
                    "scorer_version": SCORER_VERSION,
                }
            if single_witness:
                return {
                    "task": task,
                    "query": q,
                    "level": level,
                    "backend": "offline_riggs1890_grounded_baseline",
                    "abstained": False,
                    "answer": ", ".join(single_witness),
                    "evidence_axis": "ATTESTED",
                    "corroboration_note": "Printed in English-Dakota half only (no exact headword witness in Dakota-English half).",
                    "citations": self._citations(matches),
                    "steps": [{"type": "lookup", "query": en_key, "hits": len(matches)}],
                    "attribution": ATTRIBUTION_1890,
                    "scorer_version": SCORER_VERSION,
                }
            return self._abstain(task=task, query=q)

        # Dakota-side tasks
        p_key = plain(q).strip(" .").replace(" ", "")
        entries = self._visible_entries(self.by_plain.get(p_key, []))
        near = self.by_loose.get(loose(p_key), [])
        if not entries:
            return self._abstain(task=task, query=q, near=near)

        steps: list[dict[str, Any]] = [
            {"type": "lookup", "word": p_key, "result": " | ".join(format_entry(e) for e in entries)}
        ]

        if task in ("gloss", "lookup_gloss"):
            glosses = [e["gloss"] for e in entries if e.get("gloss")]
            if not glosses:
                return self._abstain(task=task, query=q, steps=steps)
            return {
                "task": task,
                "query": q,
                "level": level,
                "backend": "offline_riggs1890_grounded_baseline",
                "abstained": False,
                "answer": glosses[0],
                "all_attested_answers": glosses,
                "evidence_axis": "CORROBORATED" if any(e.get("attested_in_english_half", 0) > 0 for e in entries) else "ATTESTED",
                "citations": self._citations(entries),
                "steps": steps,
                "attribution": ATTRIBUTION_1890,
                "scorer_version": SCORER_VERSION,
            }

        if task == "syllabify":
            forms = [e["headword"] for e in entries if e.get("headword")]
            if not forms:
                return self._abstain(task=task, query=q, steps=steps)
            return {
                "task": task,
                "query": q,
                "level": level,
                "backend": "offline_riggs1890_grounded_baseline",
                "abstained": False,
                "answer": forms[0],
                "evidence_axis": "ATTESTED",
                "citations": self._citations(entries),
                "steps": steps,
                "attribution": ATTRIBUTION_1890,
                "scorer_version": SCORER_VERSION,
            }

        if task == "pos":
            pos_vals = [e["pos"] for e in entries if e.get("pos")]
            if not pos_vals:
                return self._abstain(task=task, query=q, steps=steps)
            return {
                "task": task,
                "query": q,
                "level": level,
                "backend": "offline_riggs1890_grounded_baseline",
                "abstained": False,
                "answer": pos_vals[0],
                "all_attested_answers": sorted(set(pos_vals)),
                "evidence_axis": "ATTESTED",
                "citations": self._citations(entries),
                "steps": steps,
                "attribution": ATTRIBUTION_1890,
                "scorer_version": SCORER_VERSION,
            }

        if task == "inflect":
            infl = []
            for e in entries:
                for f in e.get("inflected_forms") or []:
                    if f not in infl:
                        infl.append(f)
            if not infl:
                return self._abstain(task=task, query=q, steps=steps)
            return {
                "task": task,
                "query": q,
                "level": level,
                "backend": "offline_riggs1890_grounded_baseline",
                "abstained": False,
                "answer": ", ".join(infl),
                "evidence_axis": "ATTESTED",
                "citations": self._citations(entries),
                "steps": steps,
                "attribution": ATTRIBUTION_1890,
                "scorer_version": SCORER_VERSION,
            }

        if task == "root":
            roots = []
            for e in entries:
                for r in e.get("derived_from") or []:
                    if r not in roots:
                        roots.append(r)
            if not roots:
                return self._abstain(task=task, query=q, steps=steps)
            return {
                "task": task,
                "query": q,
                "level": level,
                "backend": "offline_riggs1890_grounded_baseline",
                "abstained": False,
                "answer": ", ".join(roots),
                "evidence_axis": "ATTESTED",
                "citations": self._citations(entries),
                "steps": steps,
                "attribution": ATTRIBUTION_1890,
                "scorer_version": SCORER_VERSION,
            }

        if task == "lookup_root_gloss":
            roots = [r for e in entries for r in (e.get("derived_from") or [])]
            if not roots:
                return self._abstain(task=task, query=q, steps=steps)
            root_key = plain(roots[0])
            root_entries = self._visible_entries(self.by_plain.get(root_key, []))
            if not root_entries:
                return self._abstain(task=task, query=q, steps=steps)
            steps.append(
                {"type": "lookup", "word": root_key, "result": " | ".join(format_entry(e) for e in root_entries)}
            )
            glosses = [e["gloss"] for e in root_entries if e.get("gloss")]
            if not glosses:
                return self._abstain(task=task, query=q, steps=steps)
            return {
                "task": task,
                "query": q,
                "level": level,
                "backend": "offline_riggs1890_grounded_baseline",
                "abstained": False,
                "answer": glosses[0],
                "evidence_axis": "ATTESTED",
                "citations": self._citations(entries + root_entries),
                "steps": steps,
                "attribution": ATTRIBUTION_1890,
                "scorer_version": SCORER_VERSION,
            }

        return self._abstain(task=task, query=q)

    def _infer_live_endpoint(self, *, task: str, query: str, pos: str = "") -> dict[str, Any]:
        """Call an explicit OpenAI-compatible local or hosted inference endpoint with LOOKUP tool loop."""
        if not self.endpoint_url:
            return {
                "task": task,
                "query": query,
                "abstained": True,
                "answer": None,
                "backend": "live_endpoint_unconfigured",
                "abstention_reason": (
                    "No live inference endpoint configured. Set LEXGYM_INFERENCE_BASE_URL "
                    "(e.g., local Ollama/llama-server http://127.0.0.1:11434/v1 or Tinker OpenAI endpoint) "
                    "or use the offline Level 1 grounded 1890 baseline."
                ),
                "citations": [],
                "steps": [],
                "attribution": ATTRIBUTION_1890,
            }

        is_lookup = task.startswith("lookup")
        system = LOOKUP_SYSTEM_PROMPT.format(budget=LOOKUP_BUDGET) if is_lookup else SYSTEM_PROMPT
        prompt = PROMPTS[task].format(w=query, pos=pos or "?")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        steps: list[dict[str, Any]] = []
        lookups = 0
        final_text = ""

        url = self.endpoint_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Dakota1890-Reviewer/1.0 (OpenAI-Compatible)",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for _ in range(LOOKUP_BUDGET + 1):
            req_body: dict[str, Any] = {
                "model": self.model_id,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 128,
            }
            if "tinker.thinkingmachines.dev" in url:
                req_body["reasoning_effort"] = "none"
            payload = json.dumps(req_body).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                return {
                    "task": task,
                    "query": query,
                    "abstained": True,
                    "answer": None,
                    "backend": f"live_endpoint_error:{self.model_id}",
                    "abstention_reason": f"Live inference endpoint failed: {exc}",
                    "citations": [],
                    "steps": steps,
                    "attribution": ATTRIBUTION_1890,
                }
            text = body["choices"][0]["message"]["content"] or ""
            visible = text.split("</think>")[-1]
            call = _LOOKUP_RE.search(visible) if is_lookup and "ANSWER" not in visible.upper() else None
            if call and lookups < LOOKUP_BUDGET:
                lookups += 1
                w = plain(call.group(1)).strip(" .").replace(" ", "")
                hits = self._visible_entries(self.by_plain.get(w, []))
                result_text = (
                    "ENTRY: " + " | ".join(format_entry(e) for e in hits)
                    if hits
                    else f"NO ENTRY for '{w}'."
                )
                steps.append({"type": "lookup", "word": call.group(1), "result": result_text})
                messages += [
                    {"role": "assistant", "content": f"LOOKUP: {call.group(1)}"},
                    {"role": "user", "content": result_text},
                ]
                continue
            final_text = text
            break

        span, parse_ok = extract_answer(final_text)
        # Attach archival baseline reference side-by-side so operator can always verify the model
        baseline_ref = self.infer(task=task, query=query, pos=pos, level=1, use_live_model=False)
        verified_score = None
        if not baseline_ref["abstained"] and baseline_ref.get("answer"):
            accepted = baseline_ref.get("all_attested_answers") or [baseline_ref["answer"]]
            s_val, s_led = score(
                {"task": task, "answer": baseline_ref["answer"], "accepted": accepted, "info": {}},
                final_text,
            )
            verified_score = {"reward": s_val, "ledger": s_led}

        return {
            "task": task,
            "query": query,
            "level": 2,
            "backend": f"live_endpoint:{self.model_id}",
            "abstained": not bool(span),
            "answer": span or None,
            "parse_ok": parse_ok,
            "raw_completion": final_text,
            "evidence_axis": "UNVERIFIED",
            "baseline_reference": baseline_ref,
            "verified_against_riggs1890": verified_score,
            "citations": baseline_ref.get("citations", []),
            "steps": steps,
            "attribution": ATTRIBUTION_1890,
            "scorer_version": SCORER_VERSION,
        }
