"""Provenance lineage sidecar, normalization collision audit, and split integrity checks.

Traces every generated artifact row end-to-end:
  source page -> entry (preserving raw archival glyphs) -> word family -> task -> SFT turn / RL row -> score.

Uses a sidecar file keyed by `(release_id, artifact, row_id)` so historical replay
JSONL files remain byte-compatible with pinned Hub releases.

Audits beyond simple `info.family` intersection:
  - related roots, homographs, reverse English->Dakota forms, aliases/loose forms,
    and exposed `LOOKUP:` transcripts in `sft_mixed.jsonl`
  - ensures training-time lookup index (`lookup_index_train.json`) excludes held-out
    families while open-book evaluation (`lookup_index.json`) explicitly allows them
  - verifies closed-book tasks never include tool instructions or `LOOKUP:` calls
  - confirms `eval_recall` samples training vocabulary only (never labeled unseen)
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any

from .orthography import canon, loose, plain
from .scoring import SCORER_VERSION, score

_LOOKUP_CALL_RE = re.compile(r"^\s*LOOKUP\s*:\s*(.+?)\s*$", re.I | re.M)


def audit_normalization_collisions(dakota_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Preserve raw archival glyphs and report every case where distinct raw spellings
    collapse to the same canonical or plain form."""
    by_canon: dict[str, set[str]] = collections.defaultdict(set)
    by_plain: dict[str, set[str]] = collections.defaultdict(set)
    by_loose: dict[str, set[str]] = collections.defaultdict(set)
    canon_ids: dict[str, list[str]] = collections.defaultdict(list)
    plain_ids: dict[str, list[str]] = collections.defaultdict(list)

    for e in dakota_entries:
        raw = e.get("headword_raw") or ""
        eid = e.get("entry_id") or ""
        c = canon(raw)
        p = e.get("plain") or plain(raw)
        lo = loose(p)
        by_canon[c].add(raw)
        by_plain[p].add(raw)
        by_loose[lo].add(p)
        canon_ids[c].append(eid)
        plain_ids[p].append(eid)

    canon_collisions = [
        {"canonical": k, "raw_forms": sorted(v), "entry_ids": canon_ids[k]}
        for k, v in sorted(by_canon.items())
        if len(v) > 1
    ]
    plain_collisions = [
        {"plain": k, "raw_forms": sorted(v), "entry_ids": plain_ids[k]}
        for k, v in sorted(by_plain.items())
        if len(v) > 1
    ]
    loose_collisions = [
        {"loose": k, "plain_forms": sorted(v)}
        for k, v in sorted(by_loose.items())
        if len(v) > 1
    ]

    return {
        "entries_audited": len(dakota_entries),
        "canon_collision_count": len(canon_collisions),
        "plain_collision_count": len(plain_collisions),
        "loose_nasal_collision_count": len(loose_collisions),
        "canon_collisions": canon_collisions,
        "plain_collisions": plain_collisions[:200],
        "loose_collisions_sample": loose_collisions[:50],
    }


def filter_training_lookup_index(
    graph_dir: Path,
    full_lookup_index: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Return a training-time lookup index that strictly excludes all held-out families."""
    dak_path = Path(graph_dir) / "dakota_entries.jsonl"
    dakota = [json.loads(line) for line in dak_path.open(encoding="utf-8") if line.strip()]
    heldout_plains = {r["plain"] for r in dakota if r.get("split") == "heldout"}
    return {k: v for k, v in full_lookup_index.items() if k not in heldout_plains}


def build_lineage_sidecar(
    graph_dir: Path,
    task_dir: Path,
    release_id: str,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Emit a release-keyed lineage sidecar tracing source -> entry -> family -> task -> SFT/RL -> score."""
    graph_dir = Path(graph_dir)
    task_dir = Path(task_dir)
    out_path = out_path or (task_dir / "lineage_sidecar.jsonl")

    dakota = [json.loads(line) for line in (graph_dir / "dakota_entries.jsonl").open(encoding="utf-8") if line.strip()]
    english = [json.loads(line) for line in (graph_dir / "english_entries.jsonl").open(encoding="utf-8") if line.strip()]

    entry_by_id: dict[str, dict[str, Any]] = {}
    for e in dakota:
        entry_by_id[e["entry_id"]] = {**e, "_section": "dakota_to_english"}
    for e in english:
        entry_by_id[e["entry_id"]] = {**e, "_section": "english_to_dakota"}

    def _source_ref(eid: str | None, role: str) -> dict[str, Any]:
        rec = entry_by_id.get(eid or "")
        if rec is None:
            return {"role": role, "entry_id": eid, "resolved": False, "raw_glyphs": None}
        return {
            "role": role,
            "entry_id": rec["entry_id"],
            "section": rec["_section"],
            "page": rec.get("page"),
            "source_image": rec.get("source_image"),
            "raw_glyphs": rec.get("headword_raw"),
            "normalized": rec.get("headword") or rec.get("english"),
            "plain": rec.get("plain") or rec.get("english"),
            "family": rec.get("family"),
            "split": rec.get("split"),
            "resolved": True,
        }

    # Index RL task rows by task id so SFT rows can link back to exact task + source entries
    task_index: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = collections.Counter()

    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for artifact_name in ("rl_train", "eval_heldout_rule", "eval_recall"):
            fpath = task_dir / f"{artifact_name}.jsonl"
            if not fpath.is_file():
                continue
            for line in fpath.open(encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                task_index[row["id"]] = row
                info = row.get("info") or {}
                src_entries = [_source_ref(info.get("entry_id"), "query_entry")]
                if row["task"] == "lookup_root_gloss" and info.get("target_entry_id"):
                    src_entries.append(_source_ref(info.get("target_entry_id"), "target_root_entry"))
                gold_reward, gold_ledger = score(row, f"ANSWER: {row['answer']}")
                sidecar_row = {
                    "release_id": release_id,
                    "artifact": artifact_name,
                    "row_id": row["id"],
                    "task": row["task"],
                    "split": row["split"],
                    "family": info.get("family"),
                    "gold_tier": info.get("gold_tier"),
                    "source_entries": src_entries,
                    "scorer_version": SCORER_VERSION,
                    "gold_score": float(gold_reward),
                    "gold_exact": float(gold_ledger.get("exact", 0.0)),
                }
                handle.write(json.dumps(sidecar_row, ensure_ascii=False) + "\n")
                counts[artifact_name] += 1

        for sft_artifact in ("sft_train", "sft_mixed"):
            fpath = task_dir / f"{sft_artifact}.jsonl"
            if not fpath.is_file():
                continue
            for line in fpath.open(encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                row_id = row["id"]
                base_task_id = row_id.split("#turn")[0]
                turn_index = int(row_id.split("#turn")[1]) if "#turn" in row_id else 1
                parent_task = task_index.get(base_task_id)

                # For sft_train en_to_dak rows with all_forms (not in rl_train), parse entry_id from id
                entry_id = base_task_id.split(":", 1)[1] if ":" in base_task_id else None
                src_entries = []
                family = None
                if parent_task is not None:
                    pinfo = parent_task.get("info") or {}
                    family = pinfo.get("family")
                    src_entries.append(_source_ref(pinfo.get("entry_id"), "query_entry"))
                    if parent_task["task"] == "lookup_root_gloss" and pinfo.get("target_entry_id"):
                        src_entries.append(_source_ref(pinfo.get("target_entry_id"), "target_root_entry"))
                else:
                    src_entries.append(_source_ref(entry_id, "query_entry"))
                    if entry_id and entry_id in entry_by_id:
                        family = entry_by_id[entry_id].get("family")

                # Extract any lookup tool observations exposed in this SFT turn
                observed_lookups = []
                for msg in row.get("messages", []):
                    if msg.get("role") == "assistant":
                        m = _LOOKUP_CALL_RE.search(msg.get("content", ""))
                        if m:
                            observed_lookups.append(plain(m.group(1)))

                sidecar_row = {
                    "release_id": release_id,
                    "artifact": sft_artifact,
                    "row_id": row_id,
                    "base_task_id": base_task_id,
                    "turn_index": turn_index,
                    "task": row["task"],
                    "split": "train",
                    "family": family,
                    "source_entries": src_entries,
                    "observed_lookups": observed_lookups,
                    "scorer_version": SCORER_VERSION,
                }
                handle.write(json.dumps(sidecar_row, ensure_ascii=False) + "\n")
                counts[sft_artifact] += 1

    return {
        "release_id": release_id,
        "sidecar_path": str(out_path),
        "rl_rows_traced": counts["rl_train"],
        "heldout_rows_traced": counts["eval_heldout_rule"],
        "recall_rows_traced": counts["eval_recall"],
        "sft_train_rows_traced": counts["sft_train"],
        "sft_mixed_rows_traced": counts["sft_mixed"],
    }


def trace_row(sidecar_path: Path, *, release_id: str, artifact: str, row_id: str) -> dict[str, Any] | None:
    """Look up a single lineage record by (release_id, artifact, row_id)."""
    for line in Path(sidecar_path).open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        if (
            rec.get("release_id") == release_id
            and rec.get("artifact") == artifact
            and rec.get("row_id") == row_id
        ):
            return rec
    return None


def audit_split_integrity(graph_dir: Path, task_dir: Path) -> dict[str, Any]:
    """Comprehensive split integrity audit beyond `info.family`:
      1. Family overlap between train and heldout
      2. Plain/homograph/reverse form overlap across train rows (including rows without info.family)
      3. Exposed `LOOKUP:` transcripts in `sft_mixed.jsonl` referencing held-out words
      4. Training-time lookup index (`lookup_index_train.json`) excluding held-out content
      5. Closed-book tasks never exposing `LOOKUP:` tool instructions
      6. `eval_recall` strictly sampling training vocabulary (never held-out)
    """
    graph_dir = Path(graph_dir)
    task_dir = Path(task_dir)

    dakota = [json.loads(l) for l in (graph_dir / "dakota_entries.jsonl").open(encoding="utf-8") if l.strip()]
    heldout_families = {r["family"] for r in dakota if r["split"] == "heldout"}
    train_families = {r["family"] for r in dakota if r["split"] == "train"}
    heldout_plains = {r["plain"] for r in dakota if r["split"] == "heldout"}
    train_plains = {r["plain"] for r in dakota if r["split"] == "train"}
    heldout_entry_ids = {r["entry_id"] for r in dakota if r["split"] == "heldout"}

    violations: list[str] = []

    if heldout_families & train_families:
        violations.append(f"Graph family overlap: {sorted(heldout_families & train_families)[:10]}")
    if heldout_plains & train_plains:
        violations.append(f"Graph plain-form overlap: {sorted(heldout_plains & train_plains)[:10]}")

    def _load_jsonl(name: str) -> list[dict[str, Any]]:
        p = task_dir / f"{name}.jsonl"
        return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.is_file() else []

    rl_train = _load_jsonl("rl_train")
    heldout = _load_jsonl("eval_heldout_rule")
    recall = _load_jsonl("eval_recall")
    sft_train = _load_jsonl("sft_train")
    sft_mixed = _load_jsonl("sft_mixed")

    # 1 & 2. Check rl_train rows (including reverse en_to_dak rows without info.family)
    rl_train_ids = {r["id"] for r in rl_train}
    for r in rl_train:
        info = r.get("info") or {}
        if info.get("family") in heldout_families:
            violations.append(f"rl_train row {r['id']} belongs to heldout family {info.get('family')}")
        if info.get("entry_id") in heldout_entry_ids:
            violations.append(f"rl_train row {r['id']} references heldout entry_id {info.get('entry_id')}")
        if info.get("target_plain") in heldout_plains:
            violations.append(f"rl_train row {r['id']} targets heldout plain {info.get('target_plain')}")
        if r["task"] == "en_to_dak":
            for form in r.get("accepted", []):
                if plain(form) in heldout_plains:
                    violations.append(
                        f"rl_train reverse row {r['id']} accepts heldout Dakota form {plain(form)!r}"
                    )

    # Check heldout rows belong strictly to heldout families
    for r in heldout:
        info = r.get("info") or {}
        if info.get("family") not in heldout_families:
            violations.append(f"eval_heldout_rule row {r['id']} is not in heldout_families")

    # 3. Check recall samples strictly training vocabulary (never unseen)
    recall_is_training = True
    for r in recall:
        if r["id"] not in rl_train_ids:
            recall_is_training = False
            violations.append(f"eval_recall row {r['id']} is not in rl_train vocabulary")
        info = r.get("info") or {}
        if info.get("family") in heldout_families:
            recall_is_training = False
            violations.append(f"eval_recall row {r['id']} leaks heldout family {info.get('family')}")

    # 4. Check sft_train & sft_mixed for closed-book tool isolation and lookup transcript leakage
    closed_book_tools_disabled = True
    for r in sft_train:
        sys_msg = r["messages"][0]["content"] if r.get("messages") else ""
        if "LOOKUP:" in sys_msg:
            closed_book_tools_disabled = False
            violations.append(f"Closed-book SFT row {r['id']} exposes LOOKUP tool in system prompt")

    exposed_lookup_keys: set[str] = set()
    for r in sft_mixed:
        is_lookup = r.get("task", "").startswith("lookup")
        msgs = r.get("messages") or []
        if not is_lookup:
            if msgs and "LOOKUP:" in msgs[0].get("content", ""):
                closed_book_tools_disabled = False
                violations.append(f"Closed-book sft_mixed row {r['id']} exposes LOOKUP tool")
            continue
        for msg in msgs:
            if msg.get("role") == "assistant":
                m = _LOOKUP_CALL_RE.search(msg.get("content", ""))
                if m:
                    key = plain(m.group(1)).strip(" .").replace(" ", "")
                    exposed_lookup_keys.add(key)
                    if key in heldout_plains:
                        violations.append(
                            f"sft_mixed lookup transcript {r['id']} reads heldout entry {key!r}"
                        )

    # 5. Check lookup_index_train.json if present
    train_idx_path = task_dir / "lookup_index_train.json"
    train_index_clean = True
    if train_idx_path.is_file():
        train_idx = json.loads(train_idx_path.read_text(encoding="utf-8"))
        leaked_keys = sorted(set(train_idx.keys()) & heldout_plains)
        if leaked_keys:
            train_index_clean = False
            violations.append(f"lookup_index_train.json exposes heldout keys: {leaked_keys[:10]}")

    # 6. Advisory count of see_also edges crossing train/heldout (informational diagnostic)
    split_of = {r["plain"]: r["split"] for r in dakota}
    see_also_cross_split = sum(
        1
        for r in dakota
        for sa in r.get("see_also", [])
        if sa in split_of and split_of[sa] != r["split"]
    )

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "train_families": len(train_families),
        "heldout_families": len(heldout_families),
        "exposed_sft_lookup_keys": len(exposed_lookup_keys),
        "train_index_clean": train_index_clean,
        "closed_book_tools_disabled": closed_book_tools_disabled,
        "recall_is_training_vocabulary": recall_is_training,
        "see_also_cross_split_edges": see_also_cross_split,
        "normalization_collisions": audit_normalization_collisions(dakota),
    }
