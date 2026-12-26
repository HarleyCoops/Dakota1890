"""Task 10: Five independently selectable packaging levels (0..4) with checksums,
policy filtering, base-model compatibility metadata, and clean-machine restore.

Levels:
  0 — Local searchable, cited dictionary; no model.
  1 — Retrieval with evidence citations and abstention; no fine-tuning.
  2 — Optional word and lookup-trajectory supervised fine-tuning (SFT) export.
  3 — Optional verifier-backed group relative policy optimization (GRPO) export.
  4 — Approved corrections, evaluation, reversible local improvements & reviewer ledger.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from lexgym.orthography import plain
from lexgym.policy import PolicyEngine, PolicySet
from lexgym.scoring import SCORER_VERSION
from lexgym.tasks import format_entry

_LOOKUP_CALL_RE = re.compile(r"^\s*LOOKUP\s*:\s*(.+?)\s*$", re.I | re.M)
_ANSWER_RE = re.compile(r"ANSWER\s*:\s*(.+)$", re.I | re.M)

PACKAGING_LEVELS: dict[int, dict[str, Any]] = {
    0: {
        "name": "Level 0: Local Searchable Cited Dictionary",
        "requires_model": False,
        "requires_gpu": False,
        "description": "Offline searchable dictionary with archival citations and orthography normalization. No ML model.",
    },
    1: {
        "name": "Level 1: Grounded Retrieval with Evidence & Abstention",
        "requires_model": False,
        "requires_gpu": False,
        "description": "Adds 1-hop/2-hop lookup index, rule checker, and honest abstention. No fine-tuning.",
    },
    2: {
        "name": "Level 2: Optional Word + Lookup-Trajectory SFT",
        "requires_model": True,
        "requires_gpu": True,
        "description": "Adds policy-filtered single-turn and mixed-trajectory SFT exports and compatible base-model instructions.",
    },
    3: {
        "name": "Level 3: Optional Verifier-Backed GRPO",
        "requires_model": True,
        "requires_gpu": True,
        "description": "Adds RL task bank, held-out/recall evaluation sets, and deterministic verifier metadata.",
    },
    4: {
        "name": "Level 4: Community Corrections, Evaluation & Reversible Local Improvements",
        "requires_model": False,
        "requires_gpu": False,
        "description": "Includes approved community review history, withdrawal tombstones, and checkpoint dependency ledger.",
    },
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out_h:
        for rec in rows:
            out_h.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _safe_format_entry(rec: dict[str, Any]) -> str | None:
    if "headword" not in rec and "headword_raw" not in rec:
        return None
    try:
        return format_entry(
            {
                "headword": rec.get("headword"),
                "headword_raw": rec.get("headword_raw") or "",
                "pos": rec.get("pos"),
                "gloss": rec.get("gloss"),
                "derived_from": rec.get("derived_from") or [],
                "inflected_forms": rec.get("inflected_forms") or [],
                "page": rec.get("page"),
            }
        )
    except Exception:
        return None


def _collect_review_denied_ids(review_state_dir: Path | None) -> set[str]:
    if review_state_dir is None:
        return set()
    rsd = Path(review_state_dir)
    denied: set[str] = set()
    for row in _read_jsonl(rsd / "withdrawals.jsonl"):
        eid = str(row.get("entry_id") or "")
        if eid:
            denied.add(eid)
    for row in _read_jsonl(rsd / "reviews.jsonl"):
        if row.get("action") == "restrict":
            eid = str(row.get("entry_id") or "")
            if eid:
                denied.add(eid)
    return denied


def export_level_bundle(
    *,
    level: int,
    graph_dir: Path,
    task_dir: Path | None,
    out_dir: Path,
    policy_path: Path | None = None,
    review_state_dir: Path | None = None,
    source_id: str = "riggs1890_fixture",
    purpose: str = "ci_verification",
    recipient: str = "local_operator",
) -> dict[str, Any]:
    if level not in PACKAGING_LEVELS:
        raise ValueError(f"Invalid packaging level {level!r}; choose from 0..4")

    # Validate policy before creating output directories or writing any files
    policy_engine = PolicyEngine(PolicySet.from_file(policy_path)) if policy_path else None
    review_denied_ids = _collect_review_denied_ids(review_state_dir)
    filtering_active = policy_engine is not None or bool(review_denied_ids)

    graph_dir = Path(graph_dir)
    task_dir = Path(task_dir) if task_dir else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded_by_file: dict[str, int] = {}
    denied_ids: set[str] = set(review_denied_ids)
    allowed_plains: set[str] = set()
    denied_plains: set[str] = set()
    denied_formatted_entries: set[str] = set()

    def _record_allowed(record_id: str) -> bool:
        if record_id and record_id in denied_ids:
            return False
        if policy_engine is not None:
            dec = policy_engine.check(
                action="export",
                source_id=source_id,
                record_id=record_id,
                purpose=purpose,
                recipient=recipient,
            )
            return dec.allowed
        return True

    # Level 0+: Policy-filtered cited dictionary records (Dakota, English, and edges)
    dak_src = graph_dir / "dakota_entries.jsonl"
    kept_dak_rows: list[dict[str, Any]] = []
    if dak_src.is_file():
        excl = 0
        for rec in _read_jsonl(dak_src):
            eid = str(rec.get("entry_id") or "")
            p = str(rec.get("plain") or plain(rec.get("headword_raw") or ""))
            if not _record_allowed(eid):
                excl += 1
                if eid:
                    denied_ids.add(eid)
                if p:
                    denied_plains.add(p)
                fmt = _safe_format_entry(rec)
                if fmt:
                    denied_formatted_entries.add(fmt)
                continue
            kept_dak_rows.append(rec)
            if p:
                allowed_plains.add(p)
        _write_jsonl(out_dir / "dakota_entries.jsonl", kept_dak_rows)
        excluded_by_file["dakota_entries.jsonl"] = excl
    kept_dak = len(kept_dak_rows)
    strictly_denied_plains = denied_plains - allowed_plains

    eng_src = graph_dir / "english_entries.jsonl"
    kept_eng_rows: list[dict[str, Any]] = []
    if eng_src.is_file():
        excl = 0
        for rec in _read_jsonl(eng_src):
            eid = str(rec.get("entry_id") or "")
            referenced_forms = list(rec.get("dakota_forms") or []) + list(rec.get("attested_forms") or [])
            touches_denied_dakota = any(plain(f) in denied_plains for f in referenced_forms)
            if not _record_allowed(eid) or touches_denied_dakota:
                excl += 1
                if eid:
                    denied_ids.add(eid)
                continue
            kept_eng_rows.append(rec)
        _write_jsonl(out_dir / "english_entries.jsonl", kept_eng_rows)
        excluded_by_file["english_entries.jsonl"] = excl

    edges_src = graph_dir / "edges.jsonl"
    if edges_src.is_file():
        kept_edges: list[dict[str, Any]] = []
        excl = 0
        for edge in _read_jsonl(edges_src):
            src_id = str(edge.get("src") or "")
            dst_ids = [str(d) for d in (edge.get("dst_ids") or [])]
            dst_plain = str(edge.get("dst_plain") or "")
            blocked = (
                (src_id and not _record_allowed(src_id))
                or any(not _record_allowed(d) for d in dst_ids)
                or (not dst_ids and dst_plain in strictly_denied_plains)
            )
            if blocked:
                excl += 1
                continue
            kept_edges.append(edge)
        _write_jsonl(out_dir / "edges.jsonl", kept_edges)
        excluded_by_file["edges.jsonl"] = excl

    _copy_if_exists(graph_dir / "report.json", out_dir / "graph_report.json")
    if policy_path and Path(policy_path).is_file():
        shutil.copy2(policy_path, out_dir / "policy.json")

    # Level 1+: Retrieval indexes (open-book + train-isolated), conservatively filtered
    if level >= 1 and task_dir:
        for idx_name in ("lookup_index.json", "lookup_index_train.json"):
            idx_src = task_dir / idx_name
            if not idx_src.is_file():
                continue
            if not filtering_active:
                _copy_if_exists(idx_src, out_dir / idx_name)
                excluded_by_file[idx_name] = 0
                continue
            raw_idx = json.loads(idx_src.read_text(encoding="utf-8"))
            filtered_idx: dict[str, list[str]] = {}
            excl = 0
            for k, entries in raw_idx.items():
                if k in strictly_denied_plains or (dak_src.is_file() and k not in allowed_plains):
                    excl += len(entries)
                    continue
                if k in denied_plains and denied_formatted_entries:
                    kept_vals = [v for v in entries if v not in denied_formatted_entries]
                    excl += len(entries) - len(kept_vals)
                    if kept_vals:
                        filtered_idx[k] = kept_vals
                    continue
                filtered_idx[k] = entries
            (out_dir / idx_name).write_text(
                json.dumps(filtered_idx, ensure_ascii=False), encoding="utf-8", newline="\n"
            )
            excluded_by_file[idx_name] = excl

    # Pre-index task metadata so SFT filtering can inspect 2-hop target_entry_id & accepted forms
    task_by_id: dict[str, dict[str, Any]] = {}
    if task_dir and level >= 2:
        for tname in ("rl_train.jsonl", "eval_heldout_rule.jsonl", "eval_recall.jsonl"):
            for trow in _read_jsonl(task_dir / tname):
                tid = str(trow.get("id") or "")
                if tid:
                    task_by_id[tid] = trow

    def _task_row_allowed(row: dict[str, Any]) -> bool:
        if not filtering_active:
            return True
        info = row.get("info") or {}
        eid = str(info.get("entry_id") or "")
        target_eid = str(info.get("target_entry_id") or "")
        target_plain = str(info.get("target_plain") or "")
        if eid and not _record_allowed(eid):
            return False
        if target_eid and not _record_allowed(target_eid):
            return False
        if target_plain and target_plain in denied_plains:
            return False
        if row.get("task") in ("en_to_dak", "root"):
            for acc in row.get("accepted") or []:
                if plain(str(acc)) in denied_plains:
                    return False
        return True

    def _sft_row_allowed(row: dict[str, Any]) -> bool:
        if not filtering_active:
            return True
        row_id = str(row.get("id") or "")
        base_task_id = row_id.split("#turn")[0]
        eid = base_task_id.split(":", 1)[1] if ":" in base_task_id else ""
        if eid and not _record_allowed(eid):
            return False
        parent = task_by_id.get(base_task_id)
        if parent is not None and not _task_row_allowed(parent):
            return False
        for msg in row.get("messages") or []:
            role = msg.get("role")
            content = str(msg.get("content") or "")
            if role == "assistant":
                for match in _LOOKUP_CALL_RE.finditer(content):
                    if plain(match.group(1)) in denied_plains:
                        return False
                if row.get("task") in ("en_to_dak", "root"):
                    ans_m = _ANSWER_RE.search(content)
                    if ans_m:
                        for seg in re.split(r"[,;/]", ans_m.group(1)):
                            if plain(seg) in denied_plains:
                                return False
            elif role == "user" and denied_formatted_entries:
                if any(df in content for df in denied_formatted_entries):
                    return False
        return True

    excluded_sft_ids: set[str] = set()
    # Level 2+: SFT data + compatible base model instructions
    if level >= 2 and task_dir:
        for sft_name in ("sft_train.jsonl", "sft_mixed.jsonl"):
            sft_src = task_dir / sft_name
            if not sft_src.is_file():
                continue
            kept_sft: list[dict[str, Any]] = []
            excl = 0
            for row in _read_jsonl(sft_src):
                if not _sft_row_allowed(row):
                    excl += 1
                    if row.get("id"):
                        excluded_sft_ids.add(str(row["id"]))
                    continue
                kept_sft.append(row)
            _write_jsonl(out_dir / sft_name, kept_sft)
            excluded_by_file[sft_name] = excl
        compat = {
            "compatible_base_models": [
                {
                    "model_id": "Qwen/Qwen3.5-4B",
                    "license": "Apache-2.0 (verify upstream license before distribution)",
                    "lora_rank": 32,
                    "notes": "Supports local inference via llama.cpp / vLLM / transformers + PEFT, or Tinker.",
                },
                {
                    "model_id": "thinkingmachines/Inkling-2-Small",
                    "license": "Check Thinking Machines terms before distributing weights",
                    "lora_rank": 32,
                    "notes": "Reference 3-pass mixed SFT run (83.5% recall, 100% 1-hop/2-hop lookup).",
                },
            ],
            "scorer_version": SCORER_VERSION,
            "weight_distribution_notice": "Respect upstream base-model licenses; training and weight publication are independent community decisions.",
        }
        (out_dir / "model_compatibility.json").write_text(
            json.dumps(compat, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    excluded_task_ids: set[str] = set()
    # Level 3+: Verifier-backed GRPO task bank & evaluation splits
    if level >= 3 and task_dir:
        for tname in ("rl_train.jsonl", "eval_heldout_rule.jsonl", "eval_recall.jsonl"):
            tsrc = task_dir / tname
            if not tsrc.is_file():
                continue
            kept_tasks: list[dict[str, Any]] = []
            excl = 0
            for row in _read_jsonl(tsrc):
                if not _task_row_allowed(row):
                    excl += 1
                    if row.get("id"):
                        excluded_task_ids.add(str(row["id"]))
                    continue
                kept_tasks.append(row)
            _write_jsonl(out_dir / tname, kept_tasks)
            excluded_by_file[tname] = excl

        sidecar_src = task_dir / "lineage_sidecar.jsonl"
        if sidecar_src.is_file():
            kept_sidecar: list[dict[str, Any]] = []
            excl = 0
            for srow in _read_jsonl(sidecar_src):
                src_entries = srow.get("source_entries") or []
                obs_lookups = srow.get("observed_lookups") or []
                rid = str(srow.get("row_id") or "")
                blocked = (
                    rid in excluded_task_ids
                    or rid in excluded_sft_ids
                    or any(
                        se.get("entry_id") and not _record_allowed(str(se["entry_id"]))
                        for se in src_entries
                    )
                    or any(plain(str(w)) in denied_plains for w in obs_lookups)
                )
                if blocked:
                    excl += 1
                    continue
                kept_sidecar.append(srow)
            _write_jsonl(out_dir / "lineage_sidecar.jsonl", kept_sidecar)
            excluded_by_file["lineage_sidecar.jsonl"] = excl

    # Level 4: Approved exportable corrections, withdrawal tombstones, dependency ledger
    if level >= 4 and review_state_dir:
        rsd = Path(review_state_dir)
        rev_src = rsd / "reviews.jsonl"
        if rev_src.is_file():
            kept_reviews: list[dict[str, Any]] = []
            excl = 0
            for rev in _read_jsonl(rev_src):
                eid = str(rev.get("entry_id") or "")
                perms = rev.get("downstream_permissions") or {}
                export_ok = bool(perms.get("export", False))
                if (
                    not export_ok
                    or rev.get("action") == "restrict"
                    or (eid and not _record_allowed(eid))
                ):
                    excl += 1
                    continue
                kept_reviews.append(rev)
            _write_jsonl(out_dir / "reviews.jsonl", kept_reviews)
            excluded_by_file["reviews.jsonl"] = excl
        _copy_if_exists(rsd / "withdrawals.jsonl", out_dir / "withdrawals.jsonl")
        _copy_if_exists(rsd / "artifact_dependencies.jsonl", out_dir / "artifact_dependencies.jsonl")

    excluded_records = sum(excluded_by_file.values())

    # Restore instructions
    restore_doc = f"""# Restore & Migration Instructions ({PACKAGING_LEVELS[level]['name']})

1. Verify Python 3.12+ is installed on the clean target machine (no cloud accounts required).
2. Install offline dependencies:
   `pip install -r requirements-cpu.txt`
3. Verify checksums and restore this bundle:
   `python -m tools.reproduce.package_bundle restore --bundle <THIS_DIR> --dest <TARGET_DIR>`
4. Launch the offline 1890s baseline & reviewer UI:
   `python -m reviewer --graph-dir <TARGET_DIR> --state-dir <TARGET_DIR>/review_state`
5. Rollback: keep previous dated bundle directories untouched; restore any prior verified bundle to roll back.
"""
    (out_dir / "RESTORE.md").write_text(restore_doc, encoding="utf-8", newline="\n")

    # Compute SHA256SUMS over every file except SHA256SUMS.json and bundle_manifest.json
    checksums: dict[str, str] = {}
    for fpath in sorted(out_dir.rglob("*")):
        if fpath.is_file() and fpath.name not in ("SHA256SUMS.json", "bundle_manifest.json"):
            rel = fpath.relative_to(out_dir).as_posix()
            checksums[rel] = _sha256_file(fpath)

    (out_dir / "SHA256SUMS.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    manifest = {
        "schema_version": "1.0",
        "exported_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "level": level,
        **PACKAGING_LEVELS[level],
        "source_id": source_id,
        "kept_dakota_entries": kept_dak,
        "kept_english_entries": len(kept_eng_rows),
        "excluded_by_policy": excluded_records,
        "excluded_by_policy_by_file": excluded_by_file,
        "policy_propagated_to_derived_artifacts": True,
        "files_count": len(checksums),
        "scorer_version": SCORER_VERSION,
    }
    (out_dir / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def verify_and_restore_bundle(bundle_dir: Path, dest_dir: Path) -> dict[str, Any]:
    bundle_dir = Path(bundle_dir)
    dest_dir = Path(dest_dir)
    sums_path = bundle_dir / "SHA256SUMS.json"
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not sums_path.is_file() or not manifest_path.is_file():
        return {"status": "FAIL", "checksums_verified": False, "errors": ["Missing SHA256SUMS.json or bundle_manifest.json"]}

    checksums = json.loads(sums_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, expected in checksums.items():
        fpath = bundle_dir / rel
        if not fpath.is_file():
            errors.append(f"Missing bundled file: {rel}")
        elif _sha256_file(fpath) != expected:
            errors.append(f"SHA-256 mismatch for {rel}")

    if errors:
        return {"status": "FAIL", "checksums_verified": False, "errors": errors}

    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel in checksums:
        src = bundle_dir / rel
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copy2(sums_path, dest_dir / "SHA256SUMS.json")
    shutil.copy2(manifest_path, dest_dir / "bundle_manifest.json")

    return {
        "status": "PASS",
        "checksums_verified": True,
        "restored_files": len(checksums),
        "dest_dir": str(dest_dir),
        "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export or restore a Level 0..4 Community Language Compiler bundle.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--level", type=int, choices=(0, 1, 2, 3, 4), required=True)
    p_exp.add_argument("--graph-dir", default="data/lexicon_graph")
    p_exp.add_argument("--task-dir", default="data/lexgym_tasks")
    p_exp.add_argument("--policy", default=None)
    p_exp.add_argument("--review-state", default=None)
    p_exp.add_argument("--source-id", default="riggs1890_fixture")
    p_exp.add_argument("--purpose", default="ci_verification")
    p_exp.add_argument("--recipient", default="local_operator")
    p_exp.add_argument("--out", required=True)

    p_res = sub.add_parser("restore")
    p_res.add_argument("--bundle", required=True)
    p_res.add_argument("--dest", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "export":
        res = export_level_bundle(
            level=args.level,
            graph_dir=Path(args.graph_dir),
            task_dir=Path(args.task_dir) if args.task_dir else None,
            out_dir=Path(args.out),
            policy_path=Path(args.policy) if args.policy else None,
            review_state_dir=Path(args.review_state) if args.review_state else None,
            source_id=args.source_id,
            purpose=args.purpose,
            recipient=args.recipient,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    res = verify_and_restore_bundle(Path(args.bundle), Path(args.dest))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
