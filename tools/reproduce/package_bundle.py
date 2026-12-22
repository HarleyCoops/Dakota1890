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
import shutil
from pathlib import Path
from typing import Any

from lexgym.policy import PolicyEngine, PolicySet
from lexgym.scoring import SCORER_VERSION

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

    graph_dir = Path(graph_dir)
    task_dir = Path(task_dir) if task_dir else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_engine = PolicyEngine(PolicySet.from_file(policy_path)) if policy_path else None
    excluded_records = 0

    # Level 0+: Policy-filtered cited dictionary records
    dak_src = graph_dir / "dakota_entries.jsonl"
    dak_dst = out_dir / "dakota_entries.jsonl"
    kept_dak = 0
    if dak_src.is_file():
        with dak_dst.open("w", encoding="utf-8", newline="\n") as out_h:
            for line in dak_src.open(encoding="utf-8"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                if policy_engine is not None:
                    dec = policy_engine.check(
                        action="export",
                        source_id=source_id,
                        record_id=str(rec.get("entry_id", "")),
                        purpose=purpose,
                        recipient=recipient,
                    )
                    if not dec.allowed:
                        excluded_records += 1
                        continue
                out_h.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept_dak += 1

    _copy_if_exists(graph_dir / "english_entries.jsonl", out_dir / "english_entries.jsonl")
    _copy_if_exists(graph_dir / "edges.jsonl", out_dir / "edges.jsonl")
    _copy_if_exists(graph_dir / "report.json", out_dir / "graph_report.json")
    if policy_path and Path(policy_path).is_file():
        shutil.copy2(policy_path, out_dir / "policy.json")

    # Level 1+: Retrieval indexes (open-book + train-isolated)
    if level >= 1 and task_dir:
        _copy_if_exists(task_dir / "lookup_index.json", out_dir / "lookup_index.json")
        _copy_if_exists(task_dir / "lookup_index_train.json", out_dir / "lookup_index_train.json")

    # Level 2+: SFT data + compatible base model instructions
    if level >= 2 and task_dir:
        _copy_if_exists(task_dir / "sft_train.jsonl", out_dir / "sft_train.jsonl")
        _copy_if_exists(task_dir / "sft_mixed.jsonl", out_dir / "sft_mixed.jsonl")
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

    # Level 3+: Verifier-backed GRPO task bank & evaluation splits
    if level >= 3 and task_dir:
        _copy_if_exists(task_dir / "rl_train.jsonl", out_dir / "rl_train.jsonl")
        _copy_if_exists(task_dir / "eval_heldout_rule.jsonl", out_dir / "eval_heldout_rule.jsonl")
        _copy_if_exists(task_dir / "eval_recall.jsonl", out_dir / "eval_recall.jsonl")
        _copy_if_exists(task_dir / "lineage_sidecar.jsonl", out_dir / "lineage_sidecar.jsonl")

    # Level 4: Approved corrections, withdrawal tombstones, dependency ledger
    if level >= 4 and review_state_dir:
        rsd = Path(review_state_dir)
        _copy_if_exists(rsd / "reviews.jsonl", out_dir / "reviews.jsonl")
        _copy_if_exists(rsd / "withdrawals.jsonl", out_dir / "withdrawals.jsonl")
        _copy_if_exists(rsd / "artifact_dependencies.jsonl", out_dir / "artifact_dependencies.jsonl")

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
        "excluded_by_policy": excluded_records,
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
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    res = verify_and_restore_bundle(Path(args.bundle), Path(args.dest))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
