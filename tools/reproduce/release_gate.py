"""Deterministic release gate verifier for fixture and full rebuild runs.

Checks every expected file, row count, split integrity, scorer version, witness
tier, raw byte SHA-256 and canonical UTF-8 JSON digest (sorted object keys,
preserved array/row order, no text normalization), verifies a second clean
build produces identical canonical digests, and asserts `tests/test_lexgym.py`
passes with ZERO skipped tests on generated data.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from lexgym.lineage import audit_split_integrity, build_lineage_sidecar
from lexgym.scoring import SCORER_VERSION, SCORER_VERSIONS
from lexgym.source_manifest import DEFAULT_RIGGS_MANIFEST
from tools.reproduce.driver import (
    FIXTURE_DIR,
    REPO_ROOT,
    run_fixture,
    run_rebuild,
)

EXPECTED_TASK_FILES = (
    "rl_train.jsonl",
    "eval_heldout_rule.jsonl",
    "eval_recall.jsonl",
    "sft_train.jsonl",
    "sft_mixed.jsonl",
    "lookup_index.json",
    "lookup_index_train.json",
)


def verify_pytest_no_skips(task_dir: Path) -> dict[str, Any]:
    """Run `python -m pytest tests/test_lexgym.py -v -rs` pointing at task_dir.
    Any skipped test fails the release gate."""
    env = {k: v for k, v in subprocess.os.environ.items() if k != "PYTHONPATH"}
    env["LEXGYM_TASKS_DIR"] = str(Path(task_dir).resolve())
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "tests/test_lexgym.py", "-v", "-rs"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m_skip = re.search(r"(\d+)\s+skipped", out)
    skipped = int(m_skip.group(1)) if m_skip else 0
    m_pass = re.search(r"(\d+)\s+passed", out)
    passed_count = int(m_pass.group(1)) if m_pass else 0
    ok = proc.returncode == 0 and skipped == 0 and passed_count >= 13
    return {
        "passed": ok,
        "returncode": proc.returncode,
        "passed_count": passed_count,
        "skipped": skipped,
        "output": out.strip(),
    }


def _check_witness_tiers(task_dir: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    rl_path = task_dir / "rl_train.jsonl"
    if not rl_path.is_file():
        return False, ["missing rl_train.jsonl"]
    e2d_count = 0
    for line in rl_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("task") == "en_to_dak":
            e2d_count += 1
            tier = (row.get("info") or {}).get("gold_tier")
            if tier != "two_witnesses":
                errors.append(f"rl_train row {row['id']} has gold_tier={tier!r}, expected 'two_witnesses'")
    if e2d_count == 0:
        errors.append("No two-witness en_to_dak rows found in rl_train.jsonl")
    return len(errors) == 0, errors


def run_release_gate(
    *,
    mode: str,
    work_dir: Path,
    extracted_dir: Path | None = None,
    manifest_path: Path = DEFAULT_RIGGS_MANIFEST,
    fixture_dir: Path = FIXTURE_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    b1_dir = work_dir / "build_1"
    b2_dir = work_dir / "build_2"

    if mode == "fixture":
        res1 = run_fixture(work_dir=b1_dir, fixture_dir=fixture_dir, seed=seed)
        res2 = run_fixture(work_dir=b2_dir, fixture_dir=fixture_dir, seed=seed)
    elif mode == "rebuild":
        if extracted_dir is None:
            raise ValueError("extracted_dir is required for rebuild release gate")
        res1 = run_rebuild(extracted_dir=extracted_dir, work_dir=b1_dir, manifest_path=manifest_path, seed=seed)
        if res1["status"] != "PASS":
            return {"mode": mode, "status": res1["status"], "reason": res1.get("reason"), "build_1": res1}
        res2 = run_rebuild(extracted_dir=extracted_dir, work_dir=b2_dir, manifest_path=manifest_path, seed=seed)
    else:
        raise ValueError(f"Unsupported release gate mode: {mode!r}")

    if res1["status"] != "PASS" or res2["status"] != "PASS":
        return {"mode": mode, "status": "FAIL", "build_1": res1, "build_2": res2}

    graph1 = b1_dir / "lexicon_graph"
    tasks1 = b1_dir / "lexgym_tasks"
    tasks2 = b2_dir / "lexgym_tasks"

    missing_files = [f for f in EXPECTED_TASK_FILES if not (tasks1 / f).is_file()]
    double_build_identical = True
    digest_report: dict[str, Any] = {}
    for fname in EXPECTED_TASK_FILES:
        d1 = res1.get("digests", {}).get(fname)
        d2 = res2.get("digests", {}).get(fname)
        if d1 is None or d2 is None:
            from tools.reproduce.driver import canonical_file_digest
            if (tasks1 / fname).is_file() and (tasks2 / fname).is_file():
                d1 = canonical_file_digest(tasks1 / fname)
                d2 = canonical_file_digest(tasks2 / fname)
            else:
                double_build_identical = False
                continue
        same = (
            d1["canonical_sha256"] == d2["canonical_sha256"]
            and d1["raw_lf_sha256"] == d2["raw_lf_sha256"]
            and d1["rows"] == d2["rows"]
        )
        if not same:
            double_build_identical = False
        digest_report[fname] = {
            "rows": d1["rows"],
            "raw_sha256": d1["raw_sha256"],
            "raw_lf_sha256": d1["raw_lf_sha256"],
            "canonical_sha256": d1["canonical_sha256"],
            "build1_canonical_sha256": d1["canonical_sha256"],
            "build2_canonical_sha256": d2["canonical_sha256"],
            "identical": same,
        }

    split_audit = audit_split_integrity(graph1, tasks1)
    lineage_summary = build_lineage_sidecar(graph1, tasks1, release_id=f"{mode}-gate")
    witness_ok, witness_errors = _check_witness_tiers(tasks1)
    pytest_check = verify_pytest_no_skips(tasks1)

    all_ok = (
        not missing_files
        and double_build_identical
        and split_audit["ok"]
        and witness_ok
        and pytest_check["passed"]
    )

    return {
        "mode": mode,
        "status": "PASS" if all_ok else "FAIL",
        "scorer_version": SCORER_VERSION,
        "scorer_versions": SCORER_VERSIONS,
        "missing_files": missing_files,
        "double_build_identical": double_build_identical,
        "witness_tier_ok": witness_ok,
        "witness_errors": witness_errors,
        "split_audit": {
            "ok": split_audit["ok"],
            "violations": split_audit["violations"],
            "train_families": split_audit["train_families"],
            "heldout_families": split_audit["heldout_families"],
            "train_index_clean": split_audit["train_index_clean"],
            "closed_book_tools_disabled": split_audit["closed_book_tools_disabled"],
            "recall_is_training_vocabulary": split_audit["recall_is_training_vocabulary"],
        },
        "lineage_summary": lineage_summary,
        "pytest": pytest_check,
        "digests": digest_report,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic release gate for Community Language Compiler.")
    ap.add_argument("--mode", choices=("fixture", "rebuild"), default="fixture")
    ap.add_argument("--work-dir", default="lexgym_runs/release_gate")
    ap.add_argument("--extracted", default=None)
    ap.add_argument("--manifest", default=str(DEFAULT_RIGGS_MANIFEST))
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)

    res = run_release_gate(
        mode=args.mode,
        work_dir=Path(args.work_dir),
        extracted_dir=Path(args.extracted) if args.extracted else None,
        manifest_path=Path(args.manifest),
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
