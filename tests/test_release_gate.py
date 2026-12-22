"""Tests for Task 4: deterministic release gate verification (counts, splits,
scorer version, witness tier, raw vs canonical UTF-8 JSON digests, double-build
equality, and zero skipped generated-data tests)."""
from __future__ import annotations

import json
from pathlib import Path

from tools.reproduce.driver import FIXTURE_DIR
from tools.reproduce.release_gate import run_release_gate


def test_fixture_release_gate_verifies_double_build_determinism_and_digests(tmp_path: Path):
    res = run_release_gate(
        mode="fixture",
        work_dir=tmp_path / "gate_fixture",
        fixture_dir=FIXTURE_DIR,
    )
    assert res["status"] == "PASS", res
    assert res["double_build_identical"] is True
    assert res["scorer_version"] == "2026-11-10.2"
    assert res["split_audit"]["ok"] is True
    assert res["witness_tier_ok"] is True
    for fname in ("rl_train.jsonl", "eval_heldout_rule.jsonl", "eval_recall.jsonl", "sft_train.jsonl", "sft_mixed.jsonl", "lookup_index.json"):
        assert fname in res["digests"]
        d = res["digests"][fname]
        assert d["raw_sha256"] and d["canonical_sha256"]
        assert d["build1_canonical_sha256"] == d["build2_canonical_sha256"]


def test_release_gate_fails_if_pytest_skips_generated_data_test(tmp_path: Path):
    # Point pytest at an empty directory -> test_generated_data_gold_and_leakage gets skipped -> gate MUST fail
    from tools.reproduce.release_gate import verify_pytest_no_skips

    empty_tasks = tmp_path / "empty_tasks"
    empty_tasks.mkdir()
    check = verify_pytest_no_skips(empty_tasks)
    assert check["passed"] is False
    assert check["skipped"] >= 1
