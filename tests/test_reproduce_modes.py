"""Tests for the three explicit reproduction entry points (fixture, replay, rebuild)
and scan-to-extraction provenance schema."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.reproduce.driver import (
    FIXTURE_DIR,
    run_fixture,
    run_rebuild,
    run_replay,
    validate_scan_provenance,
)


def test_fixture_mode_runs_offline_and_never_claims_independent_replication(tmp_path: Path):
    assert FIXTURE_DIR.is_dir()
    assert (FIXTURE_DIR / "manifest.json").is_file()
    res = run_fixture(work_dir=tmp_path / "fixture_run")
    assert res["mode"] == "fixture"
    assert res["status"] == "PASS"
    assert res["claim_level"] == "fixture_verification_only"
    assert res["is_independent_replication"] is False
    assert res["is_scan_to_text_proof"] is False
    assert res["graph_report"]["dakota_entries"] > 0
    assert res["graph_report"]["english_entries"] > 0
    assert res["tasks_report"]["rl_train"]["total"] > 0
    assert res["mixed_sft_report"]["total"] > res["tasks_report"]["sft_train"]["total"]


def test_replay_mode_verifies_pinned_artifacts_without_claiming_source_rebuild(tmp_path: Path):
    res = run_replay(work_dir=tmp_path / "replay_run")
    assert res["mode"] == "replay"
    assert res["status"] == "PASS"
    assert res["claim_level"] == "dataset_replay"
    assert res["is_source_rebuild"] is False
    assert res["is_scan_to_text_proof"] is False
    assert res["digests"]["rl_train.jsonl"]["canonical_sha256"]
    assert res["counts"]["rl_train.jsonl"] == 68911
    assert res["counts"]["eval_heldout_rule.jsonl"] == 5284
    assert res["counts"]["eval_recall.jsonl"] == 600


def test_rebuild_mode_blocks_cleanly_when_extracted_source_missing(tmp_path: Path):
    incomplete = tmp_path / "incomplete_extracted"
    incomplete.mkdir()
    res = run_rebuild(extracted_dir=incomplete, work_dir=tmp_path / "rebuild_blocked")
    assert res["mode"] == "rebuild"
    assert res["status"] == "BLOCKED"
    assert res["is_scan_to_text_proof"] is False
    assert "empty" in res["reason"].lower() or "preflight" in res["reason"].lower()


def test_scan_to_extraction_provenance_validation():
    valid_record = {
        "schema_version": "1.0",
        "source_id": "riggs1890",
        "ocr_engine": "claude-sonnet-4-5",
        "ocr_engine_version": "claude-sonnet-4-5-20250929",
        "prompt_sha256": "a" * 64,
        "settings": {"temperature": 0.0, "max_tokens": 4096, "dpi": 300},
        "page_coordinates": [
            {"page_id": 95, "column": 1, "bbox_px": [110, 180, 940, 2720]},
        ],
        "human_review": {
            "reviewed": True,
            "reviewer_role": "archival_transcriber",
            "sampled_pages": [95, 371],
            "notes": "Checked column headers and nasal diacritics against scan.",
        },
        "error_samples": [
            {"entry_id": "page_095_entry_013", "field": "inflected_forms", "issue": "abayakpao vs abayakpan"}
        ],
    }
    validate_scan_provenance(valid_record)

    incomplete = dict(valid_record)
    del incomplete["human_review"]
    with pytest.raises(ValueError, match="human_review"):
        validate_scan_provenance(incomplete)


def test_cli_module_invocation_without_pythonpath(tmp_path: Path):
    out_json = tmp_path / "fixture_summary.json"
    env = {k: v for k, v in subprocess.os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-m", "tools.reproduce", "fixture", "--work-dir", str(tmp_path / "cli_fix"), "--report", str(out_json)],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "fixture"
    assert report["status"] == "PASS"
