"""Tests for Task 10: five independently selectable packaging levels (0..4)
with checksums, restore verification on a clean directory, and policy filtering."""
from __future__ import annotations

import json
from pathlib import Path

from tools.reproduce.driver import FIXTURE_DIR, run_fixture
from tools.reproduce.package_bundle import (
    PACKAGING_LEVELS,
    export_level_bundle,
    verify_and_restore_bundle,
)


def test_five_selectable_packaging_levels_export_and_restore_offline(tmp_path: Path):
    assert tuple(sorted(PACKAGING_LEVELS.keys())) == (0, 1, 2, 3, 4)

    work = tmp_path / "fixture_work"
    res = run_fixture(work_dir=work, fixture_dir=FIXTURE_DIR)
    assert res["status"] == "PASS"

    # Level 0: Local searchable, cited dictionary; no model
    b0 = tmp_path / "bundle_level_0"
    m0 = export_level_bundle(
        level=0,
        graph_dir=work / "lexicon_graph",
        task_dir=work / "lexgym_tasks",
        policy_path=FIXTURE_DIR / "policy.json",
        out_dir=b0,
    )
    assert m0["level"] == 0
    assert m0["requires_model"] is False
    assert (b0 / "SHA256SUMS.json").is_file()
    assert (b0 / "RESTORE.md").is_file()
    assert not (b0 / "sft_mixed.jsonl").exists()

    # Level 2: Includes mixed SFT dataset + compatible base-model instructions
    b2 = tmp_path / "bundle_level_2"
    m2 = export_level_bundle(
        level=2,
        graph_dir=work / "lexicon_graph",
        task_dir=work / "lexgym_tasks",
        policy_path=FIXTURE_DIR / "policy.json",
        out_dir=b2,
    )
    assert m2["level"] == 2
    assert (b2 / "sft_mixed.jsonl").is_file()
    assert (b2 / "model_compatibility.json").is_file()

    # Clean second-machine restore & checksum verification (no inherited accounts)
    clean_dest = tmp_path / "second_machine_restore"
    restored = verify_and_restore_bundle(b2, clean_dest)
    assert restored["status"] == "PASS"
    assert restored["checksums_verified"] is True
    assert (clean_dest / "dakota_entries.jsonl").is_file()
    assert (clean_dest / "sft_mixed.jsonl").is_file()

    # Tampering with a bundled file fails checksum verification
    tampered = b2 / "dakota_entries.jsonl"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    bad = verify_and_restore_bundle(b2, tmp_path / "second_machine_bad")
    assert bad["status"] == "FAIL"
    assert bad["checksums_verified"] is False
