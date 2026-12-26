"""Tests for Task 10: five independently selectable packaging levels (0..4)
with checksums, restore verification on a clean directory, and policy filtering."""
from __future__ import annotations

import json
from pathlib import Path

from lexgym.lineage import build_lineage_sidecar
from reviewer.store import ReviewStore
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


def test_policy_and_withdrawals_propagate_to_all_derived_bundle_artifacts(tmp_path: Path):
    """Denied or withdrawn records must never leak into English entries, edges,
    lookup indexes, SFT/RL/eval JSONLs, lineage sidecar, or Level 4 reviews."""
    work = tmp_path / "fixture_work"
    res = run_fixture(work_dir=work, fixture_dir=FIXTURE_DIR)
    assert res["status"] == "PASS"

    graph_dir = work / "lexicon_graph"
    task_dir = work / "lexgym_tasks"
    build_lineage_sidecar(graph_dir, task_dir, release_id="test-policy-leak")

    # Deny fix_p096_e006 (śuŋka) via explicit policy denial
    policy_data = json.loads((FIXTURE_DIR / "policy.json").read_text(encoding="utf-8"))
    policy_data["denials"] = [
        {
            "source_id": "riggs1890_fixture",
            "record_ids": ["fix_p096_e006"],
            "actions": ["*"],
            "reason": "Restricted by test policy",
        }
    ]
    policy_path = tmp_path / "restricted_policy.json"
    policy_path.write_text(json.dumps(policy_data, indent=2), encoding="utf-8")

    # Withdraw fix_p095_e010 (mini) and add mixed export-permission reviews via ReviewStore
    review_dir = tmp_path / "review_state"
    store = ReviewStore(graph_dir=graph_dir, state_dir=review_dir)
    store.withdraw_entry("fix_p095_e010", reviewer_id="custodian", reason="Withdrawn for test")
    rev_allowed = store.submit_review(
        entry_id="fix_p095_e001",
        action="correct",
        reviewer_id="rev_ok",
        proposed_gloss="to shave off carefully",
        downstream_permissions={"local_display": True, "evaluation": False, "training": False, "export": True},
        retain_narrative=True,
    )
    rev_no_export = store.submit_review(
        entry_id="fix_p095_e001",
        action="explain",
        reviewer_id="rev_private",
        narrative_correction="PRIVATE_INTERNAL_NOTE_NO_EXPORT",
        downstream_permissions={"local_display": True, "evaluation": False, "training": False, "export": False},
        retain_narrative=True,
    )
    rev_on_denied = store.submit_review(
        entry_id="fix_p096_e006",
        action="correct",
        reviewer_id="rev_denied",
        proposed_gloss="should not export because entry is denied",
        downstream_permissions={"local_display": True, "evaluation": False, "training": False, "export": True},
        retain_narrative=True,
    )

    bundle = tmp_path / "bundle_level_4"
    manifest = export_level_bundle(
        level=4,
        graph_dir=graph_dir,
        task_dir=task_dir,
        out_dir=bundle,
        policy_path=policy_path,
        review_state_dir=review_dir,
    )
    assert manifest["excluded_by_policy"] > 0
    assert manifest["policy_propagated_to_derived_artifacts"] is True

    denied_ids = {"fix_p096_e006", "fix_p095_e010", "fix_p371_e004", "fix_p371_e008"}
    denied_plains = {"śuŋka", "mini"}

    # 1. Graph files: dakota_entries, english_entries, edges
    dak_rows = [json.loads(line) for line in (bundle / "dakota_entries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    dak_ids = {r["entry_id"] for r in dak_rows}
    assert "fix_p096_e006" not in dak_ids
    assert "fix_p095_e010" not in dak_ids
    assert "fix_p095_e001" in dak_ids
    assert "fix_p095_e009" in dak_ids

    eng_rows = [json.loads(line) for line in (bundle / "english_entries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    eng_ids = {r["entry_id"] for r in eng_rows}
    assert "fix_p371_e004" not in eng_ids  # dog -> śuŋka
    assert "fix_p371_e008" not in eng_ids  # water -> mini
    assert "fix_p371_e003" in eng_ids      # bear -> mato (allowed)

    edge_rows = [json.loads(line) for line in (bundle / "edges.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for edge in edge_rows:
        assert edge["src"] not in denied_ids
        assert not (set(edge.get("dst_ids") or []) & denied_ids)

    # 2. Level 1 retrieval indexes
    for idx_name in ("lookup_index.json", "lookup_index_train.json"):
        idx = json.loads((bundle / idx_name).read_text(encoding="utf-8"))
        assert "śuŋka" not in idx
        assert "mini" not in idx
        assert "abahda" in idx

    # 3. Level 2 SFT files (single-turn and multi-turn lookup)
    for sft_name in ("sft_train.jsonl", "sft_mixed.jsonl"):
        sft_rows = [json.loads(line) for line in (bundle / sft_name).read_text(encoding="utf-8").splitlines() if line.strip()]
        assert sft_rows, f"Expected permitted rows in {sft_name}"
        for row in sft_rows:
            base_id = row["id"].split("#turn")[0]
            eid = base_id.split(":", 1)[1] if ":" in base_id else ""
            assert eid not in denied_ids, f"Denied entry leaked into {sft_name}: {row['id']}"
            # 2-hop lookups and root tasks targeting denied śuŋka / mini must also be excluded
            assert base_id not in {
                "lookup_root_gloss:fix_p096_e007",
                "lookup_root_gloss:fix_p095_e011",
                "root:fix_p096_e007",
                "root:fix_p095_e011",
            }, f"Derived row referencing denied root leaked into {sft_name}: {row['id']}"
            for msg in row["messages"]:
                if msg["role"] == "assistant":
                    for dp in denied_plains:
                        assert msg["content"].strip() != f"LOOKUP: {dp}"

    # 4. Level 3 RL, eval, and lineage sidecar files
    for task_name in ("rl_train.jsonl", "eval_heldout_rule.jsonl", "eval_recall.jsonl"):
        trows = [json.loads(line) for line in (bundle / task_name).read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in trows:
            info = row.get("info") or {}
            assert info.get("entry_id") not in denied_ids, f"Leaked into {task_name}: {row['id']}"
            assert info.get("target_entry_id") not in denied_ids, f"Target leaked into {task_name}: {row['id']}"
            assert info.get("target_plain") not in denied_plains, f"Target plain leaked into {task_name}: {row['id']}"

    sidecar_rows = [json.loads(line) for line in (bundle / "lineage_sidecar.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sidecar_rows
    for srow in sidecar_rows:
        for se in srow.get("source_entries") or []:
            assert se.get("entry_id") not in denied_ids, f"Leaked into lineage_sidecar: {srow['row_id']}"
        for obs in srow.get("observed_lookups") or []:
            assert obs not in denied_plains, f"Observed lookup leaked into lineage_sidecar: {srow['row_id']}"

    # 5. Level 4 reviews respect both entry denial and downstream_permissions.export
    rev_rows = [json.loads(line) for line in (bundle / "reviews.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rev_ids = {r["review_id"] for r in rev_rows}
    assert rev_allowed["review_id"] in rev_ids
    assert rev_no_export["review_id"] not in rev_ids
    assert rev_on_denied["review_id"] not in rev_ids
    assert "PRIVATE_INTERNAL_NOTE_NO_EXPORT" not in (bundle / "reviews.jsonl").read_text(encoding="utf-8")

    # 6. Bundle checksums still verify cleanly on restore
    restored = verify_and_restore_bundle(bundle, tmp_path / "restored_filtered")
    assert restored["status"] == "PASS"
    assert restored["checksums_verified"] is True


def test_expired_policy_exports_zero_records_across_all_derived_artifacts(tmp_path: Path):
    work = tmp_path / "fixture_work"
    res = run_fixture(work_dir=work, fixture_dir=FIXTURE_DIR)
    assert res["status"] == "PASS"

    policy_data = json.loads((FIXTURE_DIR / "policy.json").read_text(encoding="utf-8"))
    for grant in policy_data["grants"]:
        grant["expires_at"] = "2020-01-01T00:00:00Z"
    expired_policy = tmp_path / "expired_policy.json"
    expired_policy.write_text(json.dumps(policy_data, indent=2), encoding="utf-8")

    bundle = tmp_path / "bundle_expired"
    manifest = export_level_bundle(
        level=3,
        graph_dir=work / "lexicon_graph",
        task_dir=work / "lexgym_tasks",
        out_dir=bundle,
        policy_path=expired_policy,
    )
    assert manifest["kept_dakota_entries"] == 0
    assert manifest["kept_english_entries"] == 0
    assert manifest["excluded_by_policy"] > 0

    for fname in (
        "dakota_entries.jsonl",
        "english_entries.jsonl",
        "edges.jsonl",
        "sft_train.jsonl",
        "sft_mixed.jsonl",
        "rl_train.jsonl",
        "eval_heldout_rule.jsonl",
        "eval_recall.jsonl",
    ):
        lines = [line for line in (bundle / fname).read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines == [], f"Expired policy leaked rows into {fname}"

    for idx_name in ("lookup_index.json", "lookup_index_train.json"):
        assert json.loads((bundle / idx_name).read_text(encoding="utf-8")) == {}
