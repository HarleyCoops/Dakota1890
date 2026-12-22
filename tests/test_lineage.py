"""Tests for Task 3: provenance lineage sidecar, normalization collision audit,
cross-split leakage detection, and training-time tool observation isolation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from lexgym import build_graph, tasks as lexgym_tasks
from lexgym.lineage import (
    audit_normalization_collisions,
    audit_split_integrity,
    build_lineage_sidecar,
    filter_training_lookup_index,
    trace_row,
)
from lexgym.scoring import score
from tools.reproduce.driver import FIXTURE_DIR, run_fixture


def test_lineage_sidecar_traces_source_entry_family_task_sft_score_and_two_hop(tmp_path: Path):
    """Trace source -> entry -> family -> task -> SFT turn / RL row -> score,
    including BOTH entries in a two-hop lookup_root_gloss trace."""
    work = tmp_path / "fixture_lineage"
    res = run_fixture(work_dir=work, fixture_dir=FIXTURE_DIR)
    assert res["status"] == "PASS"

    graph_dir = work / "lexicon_graph"
    task_dir = work / "lexgym_tasks"
    sidecar_path = task_dir / "lineage_sidecar.jsonl"

    summary = build_lineage_sidecar(
        graph_dir=graph_dir,
        task_dir=task_dir,
        release_id="fixture-v1",
        out_path=sidecar_path,
    )
    assert sidecar_path.is_file()
    assert summary["rl_rows_traced"] == res["tasks_report"]["rl_train"]["total"]
    assert summary["heldout_rows_traced"] == res["tasks_report"]["eval_heldout_rule"]["total"]
    assert summary["recall_rows_traced"] == res["tasks_report"]["eval_recall"]["total"]
    assert summary["sft_mixed_rows_traced"] == res["mixed_sft_report"]["total"]

    records = [json.loads(line) for line in sidecar_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Every record is keyed by release_id, artifact, row_id
    for rec in records:
        assert rec["release_id"] == "fixture-v1"
        assert rec["artifact"] in {"rl_train", "eval_heldout_rule", "eval_recall", "sft_train", "sft_mixed"}
        assert rec["row_id"]
        assert rec["source_entries"]
        assert "raw_glyphs" in rec["source_entries"][0]

    # Verify two-hop trace includes BOTH the derived word entry AND the root target entry
    two_hop_rl = [r for r in records if r["artifact"] == "rl_train" and r["task"] == "lookup_root_gloss"]
    assert two_hop_rl, "Fixture must produce at least one two-hop lookup_root_gloss RL row"
    hop_rec = two_hop_rl[0]
    assert len(hop_rec["source_entries"]) == 2
    roles = {e["role"] for e in hop_rec["source_entries"]}
    assert roles == {"query_entry", "target_root_entry"}
    assert hop_rec["source_entries"][0]["entry_id"] != hop_rec["source_entries"][1]["entry_id"]

    # Verify gold scoring trace matches deterministic scorer
    rl_rows = [json.loads(l) for l in (task_dir / "rl_train.jsonl").read_text(encoding="utf-8").splitlines()]
    sample = rl_rows[0]
    gold_reward, _ = score(sample, f"ANSWER: {sample['answer']}")
    traced = trace_row(sidecar_path, release_id="fixture-v1", artifact="rl_train", row_id=sample["id"])
    assert traced is not None
    assert traced["gold_score"] == pytest.approx(gold_reward)
    assert traced["scorer_version"]


def test_training_lookup_index_excludes_heldout_while_openbook_eval_includes_it(tmp_path: Path):
    """Training-time tool observations must exclude held-out families; open-book eval index includes them."""
    work = tmp_path / "fixture_tool_iso"
    run_fixture(work_dir=work, fixture_dir=FIXTURE_DIR)
    graph_dir = work / "lexicon_graph"
    task_dir = work / "lexgym_tasks"

    dak = [json.loads(l) for l in (graph_dir / "dakota_entries.jsonl").read_text(encoding="utf-8").splitlines()]
    heldout_plains = {r["plain"] for r in dak if r["split"] == "heldout"}
    assert heldout_plains, "Fixture must contain held-out families (maka, paha)"

    full_index = json.loads((task_dir / "lookup_index.json").read_text(encoding="utf-8"))
    # Open-book test index explicitly allows held-out content
    assert heldout_plains & set(full_index.keys())

    # Training-time lookup index excludes ALL held-out content
    train_index = filter_training_lookup_index(graph_dir, full_index)
    assert not (heldout_plains & set(train_index.keys()))
    # And no entry text in the training index may mention a held-out family's entry_id or headword via cross-split exposure
    assert (task_dir / "lookup_index_train.json").is_file()
    saved_train_index = json.loads((task_dir / "lookup_index_train.json").read_text(encoding="utf-8"))
    assert not (heldout_plains & set(saved_train_index.keys()))


def test_audit_detects_cross_split_collision_and_corrupt_variants(tmp_path: Path):
    """Inject cross-split leakage (alias/reverse/lookup transcript) and verify audit_split_integrity catches it."""
    work = tmp_path / "fixture_corrupt"
    run_fixture(work_dir=work, fixture_dir=FIXTURE_DIR)
    graph_dir = work / "lexicon_graph"
    task_dir = work / "lexgym_tasks"

    # Clean fixture passes strict split integrity check
    clean_audit = audit_split_integrity(graph_dir, task_dir)
    assert clean_audit["ok"] is True, clean_audit
    assert clean_audit["recall_is_training_vocabulary"] is True
    assert clean_audit["closed_book_tools_disabled"] is True

    # Corrupt 1: leak a held-out word into rl_train without an info.family key (e.g., via en_to_dak)
    rl_path = task_dir / "rl_train.jsonl"
    orig_rl = rl_path.read_text(encoding="utf-8")
    leaked_row = {
        "id": "en_to_dak:corrupt_leak_001",
        "task": "en_to_dak",
        "split": "train",
        "prompt": "Give the Dakota word for the English word: earth (n.)",
        "answer": "maka",  # maka is in heldout!
        "accepted": ["maka"],
        "info": {"entry_id": "corrupt_leak_001", "page": 371, "source_image": "x.jpg", "gold_tier": "two_witnesses"},
    }
    rl_path.write_text(orig_rl + json.dumps(leaked_row) + "\n", encoding="utf-8")

    corrupt_audit = audit_split_integrity(graph_dir, task_dir)
    assert corrupt_audit["ok"] is False
    assert any("maka" in v for v in corrupt_audit["violations"])

    # Restore rl_train and test Corrupt 2: leak held-out entry into sft_mixed lookup transcript
    rl_path.write_text(orig_rl, encoding="utf-8")
    sft_mixed_path = task_dir / "sft_mixed.jsonl"
    orig_mixed = sft_mixed_path.read_text(encoding="utf-8")
    leaked_turn = {
        "id": "lookup_gloss:corrupt_turn#turn1",
        "task": "lookup_gloss",
        "messages": [
            {"role": "system", "content": "LOOKUP system"},
            {"role": "user", "content": "Read the dictionary. What is the English definition of the Dakota word maka?"},
            {"role": "assistant", "content": "LOOKUP: maka"},
            {"role": "user", "content": "ENTRY: ma-ka', n., the earth, ground (scan page 95)"},
            {"role": "assistant", "content": "ANSWER: the earth, ground"},
        ],
    }
    sft_mixed_path.write_text(orig_mixed + json.dumps(leaked_turn) + "\n", encoding="utf-8")
    corrupt_audit2 = audit_split_integrity(graph_dir, task_dir)
    assert corrupt_audit2["ok"] is False
    assert any("lookup" in v.lower() or "maka" in v for v in corrupt_audit2["violations"])


def test_normalization_collision_audit_preserves_raw_glyphs():
    entries = [
        {"entry_id": "e1", "headword_raw": "Šuη'-ka", "plain": "śuŋka"},
        {"entry_id": "e2", "headword_raw": "śuŋ'-ka", "plain": "śuŋka"},
        {"entry_id": "e3", "headword_raw": "ma-to'", "plain": "mato"},
    ]
    report = audit_normalization_collisions(entries)
    assert report["canon_collision_count"] == 1
    assert report["plain_collision_count"] == 1
    assert set(report["canon_collisions"][0]["raw_forms"]) == {"Šuη'-ka", "śuŋ'-ka"}
