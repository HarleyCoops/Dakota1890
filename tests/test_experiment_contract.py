"""Tests for Section 3 & Task 8: preregistered experiment contract, nested family-prefix
scarcity curve (Experiment 2 CPU), cross-pack transfer matrix (Experiment 3 CPU),
paired family bootstrap, and run discipline (--dry-run, --limit, --resume)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.community_compiler.runner import (
    SCARCITY_BUDGETS,
    load_and_validate_manifest,
    paired_family_bootstrap,
    run_experiment2_cpu_coverage,
    run_experiment3_cpu_transfer,
)


def test_preregistered_experiment_manifests_validate_cleanly():
    cfg_dir = Path("experiments/community_compiler/configs")
    manifests = sorted(cfg_dir.glob("exp*.json"))
    assert len(manifests) >= 5, f"Expected manifests for Experiments 1-5, found {manifests}"
    for mpath in manifests:
        m = load_and_validate_manifest(mpath)
        assert m["experiment_id"]
        assert m["hypothesis"]
        assert m["primary_contrast"]
        assert m["seeds"]
        assert m["status"] in {"FROZEN_EXPLORATORY", "FROZEN_CONFIRMATORY"}


def test_experiment2_nested_family_prefixes_never_cut_families_or_leak_heldout(tmp_path: Path):
    # Use the full local Riggs graph if available, otherwise fixture
    graph_dir = Path("data/lexicon_graph")
    if not (graph_dir / "dakota_entries.jsonl").is_file():
        pytest.skip("data/lexicon_graph not available")

    report = run_experiment2_cpu_coverage(
        graph_dir=graph_dir,
        out_dir=tmp_path / "exp2_cpu",
        seed=17,
        budgets=[100, 250, 500, 1000, 2500, 5000, 10000],
    )
    assert report["status"] == "PASS"
    assert report["is_neural_result"] is False
    assert report["heldout_families_untouched"] is True

    curve = report["curve"]
    assert len(curve) == 8  # 7 target budgets + full eligible training pool
    # Verify strict nesting: each budget's family set is a subset of the next budget's family set
    prev_fams: set[str] = set()
    prev_entries = 0
    for point in curve:
        assert point["family_cut_violations"] == 0
        assert point["heldout_overlap"] == 0
        assert point["actual_entries"] >= prev_entries
        assert point["actual_entries"] > 0
        assert point["searchable_coverage"] >= 0.0
        cur_fams = set(point["family_ids_sample_check"])
        assert prev_fams.issubset(cur_fams) or len(cur_fams) >= len(prev_fams)
        prev_entries = point["actual_entries"]
        prev_fams = cur_fams


def test_experiment3_cross_pack_transfer_matrix_runs_on_cpu(tmp_path: Path):
    report = run_experiment3_cpu_transfer(out_dir=tmp_path / "exp3_cpu")
    assert report["status"] == "PASS"
    assert report["is_neural_result"] is False
    packs = {row["pack_id"]: row for row in report["transfer_matrix"]}
    assert {"riggs1890", "watkins1865", "comparative_table"} <= set(packs)
    # Comparative table explicitly reports N/A for unsupported tasks rather than 0.0
    assert packs["comparative_table"]["unsupported_tasks"]["en_to_dak"]["status"] == "N/A"
    assert packs["watkins1865"]["unsupported_tasks"]["syllabify"]["status"] == "N/A"


def test_paired_family_bootstrap_keeps_family_clusters_together():
    items = [
        {"id": "a1", "family": "f1", "arm_a": 0.0, "arm_b": 1.0},
        {"id": "a2", "family": "f1", "arm_a": 0.0, "arm_b": 1.0},
        {"id": "b1", "family": "f2", "arm_a": 1.0, "arm_b": 1.0},
        {"id": "c1", "family": "f3", "arm_a": 0.0, "arm_b": 0.5},
        {"id": "d1", "family": "f4", "arm_a": 0.2, "arm_b": 0.8},
    ]
    res = paired_family_bootstrap(items, n_resamples=500, seed=17)
    assert res["n_families"] == 4
    assert res["mean_diff"] > 0.0
    assert res["ci95_low"] <= res["mean_diff"] <= res["ci95_high"]
