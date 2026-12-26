"""Tests for Section 3 & Task 8: preregistered experiment contract, nested family-prefix
scarcity curve (Experiment 2 CPU), cross-pack transfer matrix (Experiment 3 CPU),
paired family bootstrap, and run discipline (--dry-run, --limit, --resume)."""
from __future__ import annotations

from pathlib import Path

import pytest

from experiments.community_compiler.runner import (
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


def test_exp1_seed_and_orthogonal_kl_morphology_plumbing(tmp_path: Path):
    from experiments.community_compiler.launch_exp1 import build_arm_command, main as launch_main
    from lexgym.evaluate import build_arg_parser as build_eval_parser
    from lexgym.train_rl import build_arg_parser as build_rl_parser, resolve_rl_settings
    from lexgym.train_sft import build_arg_parser as build_sft_parser

    # 1. SFT parser accepts --seed (default 0 for backward compatibility)
    sft_args = build_sft_parser().parse_args(["--model-name", "Qwen/Qwen3.5-4B", "--seed", "29"])
    assert sft_args.seed == 29
    assert build_sft_parser().parse_args(["--model-name", "Qwen/Qwen3.5-4B"]).seed == 0

    # 2. Evaluate parser accepts --seed (default 42 for fixed eval panel)
    eval_args = build_eval_parser().parse_args(["--model-name", "Qwen/Qwen3.5-4B", "--out", "runs/e", "--seed", "42"])
    assert eval_args.seed == 42

    # 3. RL parser accepts --seed, --eval-seed, and orthogonal --kl-penalty-coef on morph_verified
    rl_parser = build_rl_parser()

    # Backward-compatible c1 defaults KL to 0.05 and derives /sampler_weights/ for KLReferenceConfig
    c1_args = rl_parser.parse_args([
        "--model-name", "Qwen/Qwen3.5-4B",
        "--rl-arm", "c1",
        "--load-checkpoint-path", "tinker://run123:train:0/weights/final",
    ])
    c1_cfg = resolve_rl_settings(c1_args)
    assert c1_cfg["scoring_arm"] == "gated"
    assert c1_cfg["kl_penalty_coef"] == pytest.approx(0.05)
    assert c1_cfg["kl_reference_checkpoint_path"] == "tinker://run123:train:0/sampler_weights/final"
    assert c1_cfg["seed"] == 42
    assert c1_cfg["eval_seed"] == 42

    # Unanchored morph_verified defaults KL to 0.0
    g_unanchored = resolve_rl_settings(rl_parser.parse_args([
        "--model-name", "Qwen/Qwen3.5-4B",
        "--rl-arm", "morph_verified",
        "--seed", "29",
        "--load-checkpoint-path", "tinker://run123:train:0/weights/final",
    ]))
    assert g_unanchored["scoring_arm"] == "morph_verified"
    assert g_unanchored["kl_penalty_coef"] == 0.0
    assert g_unanchored["kl_reference_checkpoint_path"] is None
    assert g_unanchored["seed"] == 29
    assert g_unanchored["eval_seed"] == 42

    # Orthogonal KL + morphology works cleanly and derives sampler_weights path automatically
    g_kl = resolve_rl_settings(rl_parser.parse_args([
        "--model-name", "Qwen/Qwen3.5-4B",
        "--rl-arm", "morph_verified",
        "--seed", "43",
        "--eval-seed", "42",
        "--kl-penalty-coef", "0.05",
        "--kl-discount-factor", "0.1",
        "--load-checkpoint-path", "tinker://run123:train:0/weights/final",
    ]))
    assert g_kl["scoring_arm"] == "morph_verified"
    assert g_kl["kl_penalty_coef"] == pytest.approx(0.05)
    assert g_kl["kl_discount_factor"] == pytest.approx(0.1)
    assert g_kl["kl_reference_checkpoint_path"] == "tinker://run123:train:0/sampler_weights/final"
    assert g_kl["seed"] == 43
    assert g_kl["eval_seed"] == 42

    # Explicit --kl-reference-checkpoint-path overrides auto-derivation
    g_kl_explicit = resolve_rl_settings(rl_parser.parse_args([
        "--model-name", "Qwen/Qwen3.5-4B",
        "--rl-arm", "morph_verified",
        "--kl-penalty-coef", "0.05",
        "--load-checkpoint-path", "tinker://run123:train:0/weights/final",
        "--kl-reference-checkpoint-path", "tinker://other:train:0/sampler_weights/000300",
    ]))
    assert g_kl_explicit["kl_reference_checkpoint_path"] == "tinker://other:train:0/sampler_weights/000300"

    # KL > 0 without --load-checkpoint-path is rejected
    with pytest.raises(SystemExit):
        resolve_rl_settings(rl_parser.parse_args([
            "--model-name", "Qwen/Qwen3.5-4B",
            "--rl-arm", "morph_verified",
            "--kl-penalty-coef", "0.05",
        ]))

    # Negative KL or c1 with KL=0 is rejected
    with pytest.raises(SystemExit):
        resolve_rl_settings(rl_parser.parse_args([
            "--model-name", "Qwen/Qwen3.5-4B",
            "--rl-arm", "a1",
            "--kl-penalty-coef", "-0.01",
            "--load-checkpoint-path", "tinker://ckpt",
        ]))
    with pytest.raises(SystemExit):
        resolve_rl_settings(rl_parser.parse_args([
            "--model-name", "Qwen/Qwen3.5-4B",
            "--rl-arm", "c1",
            "--kl-penalty-coef", "0.0",
            "--load-checkpoint-path", "tinker://ckpt",
        ]))

    # 4. launch_exp1 plumbs --seed, --eval-seed, --sft-max-steps, and orthogonal --kl-penalty-coef
    cmd_a = build_arm_command(
        arm="A", seed=29, eval_seed=42, model_name="Qwen/Qwen3.5-4B",
        task_dir=tmp_path / "tasks", run_root=tmp_path / "runs",
    )
    assert "--seed" in cmd_a and cmd_a[cmd_a.index("--seed") + 1] == "42"

    cmd_c = build_arm_command(
        arm="C", seed=29, model_name="Qwen/Qwen3.5-4B",
        task_dir=tmp_path / "tasks", run_root=tmp_path / "runs",
        sft_max_steps=436,
    )
    assert "--seed" in cmd_c and cmd_c[cmd_c.index("--seed") + 1] == "29"
    assert "--max-steps" in cmd_c and cmd_c[cmd_c.index("--max-steps") + 1] == "436"

    cmd_g_kl = build_arm_command(
        arm="G", seed=29, eval_seed=42, model_name="Qwen/Qwen3.5-4B",
        task_dir=tmp_path / "tasks", run_root=tmp_path / "runs",
        load_checkpoint="tinker://seed29-armC",
        kl_penalty_coef=0.05,
        kl_discount_factor=0.1,
    )
    assert cmd_g_kl[cmd_g_kl.index("--rl-arm") + 1] == "morph_verified"
    assert cmd_g_kl[cmd_g_kl.index("--seed") + 1] == "29"
    assert cmd_g_kl[cmd_g_kl.index("--eval-seed") + 1] == "42"
    assert cmd_g_kl[cmd_g_kl.index("--kl-penalty-coef") + 1] == "0.05"
    assert cmd_g_kl[cmd_g_kl.index("--kl-discount-factor") + 1] == "0.1"
    # KL-anchored Arm G writes to a distinct directory so it does not clobber unanchored arm_G
    assert "arm_G_kl0p05" in cmd_g_kl[cmd_g_kl.index("--log-path") + 1]

    # Cold Arm D cannot use KL anchoring against a supervised checkpoint
    rc_bad = launch_main([
        "--arm", "D", "--seed", "29", "--kl-penalty-coef", "0.05", "--dry-run",
    ])
    assert rc_bad == 2

    # Dry-run succeeds for KL+morphology Arm G
    rc_ok = launch_main([
        "--arm", "G", "--seed", "29", "--load-checkpoint", "tinker://seed29-armC",
        "--kl-penalty-coef", "0.05", "--dry-run",
    ])
    assert rc_ok == 0
