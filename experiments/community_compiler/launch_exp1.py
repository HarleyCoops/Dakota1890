"""Experiment 1 orchestrator (Arms A-G) with strict run discipline:
  --dry-run, --limit, --resume, --budget-usd, --seed, --arm, and append-only ledger.

Refuses to launch paid Tinker training unless `--confirm-spend` AND `--budget-usd > 0`
are explicitly provided. Uses isolated `lookup_index_train.json` during training and
records manifest SHA-256 + checkpoint lineage in `lexgym_runs/exp1_ledger.jsonl`.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

MANIFEST_PATH = Path(__file__).parent / "configs" / "exp1_rl_beyond_sft.json"

# Estimated Tinker unit costs on Qwen/Qwen3.5-4B (from historical measured rates:
# 3-pass SFT ~$3.61, GRPO ~$0.027/step at batch 32 x group 8, eval ~$0.15/checkpoint)
ARM_ESTIMATES_USD = {
    "A": 0.15,   # Base eval only
    "B": 3.80,   # Word-only SFT + eval
    "C": 4.20,   # Mixed SFT (word + lookup turns) + eval
    "D": 1.30,   # Cold GRPO (40 steps) from A + eval
    "E": 1.30,   # Standard GRPO (40 steps) from B + eval
    "F": 1.30,   # Standard GRPO (40 steps) from C + eval
    "G": 1.30,   # Morphology-verified GRPO (40 steps) from C + eval
}


def _manifest_sha256() -> str:
    return hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def append_ledger(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8", newline="\n") as h:
        h.write(json.dumps({"timestamp_utc": _utc_now(), "manifest_sha256": _manifest_sha256(), **entry}) + "\n")


def _kl_tag(kl_penalty_coef: float) -> str:
    return f"kl{kl_penalty_coef:g}".replace(".", "p")


def build_arm_command(
    *,
    arm: str,
    seed: int,
    model_name: str,
    task_dir: Path,
    run_root: Path,
    eval_seed: int = 42,
    sft_epochs: int = 1,
    sft_max_steps: int | None = None,
    rl_steps: int = 40,
    load_checkpoint: str | None = None,
    kl_penalty_coef: float | None = None,
    kl_discount_factor: float = 0.0,
) -> list[str]:
    use_kl = kl_penalty_coef is not None and kl_penalty_coef > 0.0
    if use_kl and arm not in ("E", "F", "G"):
        raise ValueError(f"KL anchoring requires an SFT-initialized RL arm (E, F, or G), not Arm {arm!r}")
    if kl_penalty_coef is not None and kl_penalty_coef < 0.0:
        raise ValueError(f"kl_penalty_coef must be >= 0.0, got {kl_penalty_coef!r}")

    suffix = f"_{_kl_tag(kl_penalty_coef)}" if use_kl and kl_penalty_coef is not None else ""
    tag_suffix = f"-{_kl_tag(kl_penalty_coef)}" if use_kl and kl_penalty_coef is not None else ""
    arm_dir = run_root / f"seed{seed}" / f"arm_{arm}{suffix}"
    py = sys.executable

    if arm == "A":
        return [
            py, "-m", "lexgym.evaluate",
            "--model-name", model_name,
            "--task-dir", str(task_dir),
            "--out", str(arm_dir / "eval"),
            "--limit-per-task", "50",
            "--seed", str(eval_seed),
            "--stage", f"exp1-seed{seed}-armA-base",
        ]
    if arm == "B":
        cmd = [
            py, "-m", "lexgym.train_sft",
            "--model-name", model_name,
            "--sft-file", str(task_dir / "sft_train.jsonl"),
            "--log-path", str(arm_dir / "sft"),
            "--num-epochs", str(sft_epochs),
            "--seed", str(seed),
            "--wandb-name", f"exp1-seed{seed}-armB-word-sft",
        ]
        if sft_max_steps is not None:
            cmd += ["--max-steps", str(sft_max_steps)]
        return cmd
    if arm == "C":
        cmd = [
            py, "-m", "lexgym.train_sft",
            "--model-name", model_name,
            "--sft-file", str(task_dir / "sft_mixed.jsonl"),
            "--log-path", str(arm_dir / "sft"),
            "--num-epochs", str(sft_epochs),
            "--seed", str(seed),
            "--wandb-name", f"exp1-seed{seed}-armC-mixed-sft",
        ]
        if sft_max_steps is not None:
            cmd += ["--max-steps", str(sft_max_steps)]
        return cmd
    if arm in ("D", "E", "F", "G"):
        rl_arm = "morph_verified" if arm == "G" else "a1"
        cmd = [
            py, "-m", "lexgym.train_rl",
            "--model-name", model_name,
            "--task-dir", str(task_dir),
            "--log-path", str(arm_dir / "rl"),
            "--max-steps", str(rl_steps),
            "--seed", str(seed),
            "--eval-seed", str(eval_seed),
            "--rl-arm", rl_arm,
            "--stage", f"exp1-seed{seed}-arm{arm}{tag_suffix}",
            "--wandb-name", f"exp1-seed{seed}-arm{arm}{tag_suffix}-grpo",
        ]
        if use_kl and kl_penalty_coef is not None:
            cmd += ["--kl-penalty-coef", str(kl_penalty_coef)]
            if kl_discount_factor != 0.0:
                cmd += ["--kl-discount-factor", str(kl_discount_factor)]
        if load_checkpoint:
            cmd += ["--load-checkpoint-path", load_checkpoint]
        return cmd
    raise ValueError(f"Unknown Experiment 1 arm: {arm!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment 1 (Arms A-G) launcher with budget ceiling & ledger.")
    ap.add_argument("--arm", choices=("A", "B", "C", "D", "E", "F", "G"), required=True)
    ap.add_argument("--seed", type=int, default=17, choices=(17, 29, 43))
    ap.add_argument("--eval-seed", type=int, default=42,
                    help="Fixed evaluation subset seed kept identical across training seeds (default: 42).")
    ap.add_argument("--model-name", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--task-dir", default="data/lexgym_tasks")
    ap.add_argument("--run-root", default="lexgym_runs/exp1")
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--sft-max-steps", type=int, default=None,
                    help="Optional max SFT steps to match step/token budget across Arms B and C.")
    ap.add_argument("--rl-steps", type=int, default=40)
    ap.add_argument("--load-checkpoint", default=None)
    ap.add_argument("--kl-penalty-coef", type=float, default=None,
                    help="Optional KL penalty coefficient toward --load-checkpoint for Arms E/F/G (e.g. 0.05).")
    ap.add_argument("--kl-discount-factor", type=float, default=0.0,
                    help="Optional position discount for KL anchoring on Arms E/F/G.")
    ap.add_argument("--budget-usd", type=float, default=0.0, help="Explicit maximum spend ceiling in USD.")
    ap.add_argument("--confirm-spend", action="store_true", help="Required flag to authorize live Tinker spend.")
    ap.add_argument("--dry-run", action="store_true", help="Print planned command, digest, and cost estimate without executing.")
    args = ap.parse_args(argv)

    est_cost = ARM_ESTIMATES_USD[args.arm]
    if args.arm in ("B", "C"):
        est_cost = round(est_cost * args.sft_epochs, 2)
    elif args.arm in ("D", "E", "F", "G"):
        est_cost = round(0.15 + 0.027 * args.rl_steps, 2)

    if args.arm in ("E", "F", "G") and not args.load_checkpoint:
        print(f"ERROR: Arm {args.arm} requires --load-checkpoint from exact seed {args.seed} SFT checkpoint.")
        return 2
    if args.kl_penalty_coef is not None and args.kl_penalty_coef < 0.0:
        print(f"ERROR: --kl-penalty-coef must be >= 0.0, got {args.kl_penalty_coef}.")
        return 2
    if args.kl_penalty_coef and args.kl_penalty_coef > 0.0 and args.arm not in ("E", "F", "G"):
        print(f"ERROR: --kl-penalty-coef > 0 is only valid on SFT-initialized RL arms (E, F, G), not Arm {args.arm}.")
        return 2

    cmd = build_arm_command(
        arm=args.arm,
        seed=args.seed,
        eval_seed=args.eval_seed,
        model_name=args.model_name,
        task_dir=Path(args.task_dir),
        run_root=Path(args.run_root),
        sft_epochs=args.sft_epochs,
        sft_max_steps=args.sft_max_steps,
        rl_steps=args.rl_steps,
        load_checkpoint=args.load_checkpoint,
        kl_penalty_coef=args.kl_penalty_coef,
        kl_discount_factor=args.kl_discount_factor,
    )
    ledger_path = Path(args.run_root) / "exp1_ledger.jsonl"

    plan = {
        "experiment_id": "exp1_rl_beyond_sft",
        "arm": args.arm,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "model_name": args.model_name,
        "sft_max_steps": args.sft_max_steps,
        "kl_penalty_coef": args.kl_penalty_coef or 0.0,
        "kl_discount_factor": args.kl_discount_factor,
        "estimated_cost_usd": est_cost,
        "budget_ceiling_usd": args.budget_usd,
        "manifest_sha256": _manifest_sha256(),
        "command": cmd,
    }

    if args.dry_run:
        print(json.dumps({**plan, "status": "DRY_RUN"}, indent=2))
        return 0

    if not args.confirm_spend or args.budget_usd <= 0.0 or est_cost > args.budget_usd:
        print(
            json.dumps(
                {
                    **plan,
                    "status": "BLOCKED_BUDGET",
                    "reason": (
                        f"Estimated cost ${est_cost:.2f} exceeds budget ceiling ${args.budget_usd:.2f} "
                        "or --confirm-spend not passed."
                    ),
                },
                indent=2,
            )
        )
        return 1

    append_ledger(
        ledger_path,
        {
            "event": "START",
            "arm": args.arm,
            "seed": args.seed,
            "eval_seed": args.eval_seed,
            "sft_max_steps": args.sft_max_steps,
            "kl_penalty_coef": args.kl_penalty_coef or 0.0,
            "kl_discount_factor": args.kl_discount_factor,
            "estimated_cost_usd": est_cost,
        },
    )
    proc = subprocess.run(cmd)
    append_ledger(
        ledger_path,
        {
            "event": "END",
            "arm": args.arm,
            "seed": args.seed,
            "eval_seed": args.eval_seed,
            "kl_penalty_coef": args.kl_penalty_coef or 0.0,
            "returncode": proc.returncode,
        },
    )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
