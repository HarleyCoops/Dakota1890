"""Stage 2: RL on Tinker over the verifiable lexgym tasks.

    python -m lexgym.train_rl --model-name <tinker model> --load-checkpoint-path tinker://.../weights/final

Start from the SFT checkpoint. From a cold start the model cannot sample a
Dakota word it does not know, so lexical tasks give no gradient.

Reward arms (--rl-arm), each compared against the unchanged baseline loop on
the same base model, seed set, and evaluation sets:

- baseline: the composition the pilots and the 13 November smoke ran.
- a1: gated composition. `char_dice` leaves the en_to_dak reward (1.0 exact,
  0.7 n / ŋ, else 0) and stays in the ledger as a diagnostic. scoring.py
  selects it through task["arm"] = "gated"; SCORER_VERSIONS marks it in the
  traces.
- a2: a1 plus a scaled advantage. The group-centred advantages are divided by
  the group standard deviation with a floor of --sigma-min, replacing the
  cookbook's mean-centred compute_advantages. tinker-cookbook 0.6.1 calls it
  as a module global of tinker_cookbook.rl.train (prepare_minibatch), so the
  rebind below reaches the training loop.
- c1: a1 plus a KL penalty toward the supervised checkpoint, through the
  cookbook's kl_penalty_coef (default 0.05) and KLReferenceConfig.
- morph_verified: Experiment 1 Arm G morphology-licensed inflection verifier.
  KL anchoring (`--kl-penalty-coef > 0`) is orthogonal to `--rl-arm` and can be
  enabled on `morph_verified`, `a1`, `a2`, or `baseline` whenever
  `--load-checkpoint-path` is provided.

The measure for every arm is held-out exact match per task type and recall
exact match. The training reward is not a measure, because the arms alter it.
"""
from __future__ import annotations

import argparse
import asyncio
import random
from typing import Any

SCORING_ARM = {
    "baseline": "baseline",
    "a1": "gated",
    "a2": "gated",
    "c1": "gated",
    "morph_verified": "morph_verified",
}


def derive_sampler_checkpoint_path(checkpoint_path: str) -> str:
    """Convert a Tinker training state path (`.../weights/<name>`) to its paired
    sampler weights path (`.../sampler_weights/<name>`) required by
    `KLReferenceConfig` / `create_sampling_client`."""
    if "/sampler_weights/" in checkpoint_path:
        return checkpoint_path
    if "/weights/" in checkpoint_path:
        return checkpoint_path.replace("/weights/", "/sampler_weights/", 1)
    return checkpoint_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--load-checkpoint-path", default=None, help="SFT state path (tinker://.../weights/...).")
    ap.add_argument("--kl-reference-checkpoint-path", default=None,
                    help="Optional sampler weights path (tinker://.../sampler_weights/...) for the KL reference model. "
                         "Defaults to deriving /sampler_weights/ from --load-checkpoint-path.")
    ap.add_argument("--task-dir", default="data/lexgym_tasks")
    ap.add_argument("--log-path", default="lexgym_runs/rl")
    ap.add_argument("--train-tasks", nargs="*", default=None)
    ap.add_argument("--train-limit-per-task", type=int, default=-1)
    ap.add_argument("--eval-limit-per-task", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42, help="Training task shuffle and RNG seed (default: 42).")
    ap.add_argument("--eval-seed", type=int, default=42,
                    help="Fixed evaluation subset seed kept constant across training seeds (default: 42).")
    ap.add_argument("--trace-dir", default=None, help="Rollout traces (default: <log-path>/traces). Use 'off' to disable.")
    ap.add_argument("--stage", default="rl", help="Label stored in every trace row, for example rl-after-sft.")
    ap.add_argument("--wandb-project", default="riggs1890-lexgym")
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--rl-arm", choices=sorted(SCORING_ARM), default="baseline",
                    help="Which GRPO arm this run is (see the module docstring).")
    ap.add_argument("--sigma-min", type=float, default=0.25,
                    help="a2 only: floor on the group standard deviation when scaling advantages.")
    ap.add_argument("--kl-penalty-coef", type=float, default=None,
                    help="KL penalty coefficient toward --load-checkpoint-path (default: 0.05 for c1, 0.0 otherwise; "
                         "orthogonal to --rl-arm so e.g. --rl-arm morph_verified --kl-penalty-coef 0.05 is supported).")
    ap.add_argument("--kl-discount-factor", type=float, default=0.0,
                    help="Position discount for the KL penalty when KL anchoring is active.")
    return ap


def resolve_rl_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve effective scoring arm, seed settings, and orthogonal KL anchoring."""
    effective_kl_coef = (
        float(args.kl_penalty_coef)
        if args.kl_penalty_coef is not None
        else (0.05 if args.rl_arm == "c1" else 0.0)
    )
    if effective_kl_coef < 0.0:
        raise SystemExit("--kl-penalty-coef must be >= 0.0")
    if args.rl_arm == "c1" and effective_kl_coef <= 0.0:
        raise SystemExit("--rl-arm c1 requires a positive --kl-penalty-coef")
    if effective_kl_coef > 0.0 and not args.load_checkpoint_path:
        raise SystemExit(
            "KL anchoring (--kl-penalty-coef > 0 or --rl-arm c1) penalises KL against the "
            "supervised checkpoint, so it needs --load-checkpoint-path"
        )
    raw_kl_ref = getattr(args, "kl_reference_checkpoint_path", None) or args.load_checkpoint_path
    kl_ref_path = derive_sampler_checkpoint_path(raw_kl_ref) if (effective_kl_coef > 0.0 and raw_kl_ref) else None
    return {
        "rl_arm": args.rl_arm,
        "scoring_arm": SCORING_ARM[args.rl_arm],
        "kl_penalty_coef": effective_kl_coef,
        "kl_discount_factor": float(args.kl_discount_factor),
        "kl_reference_checkpoint_path": kl_ref_path,
        "use_kl": effective_kl_coef > 0.0,
        "use_scaled_advantage": args.rl_arm == "a2",
        "seed": int(args.seed),
        "eval_seed": int(args.eval_seed),
    }


def main() -> None:
    a = build_arg_parser().parse_args()
    settings = resolve_rl_settings(a)

    import torch
    from dotenv import load_dotenv
    from tinker_cookbook.rl import train
    from tinker_cookbook.rl.train import KLReferenceConfig

    from .advantages import group_advantages
    from .tinker_env import LexgymDatasetBuilder, pick_renderer_name

    load_dotenv()
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])

    if settings["use_scaled_advantage"]:
        def compute_advantages_scaled(trajectory_groups):
            return [
                torch.tensor(group_advantages(list(group.get_total_rewards()), a.sigma_min))
                for group in trajectory_groups
            ]
        # prepare_minibatch looks this up as a module global, so the rebind reaches it.
        train.compute_advantages = compute_advantages_scaled

    renderer_name = pick_renderer_name(a.model_name)
    builder = LexgymDatasetBuilder(
        model_name=a.model_name, task_dir=a.task_dir, batch_size=a.batch_size, group_size=a.group_size,
        train_tasks=a.train_tasks, train_limit_per_task=a.train_limit_per_task,
        eval_limit_per_task=a.eval_limit_per_task, renderer_name=renderer_name,
        seed=settings["seed"], eval_seed=settings["eval_seed"],
        trace_dir=None if a.trace_dir == "off" else (a.trace_dir or f"{a.log_path}/traces"),
        run_id=a.wandb_name or a.log_path.rstrip("/").split("/")[-1], stage=a.stage,
        load_checkpoint_path=a.load_checkpoint_path, temperature=a.temperature, max_tokens=a.max_tokens,
        arm=settings["scoring_arm"], rl_arm=settings["rl_arm"],
        kl_penalty_coef=settings["kl_penalty_coef"], kl_discount_factor=settings["kl_discount_factor"],
        kl_reference_checkpoint_path=settings["kl_reference_checkpoint_path"],
    )
    cfg_kwargs: dict = dict(
        learning_rate=a.learning_rate, dataset_builder=builder, model_name=a.model_name,
        recipe_name="lexgym_riggs1890_rl", max_tokens=a.max_tokens, temperature=a.temperature,
        lora_rank=a.lora_rank, log_path=a.log_path, load_checkpoint_path=a.load_checkpoint_path,
        renderer_name=renderer_name, eval_every=a.eval_every, save_every=a.save_every,
        wandb_project=a.wandb_project or None, wandb_name=a.wandb_name, max_steps=a.max_steps,
        # False: with True the cookbook drops groups before tagging, and the
        # per-task train metrics are then attributed to the wrong task.
        remove_constant_reward_groups=False,
    )
    if settings["use_kl"]:
        cfg_kwargs.update(
            kl_penalty_coef=settings["kl_penalty_coef"],
            kl_discount_factor=settings["kl_discount_factor"],
            kl_reference_config=KLReferenceConfig(
                base_model=a.model_name,
                load_checkpoint_path=settings["kl_reference_checkpoint_path"],
            ),
        )
    cfg = train.Config(**cfg_kwargs)
    asyncio.run(train.main(cfg))


if __name__ == "__main__":
    main()
