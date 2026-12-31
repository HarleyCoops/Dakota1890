"""Orchestrator for the two-stage Dakota 1890 full-pipeline run on Prime Intellect Hosted Training.

Supports:
  - `--validate-only`: Remote cluster config validation (`prime --plain train validate`) for both Stage 1 SFT and Stage 2 GRPO RL.
  - `--stage sft`:     Submit Stage 1 SFT (`8x H100_80GB`) and record run metadata.
  - `--stage rl`:      Submit Stage 2 GRPO RL (`16x H100_80GB`) initialized from `--init-from <sft_run_id> --init-step <step>`.
  - `--stage all`:     Submit Stage 1 SFT, poll until `COMPLETED` with a `READY` checkpoint, then dispatch Stage 2 GRPO RL.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SFT_CONFIG = HERE / "configs" / "stage1_qwen36_35b_sft_h100.toml"
RL_CONFIG = HERE / "configs" / "stage2_qwen36_35b_rl_h100.toml"
STATE_FILE = HERE / "pipeline_run_state.json"


def load_dotenv_keys(env_path: Path) -> dict[str, str]:
    """Read `.env` without printing any secret values."""
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            loaded[k] = v
    return loaded


def run_prime(args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cmd = ["prime", "--plain", *args]
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)


def validate_configs(gpu_type: str = "H100_80GB") -> None:
    for label, cfg in (("Stage 1 SFT", SFT_CONFIG), ("Stage 2 GRPO RL", RL_CONFIG)):
        res = run_prime(["train", "validate", str(cfg), "--gpu-type", gpu_type, "--on-demand"])
        if res.returncode != 0:
            raise RuntimeError(f"{label} validation failed:\n{res.stdout}\n{res.stderr}")
        print(f"[OK] {label} validated cleanly on {gpu_type}:\n{res.stdout.strip()}")


def launch_sft(volume: str = "dakota-full-pipeline", gpu_type: str = "H100_80GB") -> dict:
    secrets = load_dotenv_keys(REPO_ROOT / ".env")
    forward_env = {k: secrets[k] for k in ("HF_TOKEN", "WANDB_API_KEY") if k in secrets}
    env_flags: list[str] = []
    for key in ("HF_TOKEN", "WANDB_API_KEY"):
        if key in forward_env or key in os.environ:
            env_flags.extend(["-e", key])
    res = run_prime(
        [
            "train",
            str(SFT_CONFIG),
            "--gpu-type",
            gpu_type,
            "--volume",
            volume,
            "--on-demand",
            *env_flags,
            "--yes",
            "-o",
            "json",
        ],
        extra_env=forward_env,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to submit Stage 1 SFT:\n{res.stdout}\n{res.stderr}")
    payload = json.loads(res.stdout)
    run_info = payload.get("run", payload)
    state = load_state()
    state["stage1_sft"] = run_info
    save_state(state)
    return run_info


def launch_rl(
    init_from: str,
    init_step: int,
    volume: str | None = None,
    gpu_type: str = "H100_80GB",
) -> dict:
    secrets = load_dotenv_keys(REPO_ROOT / ".env")
    forward_env = {k: secrets[k] for k in ("HF_TOKEN", "WANDB_API_KEY") if k in secrets}
    env_flags: list[str] = []
    for key in ("HF_TOKEN", "WANDB_API_KEY"):
        if key in forward_env or key in os.environ:
            env_flags.extend(["-e", key])
    vol_flags = ["--volume", volume] if volume else []
    res = run_prime(
        [
            "train",
            str(RL_CONFIG),
            "--gpu-type",
            gpu_type,
            *vol_flags,
            "--on-demand",
            "--init-from",
            init_from,
            "--init-step",
            str(init_step),
            *env_flags,
            "--yes",
            "-o",
            "json",
        ],
        extra_env=forward_env,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to submit Stage 2 GRPO RL:\n{res.stdout}\n{res.stderr}")
    payload = json.loads(res.stdout)
    run_info = payload.get("run", payload)
    state = load_state()
    state["stage2_rl"] = run_info
    save_state(state)
    return run_info


def get_run_status(run_id: str) -> dict:
    res = run_prime(["train", "get", run_id, "-o", "json"])
    if res.returncode != 0:
        raise RuntimeError(f"Failed to query run {run_id}:\n{res.stdout}\n{res.stderr}")
    payload = json.loads(res.stdout)
    return payload.get("run", payload)


def get_ready_checkpoint_step(run_id: str) -> int | None:
    res = run_prime(["train", "checkpoints", run_id, "-o", "json"])
    if res.returncode != 0:
        return None
    payload = json.loads(res.stdout)
    ckpts = payload.get("checkpoints") or (payload if isinstance(payload, list) else [])
    ready_steps = [int(c["step"]) for c in ckpts if str(c.get("status", "")).upper() == "READY"]
    return max(ready_steps) if ready_steps else None


def load_state() -> dict:
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--stage", choices=("sft", "rl", "all"), default="all")
    ap.add_argument("--gpu-type", default="H100_80GB")
    ap.add_argument("--volume", default="dakota-full-pipeline")
    ap.add_argument("--rl-volume", default=None, help="Optional volume for Stage 2 RL (not required)")
    ap.add_argument("--init-from", help="Stage 1 SFT run ID (required when --stage rl)")
    ap.add_argument("--init-step", type=int, default=120, help="Stage 1 checkpoint step for --stage rl")
    ap.add_argument("--poll-seconds", type=int, default=60)
    args = ap.parse_args()

    if args.validate_only:
        validate_configs(args.gpu_type)
        return

    if not args.skip_validate:
        validate_configs(args.gpu_type)

    if args.stage == "sft":
        info = launch_sft(volume=args.volume, gpu_type=args.gpu_type)
        print(json.dumps(info, indent=2))
        return

    if args.stage == "rl":
        if not args.init_from:
            sys.exit("--init-from <sft_run_id> is required for --stage rl")
        info = launch_rl(
            init_from=args.init_from,
            init_step=args.init_step,
            volume=args.rl_volume,
            gpu_type=args.gpu_type,
        )
        print(json.dumps(info, indent=2))
        return

    # --stage all
    sft_info = launch_sft(volume=args.volume, gpu_type=args.gpu_type)
    sft_id = sft_info.get("runId") or sft_info["id"]
    print(f"Submitted Stage 1 SFT run: {sft_id}")
    while True:
        status_obj = get_run_status(sft_id)
        st = str(status_obj.get("status", "")).upper()
        print(f"[Stage 1 SFT {sft_id}] status={st}")
        if st == "COMPLETED":
            break
        if st in ("FAILED", "STOPPED", "CANCELLED", "ERROR"):
            raise RuntimeError(f"Stage 1 SFT terminated with status={st}: {json.dumps(status_obj)}")
        time.sleep(args.poll_seconds)

    step = get_ready_checkpoint_step(sft_id) or args.init_step
    rl_info = launch_rl(
        init_from=sft_id,
        init_step=step,
        volume=args.rl_volume,
        gpu_type=args.gpu_type,
    )
    print(json.dumps({"stage1_sft": sft_info, "stage2_rl": rl_info}, indent=2))


if __name__ == "__main__":
    main()
