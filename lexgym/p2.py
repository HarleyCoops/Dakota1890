"""Run one full pass of synthetic SFT followed by one full grammar GRPO pass."""
import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from .experiment import MODEL, checkpoint
from .grammar import compile_bank, rows, verify

BATCH = 13
GROUP = 8
SEED = 42


def command(work, stage, state=None):
    common = [sys.executable, "-m", "lexgym.train_" + stage, "--model-name", MODEL,
              "--seed", str(SEED), "--batch-size", str(BATCH), "--log-path", str(work / stage),
              "--save-every", "25", "--wandb-project", ""]
    if stage == "sft":
        return common + ["--sft-file", str(work / "bank/sft_train.jsonl"), "--use-all-rows"]
    if stage != "rl" or not state or "/weights/" not in state:
        raise ValueError("GRPO requires a completed SFT training state")
    return common + ["--task-dir", str(work / "bank"), "--load-checkpoint-path", state,
                     "--stage", "grammar-after-sft", "--group-size", str(GROUP),
                     "--rl-arm", "grammar", "--max-tokens", "96", "--eval-every", "25"]


async def preflight(bank):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
    from .train_sft import LexgymSFTBuilder
    from .tinker_env import LexgymDatasetBuilder, pick_renderer_name

    renderer = pick_renderer_name(MODEL)
    config = ChatDatasetBuilderCommonConfig(model_name_for_tokenizer=MODEL, renderer_name=renderer,
                                             max_length=1024, batch_size=BATCH,
                                             train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
    sft, _ = LexgymSFTBuilder(common_config=config, file_path=str(bank / "sft_train.jsonl"),
                              test_size=0, seed=SEED)()
    count = sum(len(sft.get_batch(i)) for i in range(len(sft)))
    train, dev = await LexgymDatasetBuilder(model_name=MODEL, task_dir=str(bank), batch_size=BATCH,
                                            seed=SEED, group_size=GROUP, arm="grammar")()
    teachers = {r["id"]: r for r in rows(bank / "sft_train.jsonl")}
    if count != len(teachers) or set(teachers) != {r["id"] for r in train.tasks}:
        raise ValueError("SFT and GRPO coverage differs")
    for dataset in (train, dev):
        for i in range(len(dataset)):
            for group in dataset.get_batch(i):
                task = group.task
                env = (await group.make_envs())[0]
                await env.initial_observation()
                answer = "ANSWER: " + task["answer"]
                if dataset is train:
                    expected = env.messages + [{"role": "assistant", "content": answer}]
                    if teachers[task["id"]]["messages"] != expected:
                        raise ValueError(f"Teacher mismatch {task['id']}")
                action = env.renderer.tokenizer.encode(answer, add_special_tokens=False)
                if len(action) >= 96 or (await env.step(action)).reward != 1:
                    raise ValueError(f"Unreachable reference {task['id']}")
    return {"sft_steps": len(sft), "grpo_steps": len(train), "train_rollouts": count * GROUP,
            "renderer": renderer, "development": len(dev.tasks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    bank = work / "bank"
    manifest = compile_bank(args.data, bank)
    manifest.update(asyncio.run(preflight(bank)))
    manifest.update(model=MODEL, seed=SEED, batch=BATCH, group=GROUP)
    print(json.dumps(manifest, indent=2), flush=True)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if not args.execute:
        return
    from dotenv import load_dotenv
    load_dotenv()
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("Set TINKER_API_KEY in the launch environment")
    state = None
    for stage in ("sft", "rl"):
        for name, sha in manifest["files"].items():
            verify(bank / name, sha)
        if (work / stage).exists():
            raise FileExistsError(work / stage)
        argv = command(work, stage, state)
        (work / f"{stage}.json").write_text(json.dumps(argv))
        subprocess.run(argv, check=True)
        state = checkpoint(work / stage, "state_path")
        print(stage, "complete", state, flush=True)


if __name__ == "__main__":
    main()
