"""Prepare matched training inputs offline. Execution requires --execute."""
import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

from .freeze import LOCK, rows, write
from .paired import SEEDS
from .restore import digest, verify

MODEL = "Qwen/Qwen3.5-4B"
BATCH = 32
STEPS = 128


def prepare(bank, dest, seed):
    manifest = json.loads(LOCK.read_text())
    for name, sha in manifest["sha256"].items():
        if name.startswith("development/"):
            verify(bank / Path(name).name, sha)

    def inflections(name):
        return {r["id"]: r for r in rows(bank / name) if r["task"] == "inflect"}

    rl = inflections("rl_train.jsonl")
    sft = inflections("sft_train.jsonl")
    ids = random.Random(seed).sample(sorted(rl.keys() & sft.keys()), STEPS * BATCH)
    for key in ids:
        _, prompt, answer = sft[key]["messages"]
        if prompt["content"] != rl[key]["prompt"] or answer["content"] != "ANSWER: " + rl[key]["answer"]:
            raise ValueError(f"Mismatched training pair {key}")
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "rl_train.jsonl", (rl[i] for i in ids))
    write(dest / "sft_train.jsonl", (sft[i] for i in ids))
    for name in ("eval_heldout_rule.jsonl", "eval_recall.jsonl", "lookup_index.json"):
        shutil.copyfile(bank / name, dest / name)
    return {p.name: digest(p) for p in sorted(dest.iterdir())}


def commands(bank, work, seed, state):
    paired = work / "inputs"
    common = ["--model-name", MODEL, "--seed", str(seed), "--wandb-project", ""]
    def train(arm, module, *args):
        return [sys.executable, "-m", "lexgym.train_" + module, *common,
                "--log-path", str(work / arm), *args]

    continuation = ["--load-checkpoint-path", state, "--batch-size", str(BATCH),
                    "--max-steps", str(STEPS), "--learning-rate", "2e-5"]
    return {
        "B": train("B", "sft", "--sft-file", str(bank / "sft_train.jsonl"), "--use-all-rows"),
        "C": train("C", "sft", *continuation, "--sft-file", str(paired / "sft_train.jsonl"),
                   "--use-all-rows"),
        **{arm: train(arm, "rl", *continuation, "--task-dir", str(paired),
                      "--rl-arm", reward, "--group-size", "8", "--max-tokens", "96")
           for arm, reward in (("D", "exact"), ("E", "partial"))},
    }


def checkpoint(folder, key):
    finals = [r for r in rows(folder / "checkpoints.jsonl") if r.get("name") == "final"]
    if len(finals) != 1 or not (finals[0].get(key) or "").startswith("tinker://"):
        raise ValueError(f"Expected one final {key} in {folder}")
    return finals[0][key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("data/inflection_v1/development"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--execute", choices=["B", "continuations"])
    args = parser.parse_args()
    work = args.work / str(args.seed)
    phase = args.execute or "plan"
    state = "B_STATE"
    if phase == "continuations":
        state = checkpoint(work / "B", "state_path")
        prior = json.loads((work / "B.json").read_text())
        hashes = prior["inputs"]
        for name, sha in hashes.items():
            verify(work / "inputs" / name, sha)
    else:
        if not args.execute:
            work = work / "preview"
        hashes = prepare(args.bank, work / "inputs", args.seed)
    plan = commands(args.bank, work, args.seed, state)
    record = {"seed": args.seed, "inputs": hashes, "commands": plan}
    print(json.dumps(record, indent=2))
    with (work / (phase + ".json")).open("x") as out:
        json.dump(record, out, indent=2)
    if args.execute:
        for arm in ("B" if phase == "B" else "CDE"):
            if (work / arm).exists():
                raise FileExistsError(work / arm)
            subprocess.run(plan[arm], check=True)


if __name__ == "__main__":
    main()
