"""Prepare anonymized development disagreements for a Dakota reader."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .freeze import write
from .paired import SEEDS, population, report
from .referee import judge


def make_packet(root, runs, dest):
    report(root, "dev", runs)  # Reject incomplete runs and mismatched populations first.
    tasks = population(root, "dev")
    rng = random.Random(1890)
    sample = []
    for seed in SEEDS:
        answers = {}
        for arm in "CE":
            run = json.loads((runs / f"{arm}-{seed}.json").read_text(encoding="utf-8"))
            answers[arm] = {r["id"]: r["text"] for r in run["predictions"]}
        buckets = defaultdict(list)
        for task in tasks:
            key = task["id"]
            pair = [(arm, answers[arm][key]) for arm in "CE"]
            flags = tuple(judge(task["accepted"], text).exact for _, text in pair)
            rng.shuffle(pair)
            buckets[flags].append((task, pair, seed, flags))
        for bucket in buckets.values():
            sample.extend(rng.sample(bucket, min(5, len(bucket))))
    rng.shuffle(sample)
    packet, key_rows = [], []
    for i, (task, pair, seed, flags) in enumerate(sample):
        info = task["info"]
        packet.append({"case": i, "scan": info["page"], "source_image": info["source_image"],
                       "prompt": task["prompt"], "left": pair[0][1], "right": pair[1][1],
                       "left_valid": None, "right_valid": None, "source_error": None, "notes": ""})
        key_rows.append({"case": i, "id": task["id"], "seed": seed, "left_arm": pair[0][0],
                         "right_arm": pair[1][0], "C_E_exact": flags, "accepted": task["accepted"]})
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "reader.jsonl", packet)
    write(dest / "private_key.jsonl", key_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/inflection_v1"))
    args = parser.parse_args()
    make_packet(args.root, args.runs, args.dest)
