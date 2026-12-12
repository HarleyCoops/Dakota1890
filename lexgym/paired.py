"""Paired inflection evaluation across a fixed set of training seeds."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .freeze import LOCK, rows
from .referee import grade
from .restore import digest, verify

SEEDS = (17, 42, 73)
ARMS = ("A", "B", "C", "D", "E")
CONTRASTS = ("EC", "ED", "DC", "CB", "BA")
FILES = {"dev": "development/eval_heldout_rule.jsonl", "final": "test_inflection_v1.jsonl"}


def population(root, split):
    name = FILES[split]
    path = root / name
    verify(path, json.loads(LOCK.read_text())["sha256"][name])
    return [t for t in rows(path) if t["task"] == "inflect"]


def compare(tasks, scores, draws=10000):
    """Reuse each family draw across arms and all seeds, preserving pairing."""
    families = defaultdict(list)
    for task in tasks:
        families[task["info"]["family"]].append(task["id"])
    groups = [families[k] for k in sorted(families)]
    vectors = {}
    for arm in ARMS:
        vectors[arm] = []
        for seed in SEEDS:
            values = scores[arm, seed]
            vectors[arm].append([fmean(values[i] for i in group) for group in groups])
    means = {arm: list(map(fmean, zip(*matrix))) for arm, matrix in vectors.items()}
    deltas = {a+b: [x-y for x, y in zip(means[a], means[b])] for a, b in CONTRASTS}
    rng = random.Random(1890)
    samples = defaultdict(list)
    for _ in range(draws):
        indices = rng.choices(range(len(groups)), k=len(groups))
        for name, delta in deltas.items():
            samples[name].append(fmean(delta[i] for i in indices))
    contrasts = {}
    for a, b in CONTRASTS:
        ordered = sorted(samples[a+b])
        contrasts[a+b] = {
            "delta": fmean(deltas[a+b]),
            "ci95": [ordered[int(q * (draws - 1))] for q in (0.025, 0.975)],
            "by_seed": {seed: fmean(x)-fmean(y) for seed, x, y in zip(SEEDS, vectors[a], vectors[b])},
        }
    return {"questions": len(tasks), "families": len(groups), "primary": "EC",
            "accuracy": {a: fmean(v) for a, v in means.items()}, "contrasts": contrasts,
            "bootstrap": {"draws": draws, "seed": 1890, "unit": "family"}}


def report(root, split, runs):
    tasks = population(root, split)
    scores, diagnostics, hashes = {}, {}, {}
    shared = None
    checkpoints = set()
    for seed in SEEDS:
        for arm in ARMS:
            name = "A" if arm == "A" else f"{arm}-{seed}"
            path = runs / (name + ".json")
            run = json.loads(path.read_text(encoding="utf-8"))
            if run["name"] != name or run["population"] != digest(root / FILES[split]):
                raise ValueError(f"Wrong run or population for {name}")
            if shared is None:
                shared = run["settings"]
            if shared != run["settings"]:
                raise ValueError("Inconsistent model or decoding settings")
            if arm != "A":
                if not run["sampler"] or run["sampler"] in checkpoints:
                    raise ValueError("Missing or reused sampler")
                checkpoints.add(run["sampler"])
            elif run["sampler"] is not None:
                raise ValueError("A must use the base model")
            predictions = {r["id"]: r["text"] for r in run["predictions"]}
            if len(predictions) != len(run["predictions"]):
                raise ValueError(f"Duplicate prediction in {name}")
            scores[arm, seed], diagnostics[name] = grade(tasks, predictions)
            hashes[name] = digest(path)
    return {"split": split, "settings": shared, "diagnostics": diagnostics, "inputs": hashes,
            **compare(tasks, scores)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/inflection_v1"))
    parser.add_argument("--split", choices=FILES, default="dev")
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.split, args.runs), indent=2))
