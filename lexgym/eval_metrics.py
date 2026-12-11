"""Offline evaluation machinery. No Tinker client or model required."""
from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence

OPTIONAL = ("token_f1", "lookups_used", "target_entry_seen", "parse_ok")


EXPECTED_TASKS = {
    "recall": {"gloss", "en_to_dak"},
    "heldout_rule": {"syllabify", "pos", "inflect", "root", "lookup_gloss", "lookup_root_gloss"},
}


def missing_tasks(tasks: Sequence[dict]) -> list[str]:
    observed = {(row["split"], row["task"]) for row in tasks}
    return sorted(f"{split}/{kind}" for split, kinds in EXPECTED_TASKS.items()
                  for kind in kinds if (split, kind) not in observed)


class Metrics:
    def __init__(self):
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, values: dict) -> None:
        for key, value in values.items():
            self.sums[key] += value
            self.counts[key] += 1

    def summary(self) -> dict:
        means = {k: self.sums[k] / n for k, n in self.counts.items()}
        coverage = {f"{k}_n": n for k, n in self.counts.items() if k in OPTIONAL}
        return {"n": self.counts["exact"], **means, **coverage}


async def collect(tasks: Sequence[dict], rollout: Callable[[int, dict], Awaitable[dict]],
                  concurrency: int) -> dict:
    """Bound live rollouts and keep only sufficient statistics per reporting group."""
    if concurrency < 1 or not tasks:
        raise ValueError("Evaluation requires positive concurrency and at least one task")

    pending = enumerate(tasks)
    groups = defaultdict(Metrics)

    async def worker():
        # Iteration and aggregation have no await points on the shared event loop.
        for i, task in pending:
            ledger = await rollout(i, task)
            if not {"exact", "reward"} <= ledger.keys():
                raise ValueError(f"Missing terminal score for {task['id']}")
            values = {k: ledger[k] for k in ("exact", "reward", *OPTIONAL) if k in ledger}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f"Non-finite score for {task['id']}")
            kind, split = task["task"], task["split"]
            # Preserve historical aggregates for recall_curve and existing dashboards.
            for key in ("all", f"task/{kind}", f"split/{split}", f"split/{split}/task/{kind}"):
                groups[key].add(values)

    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(tasks)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for worker_task in workers:
            worker_task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return {key: group.summary() for key, group in sorted(groups.items())}
