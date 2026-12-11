import asyncio

import pytest

from lexgym.eval_metrics import collect


def task(i):
    return {"id": str(i), "task": "gloss", "split": "recall" if i % 2 else "heldout_rule"}


def test_bounded_workers_and_split_metrics():
    workers = set()
    seen = []

    async def rollout(i, row):
        workers.add(asyncio.current_task())
        await asyncio.sleep(0)
        seen.append(row["id"])
        ledger = {"exact": i % 2, "reward": i % 2, "parse_ok": i % 2}
        if i % 2:
            ledger["token_f1"] = 1
        return ledger

    results = asyncio.run(collect(list(map(task, range(20))), rollout, 3))
    assert len(workers) == 3
    assert sorted(map(int, seen)) == list(range(20))
    assert results["task/gloss"] == results["all"]
    assert results["all"]["exact"] == 0.5
    assert results["all"]["token_f1_n"] == 10
    assert results["all"]["token_f1"] == 1
    assert results["split/heldout_rule/task/gloss"]["exact"] == 0
    assert results["split/recall/task/gloss"]["exact"] == 1


@pytest.mark.parametrize("bad", [{}, {"reward": float("nan"), "exact": 1}])
def test_invalid_scores_cancel_pending_work(bad):
    cancelled = []

    async def rollout(i, row):
        if i:
            await asyncio.sleep(0)
            return bad
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(i)

    async def check():
        with pytest.raises(ValueError, match="for 1"):
            await collect([task(0), task(1)], rollout, 2)
        assert cancelled == [0]

    asyncio.run(check())


@pytest.mark.parametrize("rows,limit", [([], 1), ([task(0)], 0)])
def test_invalid_run(rows, limit):
    with pytest.raises(ValueError):
        asyncio.run(collect(rows, None, limit))


def test_coverage_requires_two_witness_recall():
    from lexgym.eval_metrics import EXPECTED_TASKS, missing_tasks

    rows = [{"split": split, "task": kind}
            for split, kinds in EXPECTED_TASKS.items() for kind in kinds]
    assert missing_tasks(rows) == []
    assert missing_tasks([r for r in rows if r["task"] != "en_to_dak"]) == ["recall/en_to_dak"]
