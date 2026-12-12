from pathlib import Path

import pytest

from lexgym.grammar import compile_bank, normalize, reward, rows, RULE_SHA, digest
from lexgym.p2 import BATCH, command


def test_grammar_constraints():
    task = {"answer": "a šni", "info": {"markers": ["šni"], "alternatives": ["b šni"]}}
    def score(text):
        return reward(task, text)[0]
    assert score("ANSWER: a šni") == 1
    assert score("ANSWER: b šni") == 0
    assert score("ANSWER: a") == 0
    assert score("ANSWER: a šni\nANSWER: b šni") == 0
    assert 0 < score("ANSWER: c šni") < 0.4


def test_require_training_state(tmp_path):
    with pytest.raises(ValueError):
        command(tmp_path, "rl", "tinker://x/sampler_weights/final")
    assert "--load-checkpoint-path" not in command(tmp_path, "sft")
    assert "tinker://x/weights/final" in command(tmp_path, "rl", "tinker://x/weights/final")


def test_real_pairing(tmp_path):
    data = Path("data")
    source = data / "rl_training_rules/all_rl_rules.json"
    if not (data / "inflection_v1").exists() or not source.exists() or source.stat().st_size < 200:
        pytest.skip("Requires restored graph, frozen exclusions and LFS rule file")
    assert digest(source) == RULE_SHA
    bank = tmp_path / "bank"
    meta = compile_bank(data, bank)
    train = list(rows(bank / "rl_train.jsonl"))
    dev = list(rows(bank / "dev.jsonl"))
    assert len(train) == 1313 and len(train) % BATCH == 0
    assert len(dev) == 112 and meta["rules"] == 462
    for field in ("rule_id", "rule_hash", "english"):
        assert {normalize(r["info"][field]) for r in train}.isdisjoint(
            normalize(r["info"][field]) for r in dev)
    assert {normalize(r["answer"]) for r in train}.isdisjoint(normalize(r["answer"]) for r in dev)
    for task, teacher in zip(train, rows(bank / "sft_train.jsonl"), strict=True):
        assert task["id"] == teacher["id"]
        assert task["info"]["rule_hash"] == teacher["rule_hash"]
        assert task["prompt"] == teacher["messages"][1]["content"]
        assert reward(task, teacher["messages"][2]["content"])[0] == 1
