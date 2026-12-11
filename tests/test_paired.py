import json
from pathlib import Path

import pytest

from lexgym.experiment import checkpoint, commands, prepare
from lexgym.freeze import rows
from lexgym.paired import ARMS, SEEDS, compare, population, report, FILES
from lexgym.referee import grade, judge
from lexgym.restore import digest
from lexgym.review import make_packet
from lexgym.scoring import score

ROOT = Path("data/inflection_v1")
bank_required = pytest.mark.skipif(not ROOT.exists(), reason="requires restored development data")


@pytest.mark.parametrize("text,reason", [
    (None, "missing"), ("a,b", "format"), ("ANSWER: b, a", "exact"),
    ("<think>ANSWER: c</think>ANSWER: a and b", "exact"),
    ("ANSWER: a\nANSWER: a,b", "format"), ("ANSWER: a,b,c", "extra"),
    ("ANSWER: a", "omitted"), ("ANSWER: a,c", "substitution"),
    ("<think>ANSWER: a,b", "format"), ("ANSWER: a,,b", "format"),
])
def test_referee(text, reason):
    assert judge(["a", "b"], text).reason == reason


def test_training_partial_credit_is_not_a_pass():
    task = {"task": "inflect", "accepted": ["a", "b"], "answer": "a,b"}
    assert score(dict(task, arm="partial"), "ANSWER: a")[0] == pytest.approx(2/3)
    assert score(dict(task, arm="exact"), "ANSWER: a")[0] == 0
    assert not judge(task["accepted"], "ANSWER: a").exact
    with pytest.raises(ValueError):
        grade([{"id": "a"}], {})


def test_family_weighting_and_paired_interval():
    tasks = [{"id": i, "info": {"family": i // 3}} for i in range(4)]
    scores = {(arm, seed): [int(arm in "DE")] * 3 + [0] for arm in ARMS for seed in SEEDS}
    result = compare(tasks, scores, 500)
    assert result["accuracy"]["E"] == 0.5
    assert result["contrasts"]["ED"]["ci95"] == [0, 0]
    assert result["contrasts"]["EC"]["ci95"] == [0, 1]
    assert result == compare(tasks, scores, 500)


def test_same_state_for_all_continuations(tmp_path):
    path = tmp_path / "checkpoints.jsonl"
    path.write_text('{"name":"001","state_path":"tinker://earlier"}\n')
    with pytest.raises(ValueError):
        checkpoint(tmp_path, "state_path")
    path.write_text('{"name":"final","state_path":"tinker://B"}\n')
    plan = commands(tmp_path, tmp_path, 17, checkpoint(tmp_path, "state_path"))
    assert "--load-checkpoint-path" not in plan["B"]
    for arm in "CDE":
        command = plan[arm]
        assert command[command.index("--load-checkpoint-path")+1] == "tinker://B"
        assert command[command.index("--max-steps")+1] == "128"


@bank_required
def test_training_pairs(tmp_path):
    prepare(ROOT / "development", tmp_path / "pairs", 17)
    rl, sft = [list(rows(tmp_path / "pairs" / name)) for name in ("rl_train.jsonl", "sft_train.jsonl")]
    assert len(rl) == len(sft) == 4096
    assert [r["id"] for r in rl] == [r["id"] for r in sft]
    assert not list((tmp_path / "pairs").glob("test*"))


@bank_required
def test_synthetic_development_run(tmp_path):
    tasks = population(ROOT, "dev")
    for arm in ARMS:
        for seed in SEEDS:
            name = "A" if arm == "A" else f"{arm}-{seed}"
            record = {"name": name, "sampler": None if arm == "A" else name,
                      "population": digest(ROOT / FILES["dev"]), "settings": {"model": "synthetic"},
                      "predictions": [{"id": r["id"], "text": "ANSWER: "+r["answer"] if arm == "E"
                                       else None} for r in reversed(tasks)]}
            (tmp_path / (name + ".json")).write_text(json.dumps(record))
    result = report(ROOT, "dev", tmp_path)
    assert result["questions"] == 482 and result["families"] == 382
    assert result["contrasts"]["EC"]["ci95"] == [1, 1]
    assert result["diagnostics"]["E-73"] == {"exact": 482}
    make_packet(ROOT, tmp_path, tmp_path / "review")
    packet = list(rows(tmp_path / "review/reader.jsonl"))
    assert len(packet) == 15
    assert all({"accepted", "seed", "left_arm", "C_E_exact"}.isdisjoint(r) for r in packet)
    record["predictions"].append(record["predictions"][0])
    (tmp_path / "E-73.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Duplicate"):
        report(ROOT, "dev", tmp_path)
