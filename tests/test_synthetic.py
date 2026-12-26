"""Small contract tests for the Stoney-style expansion and the Prime boundary."""

from collections import Counter

import pytest

from lexgym.synthetic.build import insertion, rules, transcript
from lexgym.synthetic.proposals import classify, read_replies
from lexgym.synthetic.teacher import family_split


def test_definition_cannot_shed_arguments():
    args = ("page_095_entry_011", "abaka", "to cut or split the feather from a quill")
    valid = 'What is the Dakota word for "the act of cutting or splitting a feather from a quill"?'
    assert classify(*args, valid) == ("en_to_dak", "llm_reworded")
    assert classify(*args, valid.replace(" from a quill", "")) is None
    assert (
        classify(
            *args,
            'What is the Dakota word for "to separate or divide something into smaller parts"?',
        )
        is None
    )
    assert classify(*args, "What does 'abaka' mean in English?") == ("gloss", "llm_direct")
    assert classify("another", *args[1:], valid) is None


def test_holdout_reply_cannot_enter_training(tmp_path):
    reply = tmp_path / "reply.jsonl"
    reply.write_text('{"id":"gloss:test","raw":"anything"}\n')
    groups = {"test": {"lookup_gloss": {"split": "heldout_rule"}}}
    counts = Counter()
    assert not read_replies([reply], groups, family_split, counts)
    assert counts["teacher_excluded_split"] == 1


def test_no_foreign_anchor(tmp_path):
    reply = tmp_path / "reply.jsonl"
    reply.write_text('{"id":"gloss:test","word":"aamna","gloss":"wrong","raw":"anything"}\n')
    groups = {
        "test": {"lookup_gloss": {"info": {"target_plain": "aamna"}, "answer": "to smell mouldy"}}
    }
    with pytest.raises(ValueError, match="disagrees"):
        read_replies([reply], groups, lambda r: "train", Counter())


def test_insertion_requires_unique_witness():
    forms = ["aćowapa", "aćoyapa"]
    assert insertion("aćopa", forms, "wa") == "aćowapa"
    assert insertion("aćopa", forms, "ya") == "aćoyapa"
    assert insertion("aćopa", forms, "ni") is None
    assert insertion("aćopa", forms + ["waaćopa"], "wa") is None


def test_reject_different_rules(tmp_path):
    rulefile = tmp_path / "rules.json"
    rulefile.write_text('{"rules":[]}')
    with pytest.raises(ValueError, match="versioned"):
        rules(rulefile, tmp_path)


def test_answer_formats():
    row = {"prompt": "question", "answer": "to smell mouldy", "info": {"path": []}}
    assert transcript(row, {})[-1]["content"] == row["answer"]
    row["info"]["path"] = ["aamna"]
    messages = transcript(row, {"aamna": ["aamna, to smell mouldy"]})
    assert [m["content"] for m in messages[-3:]] == [
        "LOOKUP: aamna",
        "ENTRY: aamna, to smell mouldy",
        "ANSWER: to smell mouldy",
    ]


def test_prime_tool_gate():
    pytest.importorskip("riggs1890_lexgym")
    from lexgym.synthetic.gym import tool_reward

    info = {"path": ["child", "parent"], "task_type": "lookup_root_gloss", "accepted": ["meaning"]}
    result = [{"role": "assistant", "content": "ANSWER: meaning"}]
    for path in ([], ["parent"], ["parent", "child"], ["child", "child", "parent"]):
        assert tool_reward(result, "meaning", info, {"read_path": path}) == 0
    assert tool_reward(result, "meaning", info, {"read_path": info["path"]}) == 1


def test_reversible_wording_keeps_every_argument():
    args = ("id", "word", "to fold up the arms")
    assert classify(*args, 'What is the Dakota term for the action of "folding up the arms"?') == (
        "en_to_dak",
        "llm_reworded",
    )
    assert classify(*args, 'What is the Dakota term for the action of "folding the arms"?') is None
