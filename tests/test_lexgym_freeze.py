"""Run after python -m lexgym.restore and python -m lexgym.freeze."""
import json
from pathlib import Path

import pytest

from lexgym.freeze import LOCK, loose, rows, tokens, visible
from lexgym.restore import verify

ROOT = Path("data/inflection_v1")


def test_corrupt_source_rejected(tmp_path):
    sample = tmp_path / "sample"
    sample.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(sample, "0" * 64)


@pytest.mark.skipif(not ROOT.exists(), reason="requires frozen bank")
def test_frozen_population():
    manifest = json.loads(LOCK.read_text())
    for name, sha in manifest["sha256"].items():
        verify(ROOT / name, sha)
    test = list(rows(ROOT / "test_inflection_v1.jsonl"))
    families = {r["info"]["family"] for r in test}
    assert len(families) == len(test) == len({loose(r["prompt"]) for r in test}) == 400
    assert all(r["task"] == "inflect" and r["accepted"] for r in test)
    graph = Path("data/lexicon_graph/dakota_entries.jsonl")
    verify(graph, manifest["graph_sha256"])
    excluded = [r for r in rows(graph) if r["family"] in families]
    blocked = {r["entry_id"] for r in excluded}
    forms = {loose(r["plain"]) for r in excluded}
    forms.update(loose(a) for r in test for a in r["accepted"])
    assert len(forms) == manifest["protected_forms"]
    bank = ROOT / "development"
    index = json.loads((bank / "lookup_index.json").read_text(encoding="utf-8"))
    for key, definitions in index.items():
        assert loose(key) not in forms
        assert forms.isdisjoint(tokens(" ".join(definitions)))
    ids = {}
    for name in manifest["counts"]:
        ids[name] = set()
        for row in rows(bank / (name + ".jsonl")):
            assert row["id"].split(":", 1)[1] not in blocked
            assert row.get("info", {}).get("family") not in families
            assert forms.isdisjoint(tokens(visible(row)))
            if row["task"].startswith("lookup"):
                assert row["info"]["target_plain"] in index
            ids[name].add(row["id"])
        assert len(ids[name]) == sum(manifest["counts"][name].values())
    assert ids["eval_recall"] <= ids["rl_train"]
    assert ids["eval_heldout_rule"].isdisjoint(ids["rl_train"] | ids["sft_train"])
