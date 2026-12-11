"""Reproduce the prospective inflection test and its compatible training bank."""
import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .orthography import loose, plain
from .restore import SOURCE, digest, verify

LOCK = Path(__file__).with_name("inflection_v1.json")
SIZE = 400


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)


def tokens(text):
    return set(re.findall(r"\w+", plain(text).replace("ŋ", "n")))


def visible(row):
    if "messages" in row:
        return " ".join(m["content"] for m in row["messages"])
    return " ".join([row["prompt"], row["answer"], *row["accepted"]])


def select(train, dev, entries):
    # Exclude every family represented in previous evaluation, even via reverse forms.
    exposed = set()
    excluded = set()
    for row in dev:
        exposed.update(tokens(visible(row)))
        excluded.add(row["info"].get("family"))
    forms = defaultdict(set)
    for entry in entries:
        forms[entry["family"]].add(loose(entry["plain"]))
    candidates = [r for r in train if r["task"] == "inflect"]
    counts = Counter(loose(r["prompt"]) for r in candidates)
    chosen, families, protected = [], set(), set()
    for row in sorted(candidates, key=lambda r: hashlib.sha256(
            ("riggs-inflection-v1/" + r["id"]).encode()).digest()):
        family = row["info"]["family"]
        if family in excluded or family in families or counts[loose(row["prompt"])] != 1:
            continue
        words = forms[family] | {loose(a) for a in row["accepted"]}
        if not all(w.isalpha() for w in words) or words & exposed or words & protected:
            continue
        chosen.append(dict(row, split="test_inflection_v1"))
        families.add(family)
        protected.update(words)
        if len(chosen) == SIZE:
            return chosen, families, protected
    raise ValueError("Insufficient eligible families")


def build(root, out):
    source = root / "lexgym_tasks"
    for name, sha in SOURCE["sha256"].items():
        if name.startswith("tasks_jsonl/") and "mixed" not in name:
            verify(source / Path(name).name, sha)
    graph = root / "lexicon_graph" / "dakota_entries.jsonl"
    train = list(rows(source / "rl_train.jsonl"))
    held = list(rows(source / "eval_heldout_rule.jsonl"))
    recall = list(rows(source / "eval_recall.jsonl"))
    entries = list(rows(graph))
    test, families, protected = select(train, held + recall, entries)
    blocked = {r["entry_id"] for r in entries if r["family"] in families}
    index = json.loads((source / "lookup_index.json").read_text(encoding="utf-8"))
    safe = {k: v for k, v in index.items()
            if loose(k) not in protected and not tokens(" ".join(v)) & protected}

    available = {r["entry_id"] for r in entries if r["plain"] in safe}

    def keep(row):
        if row["id"].split(":", 1)[1] in blocked or tokens(visible(row)) & protected:
            return False
        info = row.get("info", {})
        if row["task"].startswith("lookup"):
            return info["target_plain"] in safe and info["entry_id"] in available
        return True

    bank = out / "development"
    bank.mkdir()
    (bank / "lookup_index.json").write_bytes(json.dumps(safe, ensure_ascii=False).encode())
    sets = {"rl_train": train, "sft_train": rows(source / "sft_train.jsonl"),
            "eval_heldout_rule": held, "eval_recall": recall}
    counts = {}
    for name, records in sets.items():
        kept = list(filter(keep, records))
        write(bank / (name + ".jsonl"), kept)
        counts[name] = dict(sorted(Counter(r["task"] for r in kept).items()))
    write(out / "test_inflection_v1.jsonl", test)
    return {"revision": SOURCE["revision"], "graph_sha256": digest(graph),
            "test_families": len(families), "protected_forms": len(protected),
            "counts": counts, "sha256": {p.relative_to(out).as_posix(): digest(p)
                                        for p in sorted(out.rglob("*")) if p.is_file()}}


def freeze(root):
    dest = root / "inflection_v1"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "staged"
        out.mkdir()
        result = build(root, out)
        if result != json.loads(LOCK.read_text()):
            raise ValueError("Frozen population or training inputs have changed")
        if dest.exists():
            for name, sha in result["sha256"].items():
                verify(dest / name, sha)
        else:
            out.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    freeze(parser.parse_args().root)
