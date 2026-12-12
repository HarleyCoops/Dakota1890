"""Compile paired supervised and online tasks from the Riggs grammar examples."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from .freeze import LOCK, rows, tokens, write
from .restore import digest, verify
from .tasks import SYSTEM_PROMPT

RULE_SHA = "610a832dd38248e878f222c032fdfd012f6751ed8d6f934f07f661e0d9982853"
SYSTEM = SYSTEM_PROMPT.replace("A Dakota-English Dictionary", "Grammar and Dictionary of the Dakota Language")


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def excluded_forms(data):
    """Read only for exclusion at compile time. No test input goes to Tinker."""
    lock = json.loads(LOCK.read_text())
    test = data / "inflection_v1/test_inflection_v1.jsonl"
    graph = data / "lexicon_graph/dakota_entries.jsonl"
    verify(test, lock["sha256"][test.name])
    verify(graph, lock["graph_sha256"])
    reserved = list(rows(test))
    families = {r["info"]["family"] for r in reserved}
    words = {w for r in rows(graph) if r["family"] in families for w in tokens(r["plain"])}
    words.update(w for r in reserved for a in r["accepted"] for w in tokens(a))
    if len(words) != lock["protected_forms"]:
        raise ValueError("Incomplete inflection exclusions")
    return words


def candidates(rules, blocked):
    for rule in rules:
        if not rule["rule_id"].startswith("grammar_") or not rule["source_pages"]:
            continue
        key = fingerprint(rule)
        name = " ".join(rule["rule_name"].split())
        for ex in rule["positive_examples"]:
            english = " ".join((ex.get("english") or "").split())
            answer = " ".join((ex.get("dakota") or "").split()).strip(" .!?")
            if not english or not answer or not re.fullmatch(r"[\w '’ʼ-]+", answer):
                continue
            if any(c.isdigit() or c == "_" for c in answer) or not any(c.isalpha() for c in answer):
                continue
            prompt = f"Apply this Dakota rule: {name}\nGive the Dakota form for: {english}"
            if tokens(prompt + " " + answer) & blocked:
                continue
            if re.search(r"(?<!\w)" + re.escape(normalize(answer)) + r"(?!\w)", normalize(prompt)):
                continue
            # Only require literal markers that occur as standalone words in the witness.
            markers = sorted({normalize(m) for m in re.findall(r"['‘]([\w]+)['’]", name)
                              if normalize(m) in normalize(answer).split()})
            info = {"rule_id": rule["rule_id"], "rule_hash": key, "pages": rule["source_pages"],
                    "rule_type": rule["rule_type"], "english": english, "markers": markers}
            yield {"id": fingerprint([key, english, answer]), "task": "grammar", "info": info,
                   "prompt": prompt, "answer": answer, "accepted": [answer]}


def split_tasks(records):
    groups = defaultdict(dict)
    for row in records:
        groups[normalize(row["prompt"])][normalize(row["answer"])] = row
    unique = [next(iter(g.values())) for g in groups.values() if len(g) == 1]
    dev, train = [], []
    for row in unique:
        target = dev if int(fingerprint(row["info"]["rule_id"]), 16) % 10 == 0 else train
        target.append(row)
    seen = {normalize(r["answer"]) for r in dev}
    cues = {normalize(r["info"]["english"]) for r in dev}
    train = [r for r in train if normalize(r["answer"]) not in seen
             and normalize(r["info"]["english"]) not in cues]
    for name, items in (("train", train), ("development", dev)):
        witnesses = defaultdict(set)
        for row in items:
            witnesses[row["info"]["rule_hash"]].add(normalize(row["answer"]))
        for row in items:
            row["split"] = name
            info = row["info"]
            # Do not award partial credit for another target in the same paradigm.
            info["alternatives"] = sorted(witnesses[info["rule_hash"]] - {normalize(row["answer"])})
    return train, dev


def reward(task, text):
    """Exact witness, ordered similarity and evidence-backed literal constraints."""
    match = re.fullmatch(r"ANSWER:[ \t]*([^\r\n]+)", text.strip(), flags=re.I)
    guess = normalize(match[1]).strip(" .!?") if match else ""
    gold = normalize(task["answer"])
    valid = bool(guess and re.fullmatch(r"[\w '’ʼ-]+", guess) and len(guess) <= 2 * len(gold))
    exact = valid and guess == gold
    markers = task["info"]["markers"]
    wrong_witness = guess in task["info"]["alternatives"]
    compliant = valid and not wrong_witness and all(m in guess.split() for m in markers)
    similarity = SequenceMatcher(None, gold, guess, autojunk=False).ratio() if valid else 0.0
    value = 1.0 if exact else 0.4 * similarity if compliant else 0.0
    return value, {"reward": value, "exact": float(exact), "parse_ok": float(valid),
                   "similarity": similarity, "marker_count": len(markers),
                   "other_witness": float(wrong_witness), "constraints_met": float(compliant)}


def compile_bank(data: Path, out: Path):
    source = data / "rl_training_rules/all_rl_rules.json"
    verify(source, RULE_SHA)
    rules = json.loads(source.read_text(encoding="utf-8"))["rules"]
    train, dev = split_tasks(candidates(rules, excluded_forms(data)))
    if not train or not dev:
        raise ValueError("Empty grammar split")
    for row in train + dev:
        if reward(row, "ANSWER: " + row["answer"])[0] != 1:
            raise ValueError(f"Invalid gold for {row['id']}")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "rl_train.jsonl", train)
    write(out / "dev.jsonl", dev)
    write(out / "sft_train.jsonl", ({"id": r["id"], "rule_hash": r["info"]["rule_hash"],
          "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]},
                       {"role": "assistant", "content": "ANSWER: " + r["answer"]}]} for r in train))
    return {"source": RULE_SHA, "train": len(train), "dev": len(dev),
            "rules": len({r["info"]["rule_hash"] for r in train}),
            "by_type": dict(Counter(r["info"]["rule_type"] for r in train)),
            "marked": sum(bool(r["info"]["markers"]) for r in train),
            "files": {p.name: digest(p) for p in sorted(out.glob("*.jsonl"))}}
