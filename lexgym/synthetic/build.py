"""Compile the dictionary lane and the independent grammar lane into Prime-compatible JSONL."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .frames import FRAMES
from .proposals import INDUCED, read_replies
from .teacher import BASE, ROOT, family_split
from ..orthography import plain, parse_headword
from ..scoring import score
from ..tasks import LOOKUP_BUDGET, LOOKUP_SYSTEM_PROMPT

TOOL_PROMPT = "Answer using only the Riggs volume. " + LOOKUP_SYSTEM_PROMPT.split("(1890). ", 1)[
    1
].format(budget=LOOKUP_BUDGET)
QUOTE_MAP = str.maketrans({c: chr(39) for c in '“”‘’"'})
SINGLE_PROMPT = (
    "Answer using only the Riggs volume. Keep its exact spelling. Give just the answer on one line."
)
LEXICON_SHA = {
    "rl_train.jsonl.gz": "e4da6a7e0e66e93e30ac28a0ff8843cc67fc2d33c78fe50f91140b23583283ba",
    "eval_heldout_rule.jsonl.gz": "ef11001e6bd6ffda21690d32a4b836883768c1aa9555794d7135ee44c4887df0",
    "lookup_index.json.gz": "0835b230f05e198699f0e5e392093c7db9472bea9525fcc1ce49d566432cf916",
}
RULE_SHA = "610a832dd38248e878f222c032fdfd012f6751ed8d6f934f07f661e0d9982853"
SLOTS = {"grammar_p19_r9": ("wa", "ya"), "grammar_p24_r1": ("ma", "ni")}


def output(f, row):
    print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f)


def rules(path, out):
    if hashlib.sha256(path.read_bytes()).hexdigest() != RULE_SHA:
        raise ValueError("Expected the versioned Dakota grammar extraction")
    raw = json.loads(path.read_text())["rules"]
    keys = Counter(r["rule_id"] for r in raw)
    compiled = {}
    with (out / "grammar_inventory.jsonl").open("w") as f:
        for r in raw:
            if not r["rule_id"].startswith("grammar_"):
                continue
            uid = r["rule_id"]
            if uid in SLOTS and keys[uid] == 1:
                if not all(op in r["dakota_pattern"] for op in SLOTS[uid]):
                    raise ValueError(uid)
                compiled[uid] = r
            output(
                f,
                dict(
                    record_sha256=hashlib.sha256(
                        json.dumps(r, sort_keys=True).encode()
                    ).hexdigest(),
                    status="insertion_shape" if uid in compiled else "inventory",
                    rule=r,
                ),
            )
    if set(compiled) != set(SLOTS):
        raise ValueError("Missing or ambiguous rule")
    return compiled


def insertion(w, forms, affix):
    """A structural match and a unique dictionary witness must both exist."""
    possibilities = {w[:i] + affix + w[i:] for i in range(len(w) + 1)}
    hits = possibilities.intersection(forms)
    return next(iter(hits)) if len(hits) == 1 else None


def load(name):
    with gzip.open(BASE / (name + ".jsonl.gz"), "rt") as f:
        for line in f:
            yield json.loads(line)


def records():
    by_entry = defaultdict(dict)
    for name in ["rl_train", "eval_heldout_rule"]:
        for r in load(name):
            if r["task"] != "en_to_dak":
                by_entry[r["info"]["entry_id"]][r["task"]] = r
    return by_entry


def facts(group, index, owners, definitions, ruleset, counts):
    anchor = group.get("lookup_gloss")
    if not anchor:
        return
    info = anchor["info"]
    w = info["target_plain"]
    if len(w) < 3 or len(index[w]) != 1 or len(owners[w]) != 1 or (info["confidence"] or 0) < 0.95:
        counts["excluded_entries"] += 1
        return
    split = family_split(anchor)
    gloss = anchor["answer"]
    if (
        not gloss
        or len(gloss) > 180
        or len(gloss.splitlines()) != 1
        or any(
            len(plain(z)) >= 3 and owners.get(plain(z), {split}) != {split}
            for z in re.findall(r"[\w'-]+", gloss)
        )
    ):
        counts["excluded_gloss"] += 1
        return
    # Each item gives operation, prompt slots, exact key, optional rule and observed tool path.
    if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", gloss, re.I) is None:
        yield "gloss", [w], gloss, None, []
        if len(definitions[gloss.casefold()]) == 1:
            yield "en_to_dak", [gloss], w, None, []
    yield "lookup_gloss", [w], gloss, None, [w]
    for k in ("syllabify", "pos", "root", "inflect", "lookup_root_gloss"):
        if k not in group:
            continue
        r = group[k]
        answer = r["answer"]
        if k == "syllabify":
            if parse_headword(answer) and plain(answer) == w:
                yield k, [w], answer, None, []
        elif k == "pos":
            if len(r["accepted"]) == 1:
                yield k, [w], answer, None, []
        elif k == "root":
            if (
                len(r["accepted"]) == 1
                and answer in index
                and answer != w
                and owners[answer] == {split}
            ):
                yield k, [w], answer, None, []
        elif k == "lookup_root_gloss":
            parent = r["info"]["target_plain"]
            if (
                parent != w
                and owners[parent] == {split}
                and len(index[parent]) == 1
                and len(answer.splitlines()) == 1
            ):
                yield k, [w], answer, None, [w, parent]
        else:
            fs = r["accepted"]
            if len(fs) != len(set(fs)) or w in fs or any(owners[plain(f)] != {split} for f in fs):
                counts["excluded_form_sets"] += 1
                continue
            yield k, [w], answer, None, []
            for rule_id, ops in SLOTS.items():
                for op in ops:
                    candidate = insertion(w, fs, op)
                    if candidate:
                        yield "place", [w, op], candidate, ruleset[rule_id], []
                    else:
                        counts["no_unique_insertion"] += 1


def transcript(row, index):
    path = row["info"]["path"]
    system = TOOL_PROMPT if path else SINGLE_PROMPT
    msgs = [dict(role="system", content=system), dict(role="user", content=row["prompt"])]
    for word in path:
        msgs.extend(
            [
                dict(role="assistant", content="LOOKUP: " + word),
                dict(role="user", content="ENTRY: " + " | ".join(index[word])),
            ]
        )
    msgs.append(dict(role="assistant", content=("ANSWER: " if path else "") + row["answer"]))
    return msgs


def variants_for(k, slots, split, enrich, eid, reverse):
    if split != "train":
        return [(FRAMES[k][0].format(*slots), "controlled")]
    variants = list(enrich[eid, k])
    variants.extend((frame.format(*slots), "teacher_frame") for frame in INDUCED.get(k, ()))
    variants.extend((frame.format(*slots), "controlled") for frame in FRAMES[k])
    if k == "place":
        for question, origin in reverse:
            variants.append(
                (
                    question
                    + f" Use its plain headword as the stem. Return only the listed inflection obtained by inserting “{slots[1]}” once.",
                    "composed_" + origin,
                )
            )
    return variants


def build(out, rule_path, replies=()):
    for name, expected in LEXICON_SHA.items():
        if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected dictionary extraction " + name)
    out.mkdir(parents=True, exist_ok=False)
    ruleset = rules(rule_path, out)
    groups = records()
    with gzip.open(BASE / "lookup_index.json.gz") as handle:
        index = json.load(handle)
    owners = defaultdict(set)
    defs = defaultdict(set)
    entry_words = {}
    counts = Counter()
    seen_entries = set()
    for eid, g in groups.items():
        lookup = g.get("lookup_gloss")
        if lookup:
            w = lookup["info"]["target_plain"]
            entry_words[eid] = w
            owners[w].add(family_split(lookup))
            defs[lookup["answer"].casefold()].add(w)
        for f in g.get("inflect", {}).get("accepted", []):
            owners[plain(f)].add(family_split(g["inflect"]))
    # Only expose train-family entries through the tool. Do not export full unfiltered notes.
    allowed = {}
    for eid, w in entry_words.items():
        g = groups[eid]
        gloss = g["lookup_gloss"]["answer"]
        if (
            len(index[w]) != 1
            or owners[w] != {"train"}
            or family_split(g["lookup_gloss"]) != "train"
        ):
            continue
        if any(
            len(plain(t)) >= 3 and owners.get(plain(t), {"train"}) != {"train"}
            for t in re.findall(r"[\w'-]+", gloss)
        ):
            continue
        parent = g.get("lookup_root_gloss", {}).get("info", {}).get("target_plain")
        link = f" [derived from: {parent}]" if parent and owners[parent] == {"train"} else ""
        allowed[w] = [f"{w}, {gloss}{link} (scan page {g['lookup_gloss']['info']['page']})"]
    (out / "lookup_index_train.json").write_text(json.dumps(allowed, ensure_ascii=False))
    enrich = read_replies(replies, groups, family_split, counts)
    files = {
        name: (out / (name + ".jsonl")).open("w")
        for name in (
            "train",
            "dev",
            "test",
            "qa",
            "sft_mixed",
            "tools",
            "grammar_train",
            "grammar_dev",
            "grammar_test",
        )
    }
    used = set()
    families = defaultdict(set)
    skills = Counter()
    try:
        for eid, g in groups.items():
            if eid not in entry_words:
                continue
            ref = g["lookup_gloss"]
            split = family_split(ref)
            reverse = []
            for k, slots, answer, rule, path in facts(g, index, owners, defs, ruleset, counts):
                if split != "train" and (path or k in ("gloss", "en_to_dak")):
                    continue
                if path and not all(p in allowed for p in path):
                    continue
                if path and answer not in allowed[path[-1]][0]:
                    raise ValueError(eid)
                if k != "place":
                    task = {
                        "task": k,
                        "answer": answer,
                        "accepted": g[k]["accepted"] if k in ("inflect", "root") else [answer],
                    }
                    if score(task, "ANSWER: " + answer)[0] != 1:
                        counts["gym_gold_failure"] += 1
                        continue
                variants = variants_for(k, slots, split, enrich, eid, reverse)
                first = True
                for prompt, method in variants:
                    key = " ".join(prompt.casefold().split()).translate(QUOTE_MAP)
                    if (
                        key in used
                        or re.search(r"(?<!\w)" + re.escape(answer.casefold()) + r"(?!\w)", key)
                        or len(prompt.splitlines()) != 1
                    ):
                        counts["duplicate_or_leak"] += 1
                        continue
                    used.add(key)
                    if k == "en_to_dak" and (not reverse or method.startswith("llm_")):
                        reverse.append((prompt, method))
                    uid = "qa_" + hashlib.sha256(key.encode()).hexdigest()[:20]
                    info = dict(
                        entry_id=eid,
                        family=ref["info"]["family"],
                        task_type=k,
                        source_pages=[ref["info"]["page"]],
                        rule_id=None,
                        difficulty="medium",
                        path=path,
                        method=method,
                    )
                    if rule:
                        info.update(
                            rule_id=rule["rule_id"],
                            source_pages=info["source_pages"] + rule["source_pages"],
                            insert=slots[1],
                            stem=slots[0],
                            difficulty="hard",
                            required_affixes=[slots[1]],
                            verification_pattern=r"\A(?:"
                            + "|".join(
                                re.escape(slots[0][:i] + slots[1] + slots[0][i:])
                                for i in range(len(slots[0]) + 1)
                            )
                            + r")\Z",
                        )
                    row = dict(task_id=uid, prompt=prompt, answer=answer, info=info)
                    families[split].add(info["family"])
                    if not path:
                        output(files[split], row)
                        counts[split] += 1
                        if rule:
                            output(files["grammar_" + split], row)
                            counts["grammar_" + split] += 1
                    if split == "train":
                        output(
                            files["qa"],
                            dict(
                                question=prompt,
                                answer=answer,
                                original_id=eid,
                                task_id=uid,
                                method=method,
                                task=k,
                            ),
                        )
                        seen_entries.add(eid)
                        skills[k] += 1
                        counts[method] += 1
                        if path:
                            output(files["tools"], row)
                            counts["tools"] += 1
                        # Avoid weighting one fact by its number of surface forms in the first SFT pass.
                        if first or method.startswith(("llm_", "composed_")):
                            first = False
                            msgs = transcript(row, allowed)
                            for i in range(3, len(msgs) + 1, 2):
                                output(
                                    files["sft_mixed"],
                                    dict(id=uid + f"/{i}", task=k, messages=msgs[:i]),
                                )
                                counts["sft_turns"] += 1
    finally:
        for f in files.values():
            f.close()
    if sum(map(len, families.values())) != len(set.union(*families.values())):
        raise ValueError("Split conflict")
    report = dict(
        inputs={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                rule_path,
                BASE / "rl_train.jsonl.gz",
                BASE / "eval_heldout_rule.jsonl.gz",
                BASE / "lookup_index.json.gz",
                *replies,
            ]
        },
        counts=counts,
        train_entries=len(seen_entries),
        train_by_skill=skills,
        families={k: len(v) for k, v in families.items()},
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())},
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "pack")
    ap.add_argument("--rules", type=Path, default=ROOT / "rules.json")
    ap.add_argument(
        "--replies", type=Path, nargs="*", default=[Path(__file__).with_name("pilot.jsonl")]
    )
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.rules, args.replies), indent=2))
