"""Replay from the original evidence, including actual Prime gym loaders and calls."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from dakota_grammar_translation.train_reward import score_train_reward
from .build import records, family_split
from .gym import grammar_environment, tool_environment, rows, tool_reward
from .teacher import ROOT


def check(ok, name):
    if not ok:
        raise ValueError(name)


def recover(stem, affix, forms):
    # Reverse the operation. The builder uses forward insertion.
    return {
        form
        for form in forms
        if any(
            form.startswith(affix, i) and form[:i] + form[i + len(affix) :] == stem
            for i in range(len(form))
        )
    }


def verify_rule(r, entry):
    info = r["info"]
    stem = entry["lookup_gloss"]["info"]["target_plain"]
    op = info["insert"]
    page, options = {"grammar_p19_r9": (47, ("wa", "ya")), "grammar_p24_r1": (52, ("ma", "ni"))}[
        info["rule_id"]
    ]
    check(info["stem"] == stem and op in options and info["source_pages"][-1] == page, r["task_id"])
    check(recover(stem, op, entry["inflect"]["accepted"]) == {r["answer"]}, r["task_id"])
    good = score_train_reward(r["answer"], r["answer"], info)
    check(good["passed"] and good["pattern"] and good["affix"], r["task_id"])
    # A legal shape is insufficient. Even the right letters in the wrong slot must fail.
    wrong = next(t for t in [op + stem, stem + op, stem] if t != r["answer"])
    check(not score_train_reward(wrong, r["answer"], info)["passed"], r["task_id"])


def check_sft(pack, counts):
    index = json.loads((pack / "lookup_index_train.json").read_text())
    latest = {}
    for row in rows(pack / "sft_mixed.jsonl"):
        uid, n = row["id"].split("/")
        msgs = row["messages"]
        check(len(msgs) == int(n) and msgs[-1]["role"] == "assistant", uid)
        check(
            [m["role"] for m in msgs]
            == ["system"] + ["user", "assistant"] * ((len(msgs) - 1) // 2),
            uid,
        )
        if uid in latest:
            check(msgs[:-2] == latest[uid], uid)
        latest[uid] = msgs
        counts["sft_turns"] += 1
    used = set()
    for row in rows(pack / "qa.jsonl"):
        uid = row["task_id"]
        check(uid not in used, uid)
        used.add(uid)
        if uid not in latest:
            continue
        msgs = latest.pop(uid)
        check(row["question"] == msgs[1]["content"], uid)
        prefix = "ANSWER: " if row["task"].startswith("lookup_") else ""
        check(msgs[-1]["content"] == prefix + row["answer"], uid)
        for i in range(2, len(msgs) - 1, 2):
            key = msgs[i]["content"].removeprefix("LOOKUP: ")
            check(msgs[i + 1]["content"] == "ENTRY: " + " | ".join(index[key]), uid)
    check(not latest, "Unknown SFT task")
    counts["unique_questions"] = len(used)


async def audit(pack):
    manifest = json.loads((pack / "report.json").read_text())
    for f, sha in manifest["sha256"].items():
        with (pack / f).open("rb") as handle:
            check(hashlib.file_digest(handle, "sha256").hexdigest() == sha, f)
    refs = records()
    counts = Counter()
    check_sft(pack, counts)
    families = {}
    unique = set()
    for split in ("train", "dev", "test"):
        for r in rows(pack / (split + ".jsonl")):
            info = r["info"]
            eid = info["entry_id"]
            g = refs[eid]
            task = info["task_type"]
            anchor = g["lookup_gloss"]
            family = anchor["info"]["family"]
            check(
                family == info["family"]
                and split == family_split(anchor) == families.setdefault(family, split),
                eid,
            )
            if task == "place":
                verify_rule(r, g)
                counts[split + "_grammar"] += 1
                unique.add((split, eid, info["insert"]))
            else:
                expected = (
                    anchor["info"]["target_plain"]
                    if task == "en_to_dak"
                    else (anchor if task == "gloss" else g[task])["answer"]
                )
                check(expected == r["answer"], eid)
            counts[split + "_answers"] += 1
    gym = grammar_environment(pack)
    for split, ds in [("train", gym.dataset), ("dev", gym.eval_dataset)]:
        check(len(ds) == counts[split + "_grammar"], split)
        for r in ds:
            good = score_train_reward(r["answer"], r["answer"], r["info"])
            check(good["passed"] and good["pattern"] and good["affix"], r["id"])
            counts["prime_grammar_loaded"] += 1
    env = tool_environment(pack)
    for row in env.dataset:
        info = row["info"]
        path = info["path"]
        entry = refs[info["entry_id"]]
        src = entry[info["task_type"]]
        check(family_split(src) == "train" and src["answer"] == row["answer"], info["id"])
        check(
            path[0] == entry["lookup_gloss"]["info"]["target_plain"]
            and path[-1] == src["info"]["target_plain"],
            info["id"],
        )
        answer = row["answer"]
        state = {"info": info}
        result = [dict(role="assistant", content="ANSWER: " + answer)]
        check(tool_reward(result, answer, info, state) == 0, info["id"])
        for i, key in enumerate(path):
            response = await env.env_response(
                [dict(role="assistant", content="LOOKUP: " + key)], state
            )
            expected = answer if i + 1 == len(path) else "[derived from: " + path[i + 1] + "]"
            check(expected in response[0]["content"], info["id"])
        check(tool_reward(result, answer, info, state) == 1, info["id"])
        counts["prime_tool_" + str(len(path)) + "_hop"] += 1
    counts["train_grammar_facts"] = sum(split == "train" for split, _, _ in unique)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=ROOT / "pack")
    args = parser.parse_args()
    result = asyncio.run(audit(args.pack))
    print(json.dumps(result, indent=2))
