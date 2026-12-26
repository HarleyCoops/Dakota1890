"""Entry-conditioned English rewrites, compatible with a local llama-server."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path("data/stoney_method")
BASE = Path("environments/riggs1890_lexgym/riggs1890_lexgym/data")


def family_split(r):
    if r["split"] != "train":
        return "test"
    seed = ("dev-v1/" + r["info"]["family"]).encode()
    return "dev" if int(hashlib.sha256(seed).hexdigest(), 16) % 10 == 0 else "train"


def anchors():
    import gzip

    with gzip.open(BASE / "rl_train.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            if (
                row["task"] == "gloss"
                and family_split(row) == "train"
                and len(row["accepted"]) == 1
            ):
                word = row["prompt"].split(": ")[-1]
                if len(word) >= 4 and row["info"]["confidence"] >= 0.95:
                    yield row["id"], word, row["answer"]


def call(prompt, port, seed):
    payload = dict(
        model="local",
        temperature=0.65,
        seed=seed,
        max_tokens=105,
        messages=[dict(role="user", content=prompt)],
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def generate(out, limit, port, model, morphology=False, forward=False):
    seen = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
    with model.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if morphology:
        import gzip

        with gzip.open(BASE / "rl_train.jsonl.gz", "rt") as src:
            inflected = {
                r["info"]["entry_id"] for r in map(json.loads, src) if r["task"] == "inflect"
            }
    n = 0
    for uid, word, gloss in anchors():
        if morphology and uid.split(":")[-1] not in inflected:
            continue
        if uid in seen or not (3 <= len(gloss.split()) <= 10) or any(c in gloss for c in "();"):
            continue
        if limit and n >= limit:
            break
        prompt = f"""The only fact you may use is the English definition {gloss!r}.
Write three distinct natural English questions asking for the Dakota word. Use the format What is the Dakota word for "[definition]"? for one. For an action you may ask What is the Dakota term for the action of "[verb in -ing form and all remaining words]"? Rephrase the definition while preserving every detail and scope. Never give the answer. Do not add situations, explanations, customs, people, or extra facts. One question per line. No numbering. End each with ?"""
        if forward:
            prompt = f"""Ask for the English definition of the Dakota dictionary headword {word!r} in three different ways. Reproduce the headword exactly in single quotes each time. No hints, answers or examples. One question per line."""
        seed = int(hashlib.sha256(uid.encode()).hexdigest()[:7], 16)
        reply = call(prompt, port, seed)
        row = dict(
            id=uid, word=word, gloss=gloss, raw=reply, teacher_sha256=sha, seed=seed, prompt=prompt
        )
        with out.open("a") as handle:
            print(json.dumps(row, ensure_ascii=False), file=handle)
        n += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "teacher/teacher.gguf")
    ap.add_argument("--port", type=int, default=18629)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--morphology", action="store_true")
    ap.add_argument("--forward", action="store_true")
    a = ap.parse_args()
    generate(
        a.out or ROOT / ("forward.jsonl" if a.forward else "reverse.jsonl"),
        a.limit,
        a.port,
        a.model,
        a.morphology,
        a.forward,
    )
