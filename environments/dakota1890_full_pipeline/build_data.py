"""Compile leak-free task and dictionary archives for `dakota1890-full-pipeline`.

Partitions all Riggs (1890) word families into three strictly disjoint sets:
  - `train`: 90% of LexGym `train` families (matching `lexgym.synthetic.teacher.family_split`)
  - `val`:   10% of LexGym `train` families (`sha256("dev-v1/" + family) % 10 == 0`)
  - `test`:  100% of LexGym unseen held-out families (`eval_heldout_rule`)

Builds:
  - `lookup_index_train.json.gz` (strictly `train`-family headwords and cross-references only)
  - `lookup_index_full.json.gz`  (full Riggs 1890 lookup index, used ONLY for `val`/`test`)
  - `closed_book_{train,val,test}.jsonl.gz`
  - `grammar_{train,val,test}.jsonl.gz`
  - `tool_lookup_{train,val,test}.jsonl.gz`
  - `recall_test.jsonl.gz`
  - `manifest.json`
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
OUT_DIR = HERE / "dakota1890_full_pipeline" / "data"

import importlib.util

def _load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_PKG_DIR = HERE / "dakota1890_full_pipeline"
_orth = _load_local_module("dakota1890_full_pipeline.orthography", _PKG_DIR / "orthography.py")
_scor = _load_local_module("dakota1890_full_pipeline.scoring", _PKG_DIR / "scoring.py")
loose, plain = _orth.loose, _orth.plain
score = _scor.score

WORD_RE = re.compile(r"Dakota word (\S+?)[?]?(?: is derived|$)")


def split_of_family(lexgym_split: str, family: str | None) -> str:
    if lexgym_split != "train":
        return "test"
    if not family:
        return "train"
    seed = ("dev-v1/" + family).encode("utf-8")
    return "val" if int(hashlib.sha256(seed).hexdigest(), 16) % 10 == 0 else "train"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl_gz(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(gzip.compress(raw, mtime=0))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_gz(path: Path, obj: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(gzip.compress(raw, mtime=0))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MemIndex:
    def __init__(self, entries: dict[str, list[str]]) -> None:
        self.entries = entries
        self._loose: dict[str, list[str]] = {}
        for k in entries:
            self._loose.setdefault(loose(k), []).append(k)

    def lookup(self, word: str) -> tuple[str, str | None]:
        key = plain(word).strip(" .").replace(" ", "")
        if key in self.entries:
            return "ENTRY: " + " | ".join(self.entries[key]), key
        return "", None


def convert_lexgym_row(row: dict, split_name: str, index: MemIndex | None = None) -> dict | None:
    info = row.get("info") or {}
    t_type = row["task"]
    gold_hops: list[str] = []
    target_plain = info.get("target_plain") or ""

    if t_type.startswith("lookup"):
        assert index is not None
        m = WORD_RE.search(row["prompt"])
        if not m or not target_plain:
            return None
        first_word = plain(m.group(1)).strip(" .")
        gold_hops = [first_word] if t_type == "lookup_gloss" else [first_word, target_plain]
        seen_target = False
        for hop in gold_hops:
            _, found = index.lookup(hop)
            if found is None:
                return None
            if found == target_plain:
                seen_target = True
        if not seen_target:
            return None

    task_check = {
        "task": t_type,
        "prompt": row["prompt"],
        "answer": row["answer"],
        "accepted": row["accepted"],
        "arm": "morph_verified",
        "info": info,
    }
    if score(task_check, f"ANSWER: {row['answer']}")[0] != 1.0:
        return None

    return {
        "id": row["id"],
        "prompt": row["prompt"],
        "task_type": t_type,
        "split": split_name,
        "answer": row["answer"],
        "accepted": list(row["accepted"]),
        "entry_id": info.get("entry_id") or "",
        "family": info.get("family") or "",
        "page": int(info.get("page") or 0),
        "target_plain": target_plain,
        "gold_hops": gold_hops,
        "rule_id": "",
        "stem": "",
        "insert_affix": "",
        "verification_pattern": "",
    }


def convert_grammar_row(row: dict, split_name: str) -> dict | None:
    info = row["info"]
    out = {
        "id": row["task_id"],
        "prompt": row["prompt"],
        "task_type": "place",
        "split": split_name,
        "answer": row["answer"],
        "accepted": [row["answer"]],
        "entry_id": info.get("entry_id") or "",
        "family": info.get("family") or "",
        "page": int((info.get("source_pages") or [0])[0]),
        "target_plain": "",
        "gold_hops": [],
        "rule_id": info.get("rule_id") or "",
        "stem": info.get("stem") or "",
        "insert_affix": info.get("insert") or "",
        "verification_pattern": info.get("verification_pattern") or "",
    }
    task_check = {
        "task": "place",
        "prompt": out["prompt"],
        "answer": out["answer"],
        "accepted": out["accepted"],
        "arm": "morph_verified",
        "info": {
            "stem": out["stem"],
            "insert": out["insert_affix"],
            "verification_pattern": out["verification_pattern"],
        },
    }
    if score(task_check, f"ANSWER: {out['answer']}")[0] != 1.0:
        return None
    return out


def build() -> dict:
    lex_dir = REPO_ROOT / "data" / "lexgym_tasks"
    graph_dir = REPO_ROOT / "data" / "lexicon_graph"
    pack_dir = REPO_ROOT / "data" / "full_pipeline_pack"

    dakota_entries = load_jsonl(graph_dir / "dakota_entries.jsonl")
    full_lookup: dict[str, list[str]] = json.loads((lex_dir / "lookup_index.json").read_text(encoding="utf-8"))

    # Map every Dakota headword and inflected form to the splits owning it.
    owners: dict[str, set[str]] = collections.defaultdict(set)
    families_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for e in dakota_entries:
        sp = split_of_family(e["split"], e.get("family"))
        if e.get("family"):
            families_by_split[sp].add(e["family"])
        if e.get("plain"):
            owners[plain(e["plain"])].add(sp)
        for fm in e.get("inflected_forms") or []:
            if plain(fm):
                owners[plain(fm)].add(sp)

    assert not (families_by_split["train"] & families_by_split["val"]), "train/val family leak"
    assert not (families_by_split["train"] & families_by_split["test"]), "train/test family leak"
    assert not (families_by_split["val"] & families_by_split["test"]), "val/test family leak"

    # Strict train-only lookup index: exclude any headword owned by val or test, AND scrub/drop
    # entries whose derived_from or inflected_forms reference non-train surface forms.
    train_lookup: dict[str, list[str]] = {}
    non_train_forms = {w for w, sps in owners.items() if sps != {"train"} and len(w) >= 3}
    for hw, cards in full_lookup.items():
        if owners.get(hw) != {"train"}:
            continue
        clean_cards = []
        for c in cards:
            tokens = {plain(tok) for tok in re.findall(r"[\w'-]+", c) if len(plain(tok)) >= 3}
            if tokens & non_train_forms:
                continue
            clean_cards.append(c)
        if clean_cards:
            train_lookup[hw] = clean_cards

    mem_train = MemIndex(train_lookup)
    mem_full = MemIndex(full_lookup)

    rl_train = load_jsonl(lex_dir / "rl_train.jsonl")
    eval_heldout = load_jsonl(lex_dir / "eval_heldout_rule.jsonl")
    eval_recall = load_jsonl(lex_dir / "eval_recall.jsonl")

    grammar_train_raw = load_jsonl(pack_dir / "grammar_train.jsonl")
    grammar_val_raw = load_jsonl(pack_dir / "grammar_dev.jsonl")
    grammar_test_raw = load_jsonl(pack_dir / "grammar_test.jsonl")

    closed_book: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    grammar_only: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    tool_lookup: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    recall_test: list[dict] = []

    for r in rl_train:
        info = r.get("info") or {}
        fam = info.get("family")
        if r["task"] == "en_to_dak":
            # Keep two-witness en_to_dak strictly if every accepted Dakota form is exclusively train.
            acc_plains = {plain(a).replace(" ", "") for a in r["accepted"]}
            if any(owners.get(p) != {"train"} for p in acc_plains):
                continue
            sp = "train"
        else:
            sp = split_of_family(r["split"], fam)

        if r["task"].startswith("lookup"):
            if sp == "train":
                conv = convert_lexgym_row(r, "train", mem_train)
                if conv:
                    tool_lookup["train"].append(conv)
            elif sp == "val":
                conv = convert_lexgym_row(r, "val", mem_full)
                if conv:
                    tool_lookup["val"].append(conv)
        else:
            # On val (unseen word families), closed-book evaluates generalizable rule skills only
            # (syllabify, pos, inflect, root), matching eval_heldout_rule.
            if sp == "val" and r["task"] in ("gloss", "en_to_dak"):
                continue
            conv = convert_lexgym_row(r, sp)
            if conv:
                closed_book[sp].append(conv)

    for r in eval_heldout:
        if r["task"].startswith("lookup"):
            conv = convert_lexgym_row(r, "test", mem_full)
            if conv:
                tool_lookup["test"].append(conv)
        else:
            conv = convert_lexgym_row(r, "test")
            if conv:
                closed_book["test"].append(conv)

    for r in eval_recall:
        # Filter recall to strictly train-split vocabulary (exclude val-split entries so val stays unseen).
        fam = (r.get("info") or {}).get("family")
        if r["task"] == "en_to_dak":
            acc_plains = {plain(a).replace(" ", "") for a in r["accepted"]}
            if any(owners.get(p) != {"train"} for p in acc_plains):
                continue
        elif split_of_family("train", fam) != "train":
            continue
        conv = convert_lexgym_row(r, "test")
        if conv:
            recall_test.append(conv)

    # Deduplicate grammar_train by (entry_id, insert_affix) for balanced RLclosed_book weighting
    # while keeping full varied-prompt grammar_train in grammar_only["train"] and up to 2 frames in closed_book["train"].
    seen_gram_cb: collections.Counter[tuple[str, str]] = collections.Counter()
    for sp, raw_rows in (("train", grammar_train_raw), ("val", grammar_val_raw), ("test", grammar_test_raw)):
        for r in raw_rows:
            conv = convert_grammar_row(r, sp)
            if not conv:
                continue
            assert conv["family"] in families_by_split[sp], f"Grammar family split mismatch: {conv['family']}"
            grammar_only[sp].append(conv)
            key = (conv["entry_id"], conv["insert_affix"])
            if sp != "train" or seen_gram_cb[key] < 2:
                seen_gram_cb[key] += 1
                closed_book[sp].append(conv)

    # Final cross-split family disjointness audit across all emitted task lists.
    emitted_fams = {"train": set(), "val": set(), "test": set()}
    for sp in ("train", "val", "test"):
        for row in closed_book[sp] + grammar_only[sp] + tool_lookup[sp]:
            if row["family"]:
                emitted_fams[sp].add(row["family"])
    assert not (emitted_fams["train"] & emitted_fams["val"]), "Emitted train/val family overlap"
    assert not (emitted_fams["train"] & emitted_fams["test"]), "Emitted train/test family overlap"
    assert not (emitted_fams["val"] & emitted_fams["test"]), "Emitted val/test family overlap"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    counts: dict[str, int] = {}

    digests["lookup_index_train.json.gz"] = write_json_gz(OUT_DIR / "lookup_index_train.json.gz", train_lookup)
    digests["lookup_index_full.json.gz"] = write_json_gz(OUT_DIR / "lookup_index_full.json.gz", full_lookup)
    counts["lookup_index_train_headwords"] = len(train_lookup)
    counts["lookup_index_full_headwords"] = len(full_lookup)

    for sp in ("train", "val", "test"):
        fn_cb = f"closed_book_{sp}.jsonl.gz"
        digests[fn_cb] = write_jsonl_gz(OUT_DIR / fn_cb, closed_book[sp])
        counts[fn_cb] = len(closed_book[sp])

        fn_gr = f"grammar_{sp}.jsonl.gz"
        digests[fn_gr] = write_jsonl_gz(OUT_DIR / fn_gr, grammar_only[sp])
        counts[fn_gr] = len(grammar_only[sp])

        fn_tl = f"tool_lookup_{sp}.jsonl.gz"
        digests[fn_tl] = write_jsonl_gz(OUT_DIR / fn_tl, tool_lookup[sp])
        counts[fn_tl] = len(tool_lookup[sp])

    digests["recall_test.jsonl.gz"] = write_jsonl_gz(OUT_DIR / "recall_test.jsonl.gz", recall_test)
    counts["recall_test.jsonl.gz"] = len(recall_test)

    manifest = {
        "families": {sp: len(emitted_fams[sp]) for sp in ("train", "val", "test")},
        "family_overlaps": {
            "train_val": len(emitted_fams["train"] & emitted_fams["val"]),
            "train_test": len(emitted_fams["train"] & emitted_fams["test"]),
            "val_test": len(emitted_fams["val"] & emitted_fams["test"]),
        },
        "counts": counts,
        "sha256": digests,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
