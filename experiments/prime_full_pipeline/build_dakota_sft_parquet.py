"""Build the leak-free, tool-preserving Dakota 1890 full-pipeline SFT Parquet dataset.

Fixes all four defects of the prior `dakota_prime/build_omnicorpus.py` build:
  1. Preserves genuine multi-turn dictionary lookup trajectories (both native `@vf.tool`
     `lookup_entry` OpenAI tool-call episodes matching `dakota1890-full-pipeline@0.1.0`
     byte-for-byte and legacy plain-text `LOOKUP: <word>` episodes) instead of flattening
     lookup tasks into ungrounded single-turn `ANSWER:` shortcuts.
  2. Enforces strict 3-way word-family isolation (`train` / `val` / `test`) with zero
     family overlap and zero exclusive held-out surface-form leakage into `train.parquet`.
  3. Integrates the book-grounded synthetic curriculum (`data/full_pipeline_pack/`),
     including all 14,122 Riggs Grammar sections 48/55 `wa/ya/ma/ni` marker-placement
     training tasks and teacher/controlled varied-clue rows.
  4. Emits a clean unified Arrow schema (`messages`, `tools`, `source`, `task`, `split`)
     into `data/prime_full_pipeline/train.parquet` and `validation.parquet` compatible
     with `prime-rl` `HFSource` (`datasets.load_dataset`) and `Qwen36Renderer`.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

import types

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PKG_ROOT = REPO_ROOT / "environments" / "dakota1890_full_pipeline"
for p in (REPO_ROOT, ENV_PKG_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if sys.platform == "win32" and "fcntl" not in sys.modules:
    _fcntl = types.ModuleType("fcntl")
    _fcntl.LOCK_EX = 2  # type: ignore[attr-defined]
    _fcntl.LOCK_SH = 1  # type: ignore[attr-defined]
    _fcntl.LOCK_NB = 4  # type: ignore[attr-defined]
    _fcntl.LOCK_UN = 8  # type: ignore[attr-defined]
    _fcntl.flock = lambda *a, **kw: None  # type: ignore[attr-defined]
    _fcntl.ioctl = lambda *a, **kw: b"\x00\x00\x00\x00"  # type: ignore[attr-defined]
    sys.modules["fcntl"] = _fcntl
if sys.platform == "win32" and "termios" not in sys.modules:
    _termios = types.ModuleType("termios")
    _termios.FIONREAD = 0x541B  # type: ignore[attr-defined]
    sys.modules["termios"] = _termios

from dakota1890_full_pipeline.orthography import loose, plain
from dakota1890_full_pipeline.scoring import score
from dakota1890_full_pipeline.taskset import (
    CLOSED_BOOK_SYSTEM_PROMPT,
    TOOL_LOOKUP_SYSTEM_PROMPT,
)
from dakota1890_full_pipeline.toolset import (
    RiggsLookupToolset,
    RiggsLookupToolsetConfig,
)
from lexgym.tasks import LOOKUP_BUDGET, LOOKUP_SYSTEM_PROMPT

SCHOLAR_SYSTEM_PROMPT = (
    "You are an expert bilingual Dakota-English scholar grounded in Stephen R. Riggs, "
    "A Dakota-English Dictionary (1890) and Dakota Grammar (1890). "
    "Preserve exact Dakota orthography, syllabification, stress, inflection, and grammatical rules."
)

WORD_RE = re.compile(r"Dakota word (\S+?)[?]?(?: is derived|$)")


def split_of_family(lexgym_split: str, family: str | None) -> str:
    if lexgym_split != "train":
        return "test"
    if not family:
        return "train"
    seed = ("dev-v1/" + family).encode("utf-8")
    return "val" if int(hashlib.sha256(seed).hexdigest(), 16) % 10 == 0 else "train"


async def extract_mcp_lookup_tool_schema() -> dict[str, Any]:
    """Query `MCPServer` directly so SFT `tools` JSON matches Stage 2 RL `NullHarness` byte-for-byte."""
    from mcp.server.mcpserver import MCPServer

    toolset = RiggsLookupToolset(RiggsLookupToolsetConfig(split="train", max_lookups=LOOKUP_BUDGET))
    server = MCPServer("dakota1890_schema")
    toolset.register(server)
    tools = await server.list_tools()
    assert len(tools) == 1 and tools[0].name == "lookup_entry"
    t = tools[0]
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description or "",
            "parameters": t.input_schema,
        },
    }


def make_msg(
    role: str,
    content: str,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_call_id: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    return {
        "role": role,
        "content": content,
        "tool_calls": tool_calls,
        "tool_call_id": tool_call_id,
        "name": name,
    }


def make_single_turn_row(
    *,
    system: str,
    user: str,
    assistant: str,
    source: str,
    task: str,
    split: str,
) -> dict[str, Any]:
    return {
        "messages": [
            make_msg("system", system.strip()),
            make_msg("user", user.strip()),
            make_msg("assistant", assistant.strip()),
        ],
        "tools": "[]",
        "source": source,
        "task": task,
        "split": split,
    }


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
        near = self._loose.get(loose(key), [])
        if near:
            return f"NO ENTRY for '{key}'. Similar spelling: {', '.join(near[:3])}", None
        return f"NO ENTRY for '{key}'.", None


def build_native_tool_row(
    *,
    prompt: str,
    answer: str,
    accepted: list[str],
    task_type: str,
    hops: list[str],
    target_plain: str,
    index: MemIndex,
    tools_json: str,
    source: str,
    split: str,
) -> dict[str, Any] | None:
    msgs = [
        make_msg("system", TOOL_LOOKUP_SYSTEM_PROMPT.format(budget=LOOKUP_BUDGET)),
        make_msg("user", prompt.strip()),
    ]
    seen_target = False
    for idx, word in enumerate(hops):
        obs, found = index.lookup(word)
        if found is None:
            return None
        if found == target_plain:
            seen_target = True
        call_id = f"call_riggs_{idx}"
        msgs.append(
            make_msg(
                "assistant",
                "",
                tool_calls=[
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "lookup_entry",
                            "arguments": json.dumps({"word": word}, ensure_ascii=False),
                        },
                    }
                ],
            )
        )
        msgs.append(make_msg("tool", obs, tool_call_id=call_id, name="lookup_entry"))

    final_reply = f"ANSWER: {answer.strip()}"
    if not seen_target:
        return None
    reward, _ = score({"task": task_type, "answer": answer, "accepted": accepted}, final_reply)
    if float(reward) != 1.0:
        return None
    msgs.append(make_msg("assistant", final_reply))
    return {
        "messages": msgs,
        "tools": tools_json,
        "source": source,
        "task": task_type,
        "split": split,
    }


def build_legacy_text_lookup_rows(
    *,
    prompt: str,
    answer: str,
    accepted: list[str],
    task_type: str,
    hops: list[str],
    target_plain: str,
    index: MemIndex,
    source: str,
    split: str,
) -> list[dict[str, Any]]:
    msgs = [
        make_msg("system", LOOKUP_SYSTEM_PROMPT.format(budget=LOOKUP_BUDGET)),
        make_msg("user", prompt.strip()),
    ]
    seen_target = False
    for word in hops:
        obs, found = index.lookup(word)
        if found is None:
            return []
        if found == target_plain:
            seen_target = True
        msgs.append(make_msg("assistant", f"LOOKUP: {word}"))
        msgs.append(make_msg("user", obs))
    final_reply = f"ANSWER: {answer.strip()}"
    if not seen_target:
        return []
    reward, _ = score({"task": task_type, "answer": answer, "accepted": accepted}, final_reply)
    if float(reward) != 1.0:
        return []
    msgs.append(make_msg("assistant", final_reply))
    # With Qwen36Renderer(enable_thinking=False), historical assistant turns before `role: user`
    # keep `<think>\n\n</think>\n\n`, so a single full conversation row trains every assistant turn cleanly.
    return [
        {
            "messages": msgs,
            "tools": "[]",
            "source": source,
            "task": task_type,
            "split": split,
        }
    ]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def contains_heldout_surface(text: str, blocklist: set[str]) -> bool:
    for tok in re.findall(r"[\w'-]+", text):
        p = plain(tok)
        if len(p) >= 3 and p in blocklist:
            return True
    return False


def parquet_arrow_schema() -> pa.Schema:
    tool_func = pa.struct([("name", pa.string()), ("arguments", pa.string())])
    tool_call = pa.struct([("id", pa.string()), ("type", pa.string()), ("function", tool_func)])
    message = pa.struct(
        [
            ("role", pa.string()),
            ("content", pa.string()),
            ("tool_calls", pa.list_(tool_call)),
            ("tool_call_id", pa.string()),
            ("name", pa.string()),
        ]
    )
    return pa.schema(
        [
            ("messages", pa.list_(message)),
            ("tools", pa.string()),
            ("source", pa.string()),
            ("task", pa.string()),
            ("split", pa.string()),
        ]
    )


def deduplicate_and_shuffle(rows: list[dict[str, Any]], seed: int) -> tuple[list[dict[str, Any]], dict[str, int], int]:
    dedup: list[dict[str, Any]] = []
    seen: set[bytes] = set()
    by_source: collections.Counter[str] = collections.Counter()
    total_chars = 0
    for row in rows:
        sig_parts = [row["tools"]]
        for m in row["messages"]:
            tc = json.dumps(m["tool_calls"], sort_keys=True, ensure_ascii=False) if m["tool_calls"] else ""
            sig_parts.append(f"{m['role']}:{m['content']}:{tc}")
        digest = hashlib.blake2b("\x00".join(sig_parts).encode("utf-8"), digest_size=16).digest()
        if digest in seen:
            continue
        seen.add(digest)
        dedup.append(row)
        by_source[row["source"]] += 1
        total_chars += sum(len(m["content"]) + (len(json.dumps(m["tool_calls"])) if m["tool_calls"] else 0) for m in row["messages"])
    rng = random.Random(seed)
    rng.shuffle(dedup)
    return dedup, dict(sorted(by_source.items(), key=lambda kv: -kv[1])), total_chars


def build_corpus(out_dir: Path, summary_path: Path, seed: int = 1890) -> dict[str, Any]:
    tool_schema = asyncio.run(extract_mcp_lookup_tool_schema())
    tools_json = json.dumps([tool_schema], ensure_ascii=False)

    graph_dir = REPO_ROOT / "data" / "lexicon_graph"
    lex_dir = REPO_ROOT / "data" / "lexgym_tasks"
    pack_dir = REPO_ROOT / "data" / "full_pipeline_pack"
    env_data_dir = ENV_PKG_ROOT / "dakota1890_full_pipeline" / "data"

    dakota_entries = load_jsonl(graph_dir / "dakota_entries.jsonl")
    english_entries = load_jsonl(graph_dir / "english_entries.jsonl")

    with gzip.open(env_data_dir / "lookup_index_train.json.gz", "rt", encoding="utf-8") as h:
        train_lookup_dict = json.load(h)
    with gzip.open(env_data_dir / "lookup_index_full.json.gz", "rt", encoding="utf-8") as h:
        full_lookup_dict = json.load(h)

    mem_train = MemIndex(train_lookup_dict)
    mem_full = MemIndex(full_lookup_dict)

    # Map every Dakota headword, entry_id, and inflected form to its 3-way split.
    owners: dict[str, set[str]] = collections.defaultdict(set)
    entry_split: dict[str, str] = {}
    entry_by_id: dict[str, dict[str, Any]] = {}
    families_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    by_plain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in dakota_entries:
        sp = split_of_family(e["split"], e.get("family"))
        entry_split[e["entry_id"]] = sp
        entry_by_id[e["entry_id"]] = e
        if e.get("family"):
            families_by_split[sp].add(e["family"])
        pl = (e.get("plain") or "").strip()
        if pl:
            by_plain[pl].append(e)
            owners[plain(pl)].add(sp)
        for fm in e.get("inflected_forms") or []:
            if plain(fm):
                owners[plain(fm)].add(sp)

    english_by_id: dict[str, dict[str, Any]] = {e["entry_id"]: e for e in english_entries}

    # Strict Dakota-lexeme blocklists:
    # - `non_train_surface`: any Dakota form (>=3 chars) owned by val or test (even if homographic with train)
    # - `exclusive_heldout_surface`: any Dakota form (>=4 chars) owned exclusively by val or test
    non_train_surface = {w for w, sps in owners.items() if sps != {"train"} and len(w) >= 3}
    exclusive_heldout_surface = {
        w for w, sps in owners.items() if "train" not in sps and len(w) >= 4
    }

    def entry_is_pure_train(eid: str) -> bool:
        e = entry_by_id.get(eid)
        if not e or entry_split.get(eid) != "train":
            return False
        forms = [e.get("plain") or ""] + list(e.get("inflected_forms") or []) + list(e.get("derived_from") or [])
        return not any(plain(f) in non_train_surface for f in forms if plain(f))

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    train_dakota_targets: set[str] = set()

    # 1. LexGym single-turn closed-book SFT (`sft_train.jsonl`, partitioned strictly between train and val)
    for r in load_jsonl(lex_dir / "sft_train.jsonl"):
        eid = r["id"].split(":", 1)[-1]
        t_type = r["task"]
        msgs = r["messages"]
        user_txt = msgs[1]["content"]
        asst_txt = msgs[2]["content"]
        if t_type == "en_to_dak":
            en_e = english_by_id.get(eid)
            ans_span = asst_txt.split("ANSWER:", 1)[-1].strip()
            all_forms = [ans_span] + (list(en_e.get("dakota_forms") or []) if en_e else [])
            if any(plain(f) in non_train_surface for f in all_forms if plain(f)):
                continue
            sp = "train"
            train_dakota_targets.add(plain(ans_span))
        else:
            sp = entry_split.get(eid, "")
            if sp not in ("train", "val"):
                continue
            if sp == "train" and not entry_is_pure_train(eid):
                continue
            if sp == "train" and eid in entry_by_id:
                train_dakota_targets.add(plain(entry_by_id[eid].get("plain") or ""))
        if sp == "val" and t_type in ("gloss", "en_to_dak"):
            continue
        row_obj = make_single_turn_row(
            system=CLOSED_BOOK_SYSTEM_PROMPT,
            user=user_txt,
            assistant=asst_txt,
            source=f"lexgym_closed_book_{t_type}",
            task=t_type,
            split=sp,
        )
        if sp == "train":
            train_rows.append(row_obj)
        elif sp == "val":
            val_rows.append(row_obj)

    # 2. Book-grounded synthetic curriculum (`data/full_pipeline_pack/`):
    #    - All 14,122 `grammar_train.jsonl` `place` (`wa/ya/ma/ni`) items in `ANSWER: <target>` format
    #    - Up to 2 varied-clue prompts per (entry_id, task_type) from `train.jsonl`
    #    - All `dev.jsonl` (`val`) structural & grammar items for `validation.parquet`
    for r in load_jsonl(pack_dir / "grammar_train.jsonl"):
        info = r["info"]
        if not entry_is_pure_train(info["entry_id"]) or plain(r["answer"]) in non_train_surface:
            continue
        train_dakota_targets.add(plain(r["answer"]))
        train_rows.append(
            make_single_turn_row(
                system=CLOSED_BOOK_SYSTEM_PROMPT,
                user=r["prompt"],
                assistant=f"ANSWER: {r['answer']}",
                source="riggs_grammar_48_55_place",
                task="place",
                split="train",
            )
        )

    varied_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for r in load_jsonl(pack_dir / "train.jsonl"):
        info = r["info"]
        t_type = info["task_type"]
        if t_type == "place":
            continue
        eid = info["entry_id"]
        key = (eid, t_type)
        if varied_counts[key] >= 2 or not entry_is_pure_train(eid):
            continue
        if t_type in ("syllabify", "root", "en_to_dak") and plain(r["answer"]) in non_train_surface:
            continue
        varied_counts[key] += 1
        if t_type in ("syllabify", "root", "en_to_dak"):
            train_dakota_targets.add(plain(r["answer"]))
        train_rows.append(
            make_single_turn_row(
                system=CLOSED_BOOK_SYSTEM_PROMPT,
                user=r["prompt"],
                assistant=f"ANSWER: {r['answer']}",
                source=f"synthetic_varied_{t_type}",
                task=t_type,
                split="train",
            )
        )

    for r in load_jsonl(pack_dir / "dev.jsonl"):
        t_type = r["info"]["task_type"]
        val_rows.append(
            make_single_turn_row(
                system=CLOSED_BOOK_SYSTEM_PROMPT,
                user=r["prompt"],
                assistant=f"ANSWER: {r['answer']}",
                source=f"val_synthetic_{t_type}",
                task=t_type,
                split="val",
            )
        )

    # 3. Genuine Multi-Turn Dictionary Lookup Trajectories (NEVER flattened into single-turn!)
    rng = random.Random(seed)
    rl_lookup_tasks = [r for r in load_jsonl(lex_dir / "rl_train.jsonl") if r["task"].startswith("lookup")]
    rng.shuffle(rl_lookup_tasks)

    native_1hop = 0
    native_2hop = 0
    legacy_1hop = 0
    legacy_2hop = 0
    val_native_lookup = 0

    for r in rl_lookup_tasks:
        info = r.get("info") or {}
        sp = split_of_family(r["split"], info.get("family"))
        m = WORD_RE.search(r["prompt"])
        target_plain = info.get("target_plain") or ""
        if not m or not target_plain:
            continue
        first_word = plain(m.group(1)).strip(" .")
        hops = [first_word] if r["task"] == "lookup_gloss" else [first_word, target_plain]

        if sp == "train":
            if not entry_is_pure_train(info.get("entry_id", "")) or any(h in non_train_surface for h in hops):
                continue
            if r["task"] == "lookup_gloss" and native_1hop < 8500:
                row_obj = build_native_tool_row(
                    prompt=r["prompt"],
                    answer=r["answer"],
                    accepted=r["accepted"],
                    task_type="lookup_gloss",
                    hops=hops,
                    target_plain=target_plain,
                    index=mem_train,
                    tools_json=tools_json,
                    source="mcp_tool_lookup_gloss",
                    split="train",
                )
                if row_obj:
                    train_dakota_targets.update(hops)
                    train_rows.append(row_obj)
                    native_1hop += 1
                    if legacy_1hop < 1800:
                        leg = build_legacy_text_lookup_rows(
                            prompt=r["prompt"],
                            answer=r["answer"],
                            accepted=r["accepted"],
                            task_type="lookup_gloss",
                            hops=hops,
                            target_plain=target_plain,
                            index=mem_train,
                            source="legacy_text_lookup_gloss",
                            split="train",
                        )
                        train_rows.extend(leg)
                        legacy_1hop += len(leg)
            elif r["task"] == "lookup_root_gloss":
                row_obj = build_native_tool_row(
                    prompt=r["prompt"],
                    answer=r["answer"],
                    accepted=r["accepted"],
                    task_type="lookup_root_gloss",
                    hops=hops,
                    target_plain=target_plain,
                    index=mem_train,
                    tools_json=tools_json,
                    source="mcp_tool_lookup_root_gloss",
                    split="train",
                )
                if row_obj:
                    train_dakota_targets.update(hops)
                    train_rows.append(row_obj)
                    native_2hop += 1
                    if legacy_2hop < 600:
                        leg = build_legacy_text_lookup_rows(
                            prompt=r["prompt"],
                            answer=r["answer"],
                            accepted=r["accepted"],
                            task_type="lookup_root_gloss",
                            hops=hops,
                            target_plain=target_plain,
                            index=mem_train,
                            source="legacy_text_lookup_root_gloss",
                            split="train",
                        )
                        train_rows.extend(leg)
                        legacy_2hop += len(leg)
        elif sp == "val" and val_native_lookup < 500:
            row_obj = build_native_tool_row(
                prompt=r["prompt"],
                answer=r["answer"],
                accepted=r["accepted"],
                task_type=r["task"],
                hops=hops,
                target_plain=target_plain,
                index=mem_full,
                tools_json=tools_json,
                source=f"val_mcp_tool_{r['task']}",
                split="val",
            )
            if row_obj:
                val_rows.append(row_obj)
                val_native_lookup += 1

    # Varied-phrasing MCP tool trajectories from `data/full_pipeline_pack/tools.jsonl` (1 per entry/skill)
    seen_pack_tools: set[tuple[str, str]] = set()
    for r in load_jsonl(pack_dir / "tools.jsonl"):
        info = r["info"]
        t_type = info["task_type"]
        key = (info["entry_id"], t_type)
        if key in seen_pack_tools or not entry_is_pure_train(info["entry_id"]):
            continue
        hops = [plain(h) for h in info["path"]]
        if not hops or any(h in non_train_surface for h in hops):
            continue
        row_obj = build_native_tool_row(
            prompt=r["prompt"],
            answer=r["answer"],
            accepted=[r["answer"]],
            task_type=t_type,
            hops=hops,
            target_plain=hops[-1],
            index=mem_train,
            tools_json=tools_json,
            source=f"mcp_tool_varied_{t_type}",
            split="train",
        )
        if row_obj:
            seen_pack_tools.add(key)
            train_dakota_targets.update(hops)
            train_rows.append(row_obj)

    # 4. Rich Riggs (1890) Dictionary Cards, Grammar Rules, and Interlinear Texts (strictly split-filtered!)
    for pl, entries in sorted(by_plain.items()):
        entry_splits = {split_of_family(e["split"], e.get("family")) for e in entries}
        if len(entry_splits) != 1:
            continue
        sp = next(iter(entry_splits))
        if sp == "test":
            continue
        card_lines = []
        card_dakota_forms = [pl]
        for e in entries:
            hw = e.get("headword") or e.get("headword_raw") or pl
            pos = f" ({e['pos']})" if e.get("pos") else ""
            pg = f" [Riggs 1890, p. {e['page']}]" if e.get("page") else ""
            gloss = (e.get("gloss") or "").strip()
            gloss2 = (e.get("gloss_secondary") or "").strip()
            line = f"{hw}{pos}: {gloss}" if gloss else f"{hw}{pos}"
            if gloss2:
                line += f" Also: {gloss2}"
            forms = e.get("inflected_forms") or []
            if forms:
                card_dakota_forms.extend(forms)
                line += f" | Inflected forms: {', '.join(forms)}"
            deriv = e.get("derived_from") or []
            if deriv:
                card_dakota_forms.extend(deriv)
                line += f" | Derived from: {', '.join(deriv)}"
            see = e.get("see_also") or []
            if see:
                card_dakota_forms.extend(see)
            notes = (e.get("notes") or "").strip()
            if notes:
                line += f" | Notes: {notes}"
            card_lines.append(line + pg)
        full_card = "\n".join(card_lines)
        if sp == "train":
            if any(plain(f) in non_train_surface for f in card_dakota_forms if plain(f)):
                continue
            train_dakota_targets.update(plain(f) for f in card_dakota_forms if plain(f))
            train_rows.append(
                make_single_turn_row(
                    system=SCHOLAR_SYSTEM_PROMPT,
                    user=f"Give the complete Riggs 1890 Dakota dictionary entry for '{pl}'.",
                    assistant=full_card,
                    source="riggs1890_dakota_full_card",
                    task="dictionary_card",
                    split="train",
                )
            )
        elif sp == "val":
            val_rows.append(
                make_single_turn_row(
                    system=SCHOLAR_SYSTEM_PROMPT,
                    user=f"Give the complete Riggs 1890 Dakota dictionary entry for '{pl}'.",
                    assistant=full_card,
                    source="val_riggs1890_dakota_full_card",
                    task="dictionary_card",
                    split="val",
                )
            )

    for e in english_entries:
        if e.get("split") != "train":
            continue
        ew = (e.get("english") or e.get("headword_raw") or "").strip()
        forms = e.get("dakota_forms") or []
        if not ew or not forms:
            continue
        if any(plain(f) in non_train_surface for f in forms):
            continue
        train_dakota_targets.update(plain(f) for f in forms if plain(f))
        pos = f" ({e['pos']})" if e.get("pos") else ""
        pg = f" [Riggs 1890, p. {e['page']}]" if e.get("page") else ""
        train_rows.append(
            make_single_turn_row(
                system=SCHOLAR_SYSTEM_PROMPT,
                user=f"How do you say the English word '{ew}'{pos} in Dakota according to Riggs 1890?",
                assistant=f"{', '.join(forms)}{pg}",
                source="riggs1890_english_card",
                task="english_card",
                split="train",
            )
        )

    rules_path = REPO_ROOT / "data" / "rl_training_rules" / "all_rl_rules.json"
    if rules_path.is_file():
        rules_data = json.loads(rules_path.read_text(encoding="utf-8"))
        for r in rules_data.get("rules", []):
            rtype = r.get("rule_type", "grammar")
            rname = (r.get("rule_name") or "").strip()
            rdesc = (r.get("rule_description") or "").strip()
            pat = (r.get("dakota_pattern") or "").strip()
            exs = r.get("positive_examples") or r.get("examples") or []
            if not rname and not rdesc:
                continue
            body_parts = []
            dakota_spans_to_scan = [pat]
            if rdesc:
                body_parts.append(rdesc)
            if pat:
                body_parts.append(f"Pattern: {pat}")
            if exs:
                ex_strs = []
                for ex in exs[:8]:
                    if isinstance(ex, dict):
                        dk = ex.get("dakota") or ex.get("example") or ex.get("form") or ""
                        en = ex.get("english") or ex.get("gloss") or ex.get("translation") or ""
                        dakota_spans_to_scan.append(str(dk))
                        ex_strs.append(f"{dk} ({en})" if en else str(dk))
                    else:
                        dakota_spans_to_scan.append(str(ex))
                        ex_strs.append(str(ex))
                if ex_strs:
                    body_parts.append("Examples: " + "; ".join(ex_strs))
            q_txt = f"Explain this Dakota {rtype} rule from Riggs' 1890 Grammar: {rname or pat}"
            a_txt = "\n".join(body_parts)
            if not a_txt.strip() or contains_heldout_surface(" ".join(dakota_spans_to_scan), exclusive_heldout_surface):
                continue
            train_rows.append(
                make_single_turn_row(
                    system=SCHOLAR_SYSTEM_PROMPT,
                    user=q_txt,
                    assistant=a_txt,
                    source="riggs1890_grammar_rules",
                    task="grammar_rule",
                    split="train",
                )
            )

    seen_pages: set[int] = set()
    for fn in ("grammar_combined_1-88.json", "grammar_combined_31-92.json"):
        gp = REPO_ROOT / "data" / "grammar_extracted" / fn
        if not gp.is_file():
            continue
        gd = json.loads(gp.read_text(encoding="utf-8"))
        for pg in gd.get("pages", []):
            pnum = int(pg.get("page_number", 0) or 0)
            if pnum in seen_pages:
                continue
            seen_pages.add(pnum)
            for it in pg.get("interlinear_texts") or []:
                dk_lines = it.get("dakota_lines") or []
                en_tr = (it.get("english_translation") or "").strip()
                notes = (it.get("linguistic_notes") or "").strip()
                if dk_lines and en_tr and "heavily degraded" not in notes.lower():
                    dk_txt = " ".join(str(x).strip() for x in dk_lines if str(x).strip())
                    if len(dk_txt) >= 6 and not contains_heldout_surface(dk_txt, exclusive_heldout_surface):
                        train_rows.append(
                            make_single_turn_row(
                                system=SCHOLAR_SYSTEM_PROMPT,
                                user=f"Translate this Dakota text from Riggs' 1890 Grammar (page {pnum}) into English:\n{dk_txt}",
                                assistant=f"{en_tr}" + (f"\nNotes: {notes}" if notes else ""),
                                source="riggs1890_grammar_interlinear",
                                task="interlinear_translation",
                                split="train",
                            )
                        )

    train_dedup, train_by_source, train_chars = deduplicate_and_shuffle(train_rows, seed)
    val_dedup, val_by_source, val_chars = deduplicate_and_shuffle(val_rows, seed + 1)

    # Final hard assertions on train_dedup:
    # 1. Zero flattened single-turn `lookup_*` rows without tool_calls or LOOKUP: turns.
    for row in train_dedup:
        if row["task"].startswith("lookup"):
            assert len(row["messages"]) >= 5, f"Flattened lookup row detected in {row['source']}"
    # 2. Zero non-train Dakota target surface forms anywhere in train_dakota_targets.
    leaked_rows = len({w for w in train_dakota_targets if len(w) >= 3} & non_train_surface)
    assert leaked_rows == 0, f"Detected {leaked_rows} leaked non-train Dakota forms in train targets"

    schema = parquet_arrow_schema()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_pq = out_dir / "train.parquet"
    val_pq = out_dir / "validation.parquet"

    pq.write_table(pa.Table.from_pylist(train_dedup, schema=schema), train_pq, compression="zstd")
    pq.write_table(pa.Table.from_pylist(val_dedup, schema=schema), val_pq, compression="zstd")

    summary = {
        "families": {sp: len(families_by_split[sp]) for sp in ("train", "val", "test")},
        "family_overlap_checks": {
            "train_val": len(families_by_split["train"] & families_by_split["val"]),
            "train_test": len(families_by_split["train"] & families_by_split["test"]),
            "val_test": len(families_by_split["val"] & families_by_split["test"]),
            "exclusive_heldout_surface_leaks_in_train": leaked_rows,
        },
        "lookup_tool_schema": tool_schema,
        "train": {
            "raw_rows": len(train_rows),
            "dedup_rows": len(train_dedup),
            "approx_tokens": train_chars // 4,
            "parquet_bytes": train_pq.stat().st_size,
            "sha256": hashlib.sha256(train_pq.read_bytes()).hexdigest(),
            "by_source": train_by_source,
        },
        "validation": {
            "raw_rows": len(val_rows),
            "dedup_rows": len(val_dedup),
            "approx_tokens": val_chars // 4,
            "parquet_bytes": val_pq.stat().st_size,
            "sha256": hashlib.sha256(val_pq.read_bytes()).hexdigest(),
            "by_source": val_by_source,
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "prime_full_pipeline")
    ap.add_argument(
        "--summary",
        type=Path,
        default=REPO_ROOT / "experiments" / "prime_full_pipeline" / "corpus_summary.json",
    )
    ap.add_argument("--seed", type=int, default=1890)
    args = ap.parse_args()
    summary = build_corpus(args.out_dir, args.summary, args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
