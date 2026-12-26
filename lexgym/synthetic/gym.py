"""Opt-in loaders for the two existing Prime environments, using only the pack."""

import json
from pathlib import Path

import dakota1890
import verifiers as vf
from datasets import Dataset
from riggs1890_lexgym import environment as lex

from .teacher import ROOT
from .build import SINGLE_PROMPT, TOOL_PROMPT


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def grammar_environment(pack=ROOT / "pack", **kwargs):
    pack = Path(pack)
    return dakota1890.load_environment(
        dataset_path=pack / "grammar_train.jsonl",
        eval_path=pack / "grammar_dev.jsonl",
        system_prompt=SINGLE_PROMPT,
        **kwargs,
    )


class TrainIndex(lex.LexiconIndex):
    def __init__(self, path):
        self.entries = json.loads(path.read_text())
        self._loose = {}


class ToolEnvironment(lex.LexgymEnv):
    async def env_response(self, messages, state, **kwargs):
        response = await super().env_response(messages, state, **kwargs)
        call = lex._lookup_call(lex._last_assistant(messages))
        state.setdefault("read_path", []).append(call)
        return response


def tool_reward(completion, answer, info, state):
    if state.get("read_path", []) != list(info["path"]):
        return 0.0
    if lex._last_assistant(completion).strip() != "ANSWER: " + answer:
        return 0.0
    return lex.lexgym_reward(completion, answer, info, state)


def tool_task(r):
    info = r["info"]
    row = lex._row(
        dict(
            task=info["task_type"],
            prompt=r["prompt"],
            answer=r["answer"],
            id=r["task_id"],
            split="train",
            accepted=[r["answer"]],
            info=dict(info, page=info["source_pages"][0], target_plain=info["path"][-1]),
        )
    )
    row["prompt"][0]["content"] = TOOL_PROMPT
    row["info"]["path"] = info["path"]
    return row


def tool_environment(pack=ROOT / "pack", **kwargs):
    pack = Path(pack)
    return ToolEnvironment(
        index=TrainIndex(pack / "lookup_index_train.json"),
        dataset=Dataset.from_list([tool_task(r) for r in rows(pack / "tools.jsonl")]),
        rubric=vf.Rubric(funcs=[tool_reward]),
        **kwargs,
    )
