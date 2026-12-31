"""Native verifiers.v1 single-Taskset environment for the Dakota 1890 full pipeline."""
from __future__ import annotations

import gzip
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, model_validator
import verifiers.v1 as vf

from .orthography import is_suspect
from .scoring import extract_answer, score
from .toolset import (
    DakotaLookupState,
    RiggsLookupToolset,
    RiggsLookupToolsetConfig,
)

DATA_DIR = Path(__file__).resolve().parent / "data"

CLOSED_BOOK_SYSTEM_PROMPT = (
    "You answer from Stephen R. Riggs, A Dakota-English Dictionary (1890) and Dakota Grammar (1890). "
    "Use the exact spelling of that book. Give only the answer on one line, starting with 'ANSWER:'."
)

TOOL_LOOKUP_SYSTEM_PROMPT = (
    "You answer from Stephen R. Riggs, A Dakota-English Dictionary (1890). "
    "Always call the lookup_entry tool to read the dictionary entry before answering "
    "(and for derived words, also call lookup_entry on the root word listed in 'derived from'). "
    "You have up to {budget} lookups. Once you have read the target entry, reply with one line starting with 'ANSWER:'."
)


def _normalize_split(split: str) -> str:
    return "val" if split == "dev" else split


class Dakota1890TaskData(vf.TaskData):
    task_type: str
    split: str
    answer: str
    accepted: list[str]
    entry_id: str = ""
    family: str = ""
    page: int = 0
    target_plain: str = ""
    gold_hops: list[str] = Field(default_factory=list)
    rule_id: str = ""
    stem: str = ""
    insert_affix: str = ""
    verification_pattern: str = ""


class Dakota1890TaskConfig(vf.TaskConfig):
    enable_lookup_tool: bool = False
    max_lookups: int = 3
    scoring_arm: Literal["morph_verified", "gated", "baseline"] = "morph_verified"


class Dakota1890Task(vf.Task[Dakota1890TaskData, DakotaLookupState, Dakota1890TaskConfig]):
    NEEDS_CONTAINER: ClassVar[bool] = False

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        trace.state.split = self.data.split
        trace.state.target_plain = self.data.target_plain
        trace.state.max_lookups = self.config.max_lookups
        trace.state.lookups_used = 0
        trace.state.target_seen = False
        trace.state.visited_keys = []

    def _task_dict(self, arm: str | None = None) -> dict:
        return {
            "task": self.data.task_type,
            "prompt": self.data.prompt_text,
            "answer": self.data.answer,
            "accepted": list(self.data.accepted),
            "arm": arm or self.config.scoring_arm,
            "info": {
                "entry_id": self.data.entry_id,
                "family": self.data.family,
                "page": self.data.page,
                "target_plain": self.data.target_plain,
                "rule_id": self.data.rule_id,
                "stem": self.data.stem,
                "insert": self.data.insert_affix,
                "verification_pattern": self.data.verification_pattern,
            },
        }

    def _trace_failed_or_mismatched(self, trace: vf.Trace) -> bool:
        # Note: during live Rollout.close(), `trace.stop("agent_completed")` sets
        # `trace.is_completed = True` BEFORE `Task.score(trace)`, while `trace.ok` is
        # only stamped in the `finally:` block AFTER `Task.score(trace)`. Check the
        # true failure flags (`errors`, `is_truncated`, `is_dropped`, `is_timeout`).
        if trace.errors or trace.is_truncated or trace.is_dropped or trace.is_timeout:
            return True
        if trace.state.split and trace.state.split != self.data.split:
            return True
        return False

    def _score_for_arm(self, trace: vf.Trace, arm: str) -> tuple[float, float, dict[str, float]]:
        """Return `(gated_reward, ungated_raw_reward, ledger)` under `arm`."""
        is_lookup = self.config.enable_lookup_tool or self.data.task_type.startswith("lookup")
        if self._trace_failed_or_mismatched(trace):
            return 0.0, 0.0, {}
        reply = trace.last_reply
        raw_reward, ledger = score(self._task_dict(arm=arm), reply)
        if is_lookup and not trace.state.target_seen:
            return 0.0, float(raw_reward), ledger
        return float(raw_reward), float(raw_reward), ledger

    def _evaluate(self, trace: vf.Trace) -> dict[str, float]:
        t_type = self.data.task_type
        is_lookup = self.config.enable_lookup_tool or t_type.startswith("lookup")
        visited = list(trace.state.visited_keys or [])
        budget = trace.state.max_lookups if trace.state.max_lookups > 0 else self.config.max_lookups

        reply = "" if self._trace_failed_or_mismatched(trace) else trace.last_reply
        span, _ = extract_answer(reply)
        # Suspect orthography check applies strictly to Dakota-output tasks (not English glosses/POS).
        dakota_output_task = t_type in ("syllabify", "inflect", "root", "en_to_dak", "place")
        suspect = float(bool(span) and dakota_output_task and is_suspect(span))

        gated_reward, ungated_raw, ledger = self._score_for_arm(trace, self.config.scoring_arm)
        counterfactual_gated = self._score_for_arm(trace, "gated")[0]
        counterfactual_baseline = self._score_for_arm(trace, "baseline")[0]
        exact_val = float(ledger.get("exact", 0.0)) if (not is_lookup or trace.state.target_seen) else 0.0
        if self._trace_failed_or_mismatched(trace):
            exact_val = 0.0

        metrics: dict[str, float] = {
            "reward": gated_reward,
            "reward_gated_arm": counterfactual_gated,
            "reward_baseline_arm": counterfactual_baseline,
            "ungated_raw_score": ungated_raw,
            "exact_match": exact_val,
            f"exact_{t_type}": exact_val,
            "parse_ok": float(ledger.get("parse_ok", 0.0)),
            "answer_len": float(ledger.get("answer_len", float(len(span)))),
            "length_mult": float(ledger.get("length_mult", 1.0)),
            "suspect_orthography": suspect,
            "morph_licensed": float(ledger.get("morph_licensed", 0.0)),
            "lookups_used": float(trace.state.lookups_used),
            "target_entry_seen": float(trace.state.target_seen),
            "first_hop_hit": float(len(visited) >= 1),
            "two_hop_complete": float(len(set(visited)) >= 2),
            "budget_exhausted": float(is_lookup and trace.state.lookups_used >= budget and not trace.state.target_seen),
            "ungrounded_guess": float(
                is_lookup
                and not self._trace_failed_or_mismatched(trace)
                and not trace.state.target_seen
                and bool(reply.strip())
            ),
        }

        # Emit task-specific sub-ledger keys ONLY on matching task types so prime-rl aggregates
        # undiluted conditional skill diagnostics.
        if t_type == "syllabify":
            metrics["letters_ok"] = float(ledger.get("letters_ok", 0.0))
            metrics["boundary_f1"] = float(ledger.get("boundary_f1", 0.0))
            metrics["stress_ok"] = float(ledger.get("stress_ok", 0.0))
        elif t_type == "inflect":
            metrics["set_f1"] = float(ledger.get("set_f1", 0.0))
            metrics["loose_f1"] = float(ledger.get("loose_f1", 0.0))
            metrics["morph_rejected"] = float(ledger.get("morph_rejected", 0.0))
        elif t_type == "root":
            metrics["set_f1"] = float(ledger.get("set_f1", 0.0))
            metrics["loose_f1"] = float(ledger.get("loose_f1", 0.0))
        elif t_type == "en_to_dak":
            metrics["loose_match"] = float(ledger.get("loose_match", 0.0))
            metrics["char_dice"] = float(ledger.get("char_dice", 0.0))
        elif t_type == "place":
            metrics["loose_match"] = float(ledger.get("loose_match", 0.0))
            metrics["place_struct_licensed"] = float(ledger.get("morph_licensed", 0.0))
        elif t_type in ("gloss", "lookup_gloss", "lookup_root_gloss"):
            metrics["token_f1"] = float(ledger.get("token_f1", 0.0))
            if t_type == "lookup_root_gloss":
                metrics["root_hop_target_seen"] = float(trace.state.target_seen)

        return metrics

    @vf.reward
    async def dakota_reward(self, trace: vf.Trace) -> float:
        return self._evaluate(trace)["reward"]

    @vf.reward(weight=0.0)
    async def reward_gated(self, trace: vf.Trace) -> float:
        return self._score_for_arm(trace, "gated")[0]

    @vf.reward(weight=0.0)
    async def reward_baseline(self, trace: vf.Trace) -> float:
        return self._score_for_arm(trace, "baseline")[0]

    @vf.metric
    async def dakota_metrics(self, trace: vf.Trace) -> dict[str, float]:
        ev = self._evaluate(trace)
        return {k: v for k, v in ev.items() if k != "reward"}

    async def validate(self, runtime: vf.Runtime, trace: vf.Trace) -> bool:
        """Model-free ground-truth and anti-cheat check for `vf-validate`."""
        is_lookup = self.config.enable_lookup_tool or self.data.task_type.startswith("lookup")
        if is_lookup:
            from mcp.server.mcpserver import MCPServer

            split_lit: Literal["train", "val", "dev", "test"] = (
                "train" if self.data.split == "train" else "test"
            )
            toolset = RiggsLookupToolset(
                RiggsLookupToolsetConfig(split=split_lit, max_lookups=self.config.max_lookups)
            )
            server = MCPServer("dakota1890_validate")
            toolset.register(server)
            required = {t.name: t.input_schema.get("required") for t in await server.list_tools()}
            if required != {"lookup_entry": ["word"]}:
                return False

            # 1. Verify anti-cheat gate rejects gold text when lookup_entry was not called.
            trace.root_reply = f"ANSWER: {self.data.answer}"
            trace.rewards, trace.metrics = {}, {}
            await self.score(trace)
            if trace.reward != 0.0:
                return False
            if trace.metrics.get("ungated_raw_score") != 1.0 or trace.metrics.get("ungrounded_guess") != 1.0:
                return False

            # 2. Replay gold lookup path under live Rollout.close() pre-ok state (`trace.stop("agent_completed")`).
            toolset._inert_state.split = trace.state.split
            toolset._inert_state.target_plain = trace.state.target_plain
            toolset._inert_state.max_lookups = trace.state.max_lookups
            for hop in self.data.gold_hops:
                obs = toolset.lookup_entry(hop)
                if not obs.startswith("ENTRY: "):
                    return False
            trace.state = toolset._inert_state
            trace.stop("agent_completed")
            trace.root_reply = f"ANSWER: {self.data.answer}"
            trace.rewards, trace.metrics = {}, {}
            await self.score(trace)
            return trace.reward == 1.0 and trace.metrics.get(f"exact_{self.data.task_type}") == 1.0

        # Closed-book / grammar / recall check: empty reply -> 0.0, gold reply under pre-ok stop -> 1.0.
        trace.stop("agent_completed")
        trace.root_reply = ""
        trace.rewards, trace.metrics = {}, {}
        await self.score(trace)
        if trace.reward != 0.0:
            return False

        trace.root_reply = f"ANSWER: {self.data.answer}"
        trace.rewards, trace.metrics = {}, {}
        await self.score(trace)
        return trace.reward == 1.0 and trace.metrics.get(f"exact_{self.data.task_type}") == 1.0


class Dakota1890FullConfig(vf.TasksetConfig):
    mode: Literal["closed_book", "tool_lookup", "recall", "grammar"] = "closed_book"
    split: Literal["train", "val", "dev", "test"] = "test"
    scoring_arm: Literal["morph_verified", "gated", "baseline"] = "morph_verified"
    max_lookups: int = 3
    max_tasks: int | None = None
    shuffle_seed: int = 42
    task: Dakota1890TaskConfig = Field(default_factory=Dakota1890TaskConfig)

    @model_validator(mode="after")
    def _sync_task_config(self) -> Dakota1890FullConfig:
        self.task = self.task.model_copy(
            update={
                "enable_lookup_tool": self.mode == "tool_lookup",
                "max_lookups": self.max_lookups,
                "scoring_arm": self.scoring_arm,
            }
        )
        return self


class Dakota1890FullTaskset(vf.Taskset[Dakota1890Task, Dakota1890FullConfig]):
    @classmethod
    def toolsets(cls, config: Dakota1890FullConfig) -> list[vf.Toolset]:
        if config.mode == "tool_lookup":
            return [
                RiggsLookupToolset(
                    RiggsLookupToolsetConfig(
                        split=config.split,
                        max_lookups=config.max_lookups,
                    )
                )
            ]
        return []

    def _archive_path(self) -> Path:
        norm = _normalize_split(self.config.split)
        if self.config.mode == "recall":
            return DATA_DIR / "recall_test.jsonl.gz"
        return DATA_DIR / f"{self.config.mode}_{norm}.jsonl.gz"

    def load(self) -> Iterable[Dakota1890Task]:
        archive = self._archive_path()
        if not archive.is_file():
            raise FileNotFoundError(
                f"Missing task archive {archive.name} for mode={self.config.mode!r}, split={self.config.split!r}"
            )
        is_lookup = self.config.mode == "tool_lookup"
        default_sys = (
            TOOL_LOOKUP_SYSTEM_PROMPT.format(budget=self.config.max_lookups)
            if is_lookup
            else CLOSED_BOOK_SYSTEM_PROMPT
        )
        with gzip.open(archive, "rt", encoding="utf-8") as handle:
            if self.config.max_tasks is not None and self.config.max_tasks > 0:
                lines = handle.readlines()
                if len(lines) > self.config.max_tasks:
                    rng = random.Random(self.config.shuffle_seed)
                    rng.shuffle(lines)
                    lines = lines[: self.config.max_tasks]
                line_iter: Iterable[str] = lines
            else:
                line_iter = handle

            for line in line_iter:
                row = json.loads(line)
                data = Dakota1890TaskData(
                    id=row["id"],
                    name=f"{row['task_type']}:{row.get('entry_id') or row['id']}",
                    prompt=row["prompt"],
                    system_prompt=default_sys,
                    task_type=row["task_type"],
                    split=row["split"],
                    answer=row["answer"],
                    accepted=row["accepted"],
                    entry_id=row.get("entry_id", ""),
                    family=row.get("family", ""),
                    page=int(row.get("page") or 0),
                    target_plain=row.get("target_plain", ""),
                    gold_hops=row.get("gold_hops", []),
                    rule_id=row.get("rule_id", ""),
                    stem=row.get("stem", ""),
                    insert_affix=row.get("insert_affix", ""),
                    verification_pattern=row.get("verification_pattern", ""),
                )
                yield Dakota1890Task(data, self.config.task)
