"""MCP tool server for Riggs (1890) dictionary lookup with train/eval split isolation."""
from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field
import verifiers.v1 as vf

from .orthography import loose, plain

DATA_DIR = Path(__file__).resolve().parent / "data"


class LexiconArchive:
    """Read-only dictionary index behind `lookup_entry`."""

    def __init__(self, archive_name: str) -> None:
        path = DATA_DIR / archive_name
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            self.entries: dict[str, list[str]] = json.load(handle)
        self._loose: dict[str, list[str]] = {}
        for key in self.entries:
            self._loose.setdefault(loose(key), []).append(key)

    def lookup(self, word: str) -> tuple[str, str | None]:
        key = plain(word).strip(" .").replace(" ", "")
        if not key:
            return "NO ENTRY for ''. Provide a Dakota headword.", None
        if key in self.entries:
            return "ENTRY: " + " | ".join(self.entries[key]), key
        near = self._loose.get(loose(key), [])
        if near:
            return f"NO ENTRY for '{key}'. Similar spelling: {', '.join(near[:3])}", None
        return f"NO ENTRY for '{key}'.", None


@functools.cache
def get_archive(train_only: bool) -> LexiconArchive:
    name = "lookup_index_train.json.gz" if train_only else "lookup_index_full.json.gz"
    return LexiconArchive(name)


class DakotaLookupState(vf.State):
    split: str = "test"
    target_plain: str = ""
    max_lookups: int = 3
    lookups_used: int = 0
    target_seen: bool = False
    visited_keys: list[str] = Field(default_factory=list)


class RiggsLookupToolsetConfig(vf.SharedToolsetConfig):
    split: Literal["train", "val", "dev", "test"] = "test"
    max_lookups: int = 3


class RiggsLookupToolset(vf.Toolset[RiggsLookupToolsetConfig, DakotaLookupState]):
    """Shared MCP dictionary lookup server.

    `TOOL_PREFIX = None` exposes `lookup_entry` bare without a server-name prefix.
    Training rollouts (`split == 'train'`) strictly read `lookup_index_train.json.gz`,
    which excludes all held-out `val` and `test` word families.
    """

    TOOL_PREFIX: ClassVar[str | None] = None

    async def setup(self) -> None:
        get_archive(self.config.split == "train")

    def _archive_for_call(self) -> LexiconArchive:
        train_only = (self.config.split == "train") or (self.state.split == "train")
        return get_archive(train_only)

    @vf.tool
    def lookup_entry(self, word: str) -> str:
        """Look up a Dakota headword in Stephen R. Riggs, A Dakota-English Dictionary (1890)."""
        s = self.state
        budget = s.max_lookups if s.max_lookups > 0 else self.config.max_lookups
        if s.lookups_used >= budget:
            return (
                f"LOOKUP BUDGET EXHAUSTED ({budget}/{budget} used). "
                "Reply now with one line starting with 'ANSWER:'."
            )
        s.lookups_used += 1
        text, found = self._archive_for_call().lookup(word)
        if found is not None:
            s.visited_keys.append(found)
            if s.target_plain and found == s.target_plain:
                s.target_seen = True
        return text


if __name__ == "__main__":
    RiggsLookupToolset.run()
