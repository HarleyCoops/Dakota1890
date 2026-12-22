"""Shared language-agnostic compiler contract and pipeline runner.

Zero language-name branches belong in this module. All edition boundaries,
orthography, POS conventions, prompts, morphology/accepted forms, grouping,
and task availability live inside each `LanguagePack` implementation under
`lexgym/packs/`.

Shared pipeline stages:
  validate -> ingest -> cite -> group -> split -> generate -> verify -> evaluate -> export
"""
from __future__ import annotations

import collections
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .policy import EvidenceAxis, EvidenceRecord, PolicyEngine, PolicySet
from .source_manifest import PreflightResult, preflight_extracted_dir


@dataclass(frozen=True)
class PackCapabilities:
    pack_id: str
    edition: str
    source_directions: tuple[str, ...]
    supported_tasks: tuple[str, ...]
    unsupported_tasks: dict[str, dict[str, str]]
    reviewer_roles: tuple[str, ...]
    default_access_policy: str


@dataclass
class LexicalUnit:
    """Immutable cited knowledge unit preserving raw transcription distinct from normalization."""

    unit_id: str
    source_id: str
    section_id: str
    direction: str
    page_id: int
    source_image: str | None
    raw_headword: str
    normalized_headword: str | None
    plain_key: str
    gloss: str | None
    pos: str | None
    variety: str | None = None
    uncertain: bool = False
    variants: list[str] = field(default_factory=list)
    derived_from: list[str] = field(default_factory=list)
    inflected_forms: list[str] = field(default_factory=list)
    evidence: EvidenceRecord = field(
        default_factory=lambda: EvidenceRecord(axis=EvidenceAxis.ATTESTED)
    )
    family: str = ""
    split: str = "train"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "source_id": self.source_id,
            "section_id": self.section_id,
            "direction": self.direction,
            "page_id": self.page_id,
            "source_image": self.source_image,
            "raw_headword": self.raw_headword,
            "normalized_headword": self.normalized_headword,
            "plain_key": self.plain_key,
            "gloss": self.gloss,
            "pos": self.pos,
            "variety": self.variety,
            "uncertain": self.uncertain,
            "variants": self.variants,
            "derived_from": self.derived_from,
            "inflected_forms": self.inflected_forms,
            "evidence": self.evidence.to_dict(),
            "family": self.family,
            "split": self.split,
            "extra": self.extra,
        }


@runtime_checkable
class LanguagePack(Protocol):
    def capabilities(self) -> PackCapabilities: ...

    def ingest_pages(self, preflight: PreflightResult) -> tuple[list[LexicalUnit], dict[str, Any]]: ...

    def group_families(self, units: list[LexicalUnit]) -> None: ...

    def generate_tasks(self, units: list[LexicalUnit], *, seed: int = 42) -> list[dict[str, Any]]: ...

    def score_task(self, task: dict[str, Any], completion: str) -> tuple[float, dict[str, float]]: ...


def assign_splits(units: list[LexicalUnit], heldout_buckets: int = 10) -> None:
    """Deterministic family-level train/heldout split before any task or variant generation."""
    for u in units:
        fam = u.family or u.plain_key or u.unit_id
        u.family = fam
        bucket = int(hashlib.sha256(fam.encode("utf-8")).hexdigest(), 16) % heldout_buckets
        u.split = "heldout" if bucket == 0 else "train"


def run_shared_pipeline(
    *,
    pack: LanguagePack,
    extracted_dir: Path,
    manifest_path: Path,
    out_dir: Path,
    policy_path: Path | None = None,
    seed: int = 42,
    purpose: str = "ci_verification",
    recipient: str = "local_operator",
) -> dict[str, Any]:
    """Run all shared compiler stages via the LanguagePack interface."""
    caps = pack.capabilities()
    # Stage 1: Validate manifest (and optional policy)
    preflight = preflight_extracted_dir(extracted_dir, manifest_path)
    policy_engine = PolicyEngine(PolicySet.from_file(policy_path)) if policy_path else None

    # Stage 2 & 3: Ingest & Cite
    units, ingest_extra = pack.ingest_pages(preflight)

    # Filter restricted records before downstream indexing/task generation if policy is supplied
    excluded_by_policy = 0
    if policy_engine is not None:
        kept_units: list[LexicalUnit] = []
        for u in units:
            dec = policy_engine.check(
                action="evaluation",
                source_id=u.source_id,
                record_id=u.unit_id,
                purpose=purpose,
                recipient=recipient,
            )
            if dec.allowed:
                kept_units.append(u)
            else:
                excluded_by_policy += 1
        units = kept_units

    # Stage 4 & 5: Group & Split BEFORE generating tasks or paraphrases
    pack.group_families(units)
    assign_splits(units)

    # Stage 6: Generate tasks
    tasks = pack.generate_tasks(units, seed=seed)

    # Stage 7 & 8: Verify & Evaluate gold sanity
    verified_gold = 0
    gold_failures = 0
    for t in tasks:
        reward, _ = pack.score_task(t, f"ANSWER: {t['answer']}")
        if reward >= 0.99:
            verified_gold += 1
        else:
            gold_failures += 1

    # Stage 9: Export
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "lexical_units.jsonl").open("w", encoding="utf-8", newline="\n") as h:
        for u in units:
            h.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")
    with (out_dir / "tasks.jsonl").open("w", encoding="utf-8", newline="\n") as h:
        for t in tasks:
            h.write(json.dumps(t, ensure_ascii=False) + "\n")

    task_counts = dict(sorted(collections.Counter(t["task"] for t in tasks).items()))
    summary = {
        "status": "PASS" if gold_failures == 0 else "FAIL",
        "pack_id": caps.pack_id,
        "edition": caps.edition,
        "source_directions": list(caps.source_directions),
        "units_count": len(units),
        "excluded_by_policy": excluded_by_policy,
        "tasks_count": len(tasks),
        "verified_gold": verified_gold,
        "gold_failures": gold_failures,
        "supported_task_counts": task_counts,
        "unsupported_tasks": caps.unsupported_tasks,
        "extra": ingest_extra,
    }
    (out_dir / "pipeline_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return summary
