"""Sparse multi-column comparative vocabulary pack (e.g. Tolmie & Dawson 1884).

Preserves each column's exact historical variety label, explicit uncertainty flag,
and missing cells without merging varieties or inventing reverse witnesses.
A sparse comparative pack legitimately stops at cited dictionary / retrieval
and marks unsupported generative/morphological tasks as N/A with reasons.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from lexgym.contracts import LexicalUnit, PackCapabilities
from lexgym.policy import EvidenceAxis, EvidenceRecord
from lexgym.scoring import extract_answer
from lexgym.source_manifest import PreflightResult

_STOP = set("a an the to of as or and in on for with by be is it".split())


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "").strip().lower())


def _tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return (words - _STOP) or words


def _set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if not tp:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


class ComparativeTablePack:
    """LanguagePack for sparse multi-column comparative tables (Tolmie & Dawson 1884 style)."""

    def capabilities(self) -> PackCapabilities:
        return PackCapabilities(
            pack_id="comparative_table",
            edition="Sparse Comparative Vocabulary Table (Tolmie & Dawson 1884 format)",
            source_directions=("comparative_table",),
            supported_tasks=("lookup_gloss", "gloss"),
            unsupported_tasks={
                "en_to_dak": {
                    "status": "N/A",
                    "reason": "One-way comparative wordlist has no independent reverse witness section.",
                },
                "syllabify": {
                    "status": "N/A",
                    "reason": "Comparative survey orthographies vary by collector and lack uniform syllable rules.",
                },
                "pos": {
                    "status": "N/A",
                    "reason": "Comparative wordlists omit printed part-of-speech abbreviations.",
                },
                "inflect": {
                    "status": "N/A",
                    "reason": "Comparative survey rows record isolated lexemes, not inflectional paradigms.",
                },
                "root": {
                    "status": "N/A",
                    "reason": "No printed derivation links exist in sparse comparative tables.",
                },
                "lookup_root_gloss": {
                    "status": "N/A",
                    "reason": "No printed derivation graph exists for two-hop root traversal.",
                },
            },
            reviewer_roles=("archival_transcriber", "variety_language_holder", "community_custodian"),
            default_access_policy="denied_by_default_explicit_grant_required",
        )

    def ingest_pages(self, preflight: PreflightResult) -> tuple[list[LexicalUnit], dict[str, Any]]:
        units: list[LexicalUnit] = []
        missing_cells = 0
        varieties: set[str] = set()
        for vpage in preflight.pages:
            for e in vpage.entries:
                english_gloss = (e.get("headword") or "").strip()
                cols = e.get("columns") or {}
                for variety_label, cell in sorted(cols.items()):
                    varieties.add(variety_label)
                    if not isinstance(cell, dict) or not cell.get("form"):
                        missing_cells += 1
                        continue
                    raw_form = str(cell["form"]).strip()
                    uncertain = bool(cell.get("uncertain", False))
                    span = {
                        "source_id": preflight.source_id,
                        "page": vpage.page_id,
                        "entry_id": e["entry_id"],
                        "column_label": variety_label,
                        "source_image": e.get("source_image"),
                    }
                    # Keep varieties distinct: unit_id includes column label so varieties are never merged
                    uid = f"{e['entry_id']}::{variety_label}"
                    units.append(
                        LexicalUnit(
                            unit_id=uid,
                            source_id=preflight.source_id,
                            section_id=vpage.section_id,
                            direction=vpage.direction,
                            page_id=vpage.page_id,
                            source_image=e.get("source_image"),
                            raw_headword=raw_form,
                            normalized_headword=_norm(raw_form),
                            plain_key=_norm(raw_form),
                            gloss=english_gloss,
                            pos=None,
                            variety=variety_label,
                            uncertain=uncertain,
                            evidence=EvidenceRecord(
                                axis=EvidenceAxis.UNVERIFIED if uncertain else EvidenceAxis.ATTESTED,
                                source_spans=[span],
                            ),
                        )
                    )
        return units, {"missing_cells": missing_cells, "varieties": sorted(varieties)}

    def group_families(self, units: list[LexicalUnit]) -> None:
        # Group by concept row (English gloss) so parallel dialect columns stay together in splits
        for u in units:
            u.family = f"concept:{_norm(u.gloss or u.unit_id)}"

    def generate_tasks(self, units: list[LexicalUnit], *, seed: int = 42) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for u in units:
            info = {
                "entry_id": u.unit_id,
                "page": u.page_id,
                "source_image": u.source_image,
                "family": u.family,
                "variety": u.variety,
                "uncertain": u.uncertain,
            }
            if u.gloss:
                rows.append({
                    "id": f"lookup_gloss:{u.unit_id}",
                    "task": "lookup_gloss",
                    "split": u.split,
                    "prompt": f"Read the comparative table ({u.variety}). What English gloss is printed for '{u.raw_headword}'?",
                    "answer": u.gloss,
                    "accepted": [u.gloss],
                    "info": {**info, "hops": 1, "target_plain": u.plain_key},
                })
                if u.split == "train" and not u.uncertain:
                    rows.append({
                        "id": f"gloss:{u.unit_id}",
                        "task": "gloss",
                        "split": "train",
                        "prompt": f"Give the printed English gloss for '{u.raw_headword}' ({u.variety}):",
                        "answer": u.gloss,
                        "accepted": [u.gloss],
                        "info": info,
                    })
        return rows

    def score_task(self, task: dict[str, Any], completion: str) -> tuple[float, dict[str, float]]:
        span, parse_ok = extract_answer(completion)
        if not span:
            return 0.0, {"exact": 0.0, "parse_ok": 0.0, "reward": 0.0}
        pred = _tokens(span)
        best = max((_set_f1(pred, _tokens(a)) for a in task["accepted"]), default=0.0)
        return best, {"exact": float(best == 1.0), "token_f1": best, "parse_ok": float(parse_ok), "reward": best}
