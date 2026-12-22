"""Watkins 1865 Cree Dictionary language pack (first independent cross-language pack).

Implements Watkins (1865) two-part dictionary structure (Part I English->Cree,
Part II Cree->English) with multi-reference variant acceptance and explicit N/A
reporting for tasks not supported by Watkins' entry markup (such as Riggs-style
hyphenated syllable/stress division).
"""
from __future__ import annotations

import collections
import re
import unicodedata
from typing import Any

from lexgym.contracts import LexicalUnit, PackCapabilities
from lexgym.policy import EvidenceAxis, EvidenceRecord
from lexgym.scoring import extract_answer
from lexgym.source_manifest import PreflightResult

_STOP = set("a an the to of as or and in on for with by be is it one any which that at from".split())


def norm_cree(text: str) -> str:
    """NFC lowercase normalization preserving Cree diacritics/macrons/circumflexes."""
    t = unicodedata.normalize("NFC", text or "").strip().lower()
    return re.sub(r"\s+", " ", t)


def _split_variants(text: str) -> list[str]:
    out = []
    for seg in re.split(r"[;,]", text or ""):
        cleaned = norm_cree(seg).strip(" .()")
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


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


def _char_f1(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    ca, cb = collections.Counter(a), collections.Counter(b)
    tp = sum((ca & cb).values())
    if not tp:
        return 0.0
    return 2 * tp / (len(a) + len(b))


class Watkins1865Pack:
    """Independent Cree (Watkins 1865) LanguagePack using the shared compiler contract."""

    def capabilities(self) -> PackCapabilities:
        return PackCapabilities(
            pack_id="watkins1865",
            edition="Rev. E. A. Watkins, A Dictionary of the Cree Language (1865, cihm_41985)",
            source_directions=("gloss_to_indigenous", "indigenous_to_gloss"),
            supported_tasks=("gloss", "gloss_to_indigenous", "lookup_gloss", "pos"),
            unsupported_tasks={
                "syllabify": {
                    "status": "N/A",
                    "reason": "Watkins (1865) does not mark Riggs-style hyphenated syllable boundaries consistently across entries.",
                },
                "inflect": {
                    "status": "N/A",
                    "reason": "Requires Cree morphological paradigm annotation beyond raw dictionary headwords.",
                },
                "root": {
                    "status": "N/A",
                    "reason": "Watkins (1865) does not print structured derived-from root pointers on every entry.",
                },
                "lookup_root_gloss": {
                    "status": "N/A",
                    "reason": "Requires structured derivation graph links not uniformly printed in Watkins (1865).",
                },
            },
            reviewer_roles=("archival_transcriber", "cree_language_holder", "community_custodian"),
            default_access_policy="denied_by_default_explicit_grant_required",
        )

    def ingest_pages(self, preflight: PreflightResult) -> tuple[list[LexicalUnit], dict[str, Any]]:
        units: list[LexicalUnit] = []
        multi_variant = 0
        for vpage in preflight.pages:
            for e in vpage.entries:
                span = {
                    "source_id": preflight.source_id,
                    "page": vpage.page_id,
                    "entry_id": e["entry_id"],
                    "source_image": e.get("source_image"),
                }
                hw_raw = e["headword"]
                pos = (e.get("part_of_speech") or "").strip() or None
                defn = (e.get("definition_primary") or "").strip() or None
                if vpage.direction == "gloss_to_indigenous":
                    variants = _split_variants(defn or "")
                    if len(variants) > 1:
                        multi_variant += 1
                    units.append(
                        LexicalUnit(
                            unit_id=e["entry_id"],
                            source_id=preflight.source_id,
                            section_id=vpage.section_id,
                            direction=vpage.direction,
                            page_id=vpage.page_id,
                            source_image=e.get("source_image"),
                            raw_headword=hw_raw,
                            normalized_headword=norm_cree(hw_raw),
                            plain_key=norm_cree(hw_raw),
                            gloss=defn,
                            pos=pos,
                            variants=variants,
                            evidence=EvidenceRecord(axis=EvidenceAxis.ATTESTED, source_spans=[span]),
                        )
                    )
                else:
                    norm_hw = norm_cree(hw_raw)
                    units.append(
                        LexicalUnit(
                            unit_id=e["entry_id"],
                            source_id=preflight.source_id,
                            section_id=vpage.section_id,
                            direction=vpage.direction,
                            page_id=vpage.page_id,
                            source_image=e.get("source_image"),
                            raw_headword=hw_raw,
                            normalized_headword=norm_hw,
                            plain_key=norm_hw,
                            gloss=defn,
                            pos=pos,
                            variants=[norm_hw],
                            evidence=EvidenceRecord(axis=EvidenceAxis.ATTESTED, source_spans=[span]),
                        )
                    )
        return units, {"multi_variant_entries": multi_variant}

    def group_families(self, units: list[LexicalUnit]) -> None:
        # Group by shared Cree anchor stem so Part I and Part II share family isolation
        cree_anchors = {u.plain_key for u in units if u.direction == "indigenous_to_gloss"}
        for u in units:
            if u.direction == "indigenous_to_gloss":
                u.family = u.plain_key
            else:
                matched = [v for v in u.variants if v in cree_anchors]
                u.family = matched[0] if matched else f"en:{u.plain_key}"

    def generate_tasks(self, units: list[LexicalUnit], *, seed: int = 42) -> list[dict[str, Any]]:
        cree_units = [u for u in units if u.direction == "indigenous_to_gloss"]
        eng_units = [u for u in units if u.direction == "gloss_to_indigenous"]

        by_cree: dict[str, list[LexicalUnit]] = collections.defaultdict(list)
        for u in cree_units:
            by_cree[u.plain_key].append(u)

        rows: list[dict[str, Any]] = []
        for u in cree_units:
            info = {"entry_id": u.unit_id, "page": u.page_id, "source_image": u.source_image, "family": u.family}
            if u.gloss:
                glosses = sorted({h.gloss for h in by_cree[u.plain_key] if h.gloss})
                if u.split == "train":
                    rows.append({
                        "id": f"gloss:{u.unit_id}", "task": "gloss", "split": u.split,
                        "prompt": f"Give the English definition from Watkins (1865) for the Cree word: {u.raw_headword}",
                        "answer": u.gloss, "accepted": glosses, "info": info,
                    })
                rows.append({
                    "id": f"lookup_gloss:{u.unit_id}", "task": "lookup_gloss", "split": u.split,
                    "prompt": f"Read Watkins (1865). What is the English definition of the Cree word {u.raw_headword}?",
                    "answer": u.gloss, "accepted": glosses,
                    "info": {**info, "hops": 1, "target_plain": u.plain_key, "target_entry_id": u.unit_id},
                })
            if u.pos:
                rows.append({
                    "id": f"pos:{u.unit_id}", "task": "pos", "split": u.split,
                    "prompt": f"Give Watkins' part-of-speech label for the Cree word: {u.raw_headword}",
                    "answer": u.pos,
                    "accepted": sorted({h.pos for h in by_cree[u.plain_key] if h.pos}),
                    "info": info,
                })

        for u in eng_units:
            if not u.variants or u.split != "train":
                continue
            rows.append({
                "id": f"gloss_to_indigenous:{u.unit_id}", "task": "gloss_to_indigenous", "split": "train",
                "prompt": f"Give a Cree equivalent in Watkins (1865) for the English word: {u.raw_headword}",
                "answer": u.variants[0], "accepted": list(u.variants),
                "info": {
                    "entry_id": u.unit_id, "page": u.page_id, "source_image": u.source_image,
                    "family": u.family, "multi_reference_count": len(u.variants),
                },
            })
        return rows

    def score_task(self, task: dict[str, Any], completion: str) -> tuple[float, dict[str, float]]:
        span, parse_ok = extract_answer(completion)
        if not span:
            return 0.0, {"exact": 0.0, "parse_ok": 0.0, "reward": 0.0}
        kind = task["task"]
        if kind in ("gloss", "lookup_gloss"):
            pred = _tokens(span)
            best = max((_set_f1(pred, _tokens(a)) for a in task["accepted"]), default=0.0)
            return best, {"exact": float(best == 1.0), "token_f1": best, "parse_ok": float(parse_ok), "reward": best}
        if kind == "pos":
            cand = norm_cree(span)
            exact = float(cand in {norm_cree(a) for a in task["accepted"]})
            return exact, {"exact": exact, "parse_ok": float(parse_ok), "reward": exact}
        # Multi-reference Cree gating (shaping capped <= 0.25 below any lexical match)
        cand = norm_cree(span)
        gold = [norm_cree(a) for a in task["accepted"]]
        exact = float(cand in gold)
        cf1 = max((_char_f1(cand, g) for g in gold), default=0.0)
        reward = 1.0 if exact else min(0.25, 0.25 * cf1)
        return reward, {"exact": exact, "char_f1": cf1, "parse_ok": float(parse_ok), "reward": reward}
