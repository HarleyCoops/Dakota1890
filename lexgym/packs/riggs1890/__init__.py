"""Riggs 1890 Dakota-English Dictionary language pack (reference implementation)."""
from __future__ import annotations

import collections
from typing import Any

from lexgym.build_graph import POS_MAP, _clean_dakota, _english_equivalents, _split_refs, _UnionFind
from lexgym.contracts import LexicalUnit, PackCapabilities
from lexgym.orthography import canon, parse_headword, plain
from lexgym.policy import EvidenceAxis, EvidenceRecord
from lexgym.scoring import score as riggs_score
from lexgym.source_manifest import PreflightResult
from lexgym.tasks import POS_CLOSED, PROMPTS


class Riggs1890Pack:
    """Reference LanguagePack wrapping Riggs 1890 orthography, grouping, prompts, and scoring."""

    def capabilities(self) -> PackCapabilities:
        return PackCapabilities(
            pack_id="riggs1890",
            edition="Stephen R. Riggs, A Dakota-English Dictionary (1890)",
            source_directions=("indigenous_to_gloss", "gloss_to_indigenous"),
            supported_tasks=(
                "gloss",
                "en_to_dak",
                "syllabify",
                "pos",
                "inflect",
                "root",
                "lookup_gloss",
                "lookup_root_gloss",
            ),
            unsupported_tasks={},
            reviewer_roles=("archival_transcriber", "dakota_language_holder", "community_custodian"),
            default_access_policy="denied_by_default_explicit_grant_required",
        )

    def ingest_pages(self, preflight: PreflightResult) -> tuple[list[LexicalUnit], dict[str, Any]]:
        units: list[LexicalUnit] = []
        dak_count = 0
        eng_count = 0
        for vpage in preflight.pages:
            for e in vpage.entries:
                pos_raw = (e.get("part_of_speech") or "").strip()
                pos = POS_MAP.get(pos_raw, pos_raw) or None
                span = {
                    "source_id": preflight.source_id,
                    "page": vpage.page_id,
                    "entry_id": e["entry_id"],
                    "source_image": e.get("source_image"),
                }
                if vpage.direction == "gloss_to_indigenous":
                    forms = _english_equivalents(e.get("definition_primary") or "")
                    eng = canon(e["headword"]).replace("'", "")
                    units.append(
                        LexicalUnit(
                            unit_id=e["entry_id"],
                            source_id=preflight.source_id,
                            section_id=vpage.section_id,
                            direction=vpage.direction,
                            page_id=vpage.page_id,
                            source_image=e.get("source_image"),
                            raw_headword=e["headword"],
                            normalized_headword=eng,
                            plain_key=eng,
                            gloss=(e.get("definition_primary") or "").strip() or None,
                            pos=pos,
                            variants=forms,
                            evidence=EvidenceRecord(axis=EvidenceAxis.ATTESTED, source_spans=[span]),
                        )
                    )
                    eng_count += 1
                else:
                    parsed = parse_headword(e["headword"])
                    norm_hw = parsed["form"] if parsed else None
                    p_key = parsed["plain"] if parsed else plain(e["headword"])
                    infl = [
                        c
                        for c in (_clean_dakota(x) for x in e.get("inflected_forms") or [])
                        if c and " " not in c
                    ]
                    units.append(
                        LexicalUnit(
                            unit_id=e["entry_id"],
                            source_id=preflight.source_id,
                            section_id=vpage.section_id,
                            direction=vpage.direction,
                            page_id=vpage.page_id,
                            source_image=e.get("source_image"),
                            raw_headword=e["headword"],
                            normalized_headword=norm_hw,
                            plain_key=p_key,
                            gloss=(e.get("definition_primary") or "").strip() or None,
                            pos=pos,
                            derived_from=_split_refs(e.get("derived_from")),
                            inflected_forms=infl,
                            evidence=EvidenceRecord(axis=EvidenceAxis.ATTESTED, source_spans=[span]),
                            extra={
                                "headword_ok": parsed is not None,
                                "syllables": parsed["syllables"] if parsed else None,
                                "stress": parsed["stress"] if parsed else None,
                            },
                        )
                    )
                    dak_count += 1
        return units, {"dakota_units": dak_count, "english_units": eng_count}

    def group_families(self, units: list[LexicalUnit]) -> None:
        dak_units = [u for u in units if u.direction == "indigenous_to_gloss"]
        index = {u.plain_key for u in dak_units if u.extra.get("headword_ok")}
        uf = _UnionFind()
        for u in dak_units:
            uf.find(u.plain_key)
            for ref in u.derived_from:
                if ref in index:
                    uf.union(u.plain_key, ref)
        fam_of: dict[str, str] = {}
        for u in dak_units:
            u.family = uf.find(u.plain_key)
            fam_of[u.plain_key] = u.family
        for u in units:
            if u.direction == "gloss_to_indigenous":
                # Keep reverse entries bound to any referenced Dakota family so splits stay isolated
                matched_fams = [fam_of[plain(f)] for f in u.variants if plain(f) in fam_of]
                u.family = matched_fams[0] if matched_fams else f"en:{u.plain_key}"

    def generate_tasks(self, units: list[LexicalUnit], *, seed: int = 42) -> list[dict[str, Any]]:
        dak_units = [u for u in units if u.direction == "indigenous_to_gloss" and u.extra.get("headword_ok")]
        eng_units = [u for u in units if u.direction == "gloss_to_indigenous"]
        by_plain: dict[str, list[LexicalUnit]] = collections.defaultdict(list)
        for u in dak_units:
            by_plain[u.plain_key].append(u)

        rows: list[dict[str, Any]] = []
        for u in dak_units:
            w, sp = u.plain_key, u.split
            info = {"entry_id": u.unit_id, "page": u.page_id, "source_image": u.source_image, "family": u.family}
            homographs = by_plain[w]
            sylls = u.extra.get("syllables") or []
            if len(sylls) > 1 and len({h.normalized_headword for h in homographs}) == 1 and u.normalized_headword:
                rows.append({
                    "id": f"syllabify:{u.unit_id}", "task": "syllabify", "split": sp,
                    "prompt": PROMPTS["syllabify"].format(w=w), "answer": u.normalized_headword,
                    "accepted": [u.normalized_headword], "info": info,
                })
            if u.pos in POS_CLOSED:
                rows.append({
                    "id": f"pos:{u.unit_id}", "task": "pos", "split": sp,
                    "prompt": PROMPTS["pos"].format(w=w), "answer": u.pos,
                    "accepted": sorted({h.pos for h in homographs if h.pos}), "info": info,
                })
            if u.inflected_forms:
                rows.append({
                    "id": f"inflect:{u.unit_id}", "task": "inflect", "split": sp,
                    "prompt": PROMPTS["inflect"].format(w=w, pos=u.pos or "?"),
                    "answer": ", ".join(u.inflected_forms), "accepted": u.inflected_forms, "info": info,
                })
            roots = [r for r in u.derived_from if r in by_plain]
            if roots and len(roots) == len(u.derived_from):
                rows.append({
                    "id": f"root:{u.unit_id}", "task": "root", "split": sp,
                    "prompt": PROMPTS["root"].format(w=w), "answer": ", ".join(roots),
                    "accepted": roots, "info": info,
                })
                target = by_plain[roots[0]][0]
                if len(roots) == 1 and target.gloss and len(by_plain[roots[0]]) == 1:
                    rows.append({
                        "id": f"lookup_root_gloss:{u.unit_id}", "task": "lookup_root_gloss", "split": sp,
                        "prompt": PROMPTS["lookup_root_gloss"].format(w=w), "answer": target.gloss,
                        "accepted": [target.gloss],
                        "info": {**info, "hops": 2, "target_plain": roots[0], "target_entry_id": target.unit_id},
                    })
            if u.gloss:
                glosses = sorted({h.gloss for h in homographs if h.gloss})
                if sp == "train":
                    rows.append({
                        "id": f"gloss:{u.unit_id}", "task": "gloss", "split": sp,
                        "prompt": PROMPTS["gloss"].format(w=w), "answer": u.gloss,
                        "accepted": glosses, "info": info,
                    })
                rows.append({
                    "id": f"lookup_gloss:{u.unit_id}", "task": "lookup_gloss", "split": sp,
                    "prompt": PROMPTS["lookup_gloss"].format(w=w), "answer": u.gloss,
                    "accepted": glosses, "info": {**info, "hops": 1, "target_plain": w, "target_entry_id": u.unit_id},
                })

        for u in eng_units:
            attested = [f for f in u.variants if plain(f) in by_plain]
            if not attested or u.split != "train":
                continue
            rows.append({
                "id": f"en_to_dak:{u.unit_id}", "task": "en_to_dak", "split": "train",
                "prompt": PROMPTS["en_to_dak"].format(w=u.plain_key, pos=u.pos or "?"),
                "answer": attested[0], "accepted": attested,
                "info": {
                    "entry_id": u.unit_id, "page": u.page_id, "source_image": u.source_image,
                    "family": u.family, "gold_tier": "two_witnesses",
                },
            })
        return rows

    def score_task(self, task: dict[str, Any], completion: str) -> tuple[float, dict[str, float]]:
        return riggs_score(task, completion)
