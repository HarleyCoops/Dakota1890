"""Build the lexicon graph from per-page extraction JSON.

Input : data/extracted/page_NNN.json (Riggs 1890, both halves of the dictionary)
Output: data/lexicon_graph/{dakota_entries,english_entries,edges}.jsonl + report.json

Every row keeps entry_id, page and source_image, so each fact can be checked
against the scan.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from .orthography import canon, is_suspect, loose, parse_headword, plain
from .source_manifest import (
    DEFAULT_RIGGS_MANIFEST,
    SourceManifestError,
    preflight_extracted_dir,
    promote_staged_dir,
)

ENGLISH_HINT = re.compile(
    r"\b(the|to|of|and|or|as|is|he|she|it|they|i|we|you|with|for|not|one|that|this|see|from|in|on|a|an|be|by|at)\b"
)
POS_MAP = {"v.a.": "v. a.", "v.n.": "v. n.", "inj.": "intj.", "interj.": "intj."}
HELDOUT_BUCKETS = 10  # one family in ten is held out


def _clean_dakota(form: str) -> str | None:
    """Canonical Dakota form, or None if it looks like English or is suspect."""
    c = canon(form).strip(" .,;:()[]")
    if not c or len(c) > 60 or is_suspect(c) or ENGLISH_HINT.search(c):
        return None
    return c


def _split_refs(value) -> list[str]:
    if not value:
        return []
    items = value if isinstance(value, list) else re.split(r"\band\b|[,;]", str(value))
    return [p for p in (plain(x).strip(" .()") for x in items) if p and not is_suspect(p) and " " not in p]


def _english_equivalents(definition: str) -> list[str]:
    """Dakota equivalents from an English-Dakota entry.

    Riggs writes `apa ; kastaka : beat out as corn, kapa`. Only the part before
    the first colon is unqualified, so only that part is used.
    """
    head = (definition or "").split(":")[0]
    out = []
    for seg in re.split(r"[;,]", head):
        c = _clean_dakota(seg)
        if c and c not in out:
            out.append(c)
    return out


class _UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def build(
    extracted_dir: Path,
    out_dir: Path,
    english_start_page: int | None = 371,
    manifest_path: str | Path | dict | None = None,
) -> dict:
    resolved_manifest = DEFAULT_RIGGS_MANIFEST if manifest_path is None else manifest_path
    preflight = preflight_extracted_dir(extracted_dir, resolved_manifest)

    cov_start = preflight.manifest.get("expected_coverage", {}).get("english_start_page")
    if cov_start is not None and english_start_page is not None and english_start_page != cov_start:
        raise SourceManifestError(
            f"english_start_page={english_start_page} conflicts with manifest english_start_page={cov_start}"
        )
    effective_english_start = cov_start if cov_start is not None else english_start_page

    raw: list[tuple[int, str, dict]] = []
    for vpage in preflight.pages:
        for e in vpage.entries:
            raw.append((vpage.page_id, vpage.direction, e))

    stats = collections.Counter(raw_entries=len(raw))
    dakota, english = [], []
    for page, direction, e in raw:
        base = {
            "entry_id": e.get("entry_id"),
            "page": page,
            "source_image": e.get("source_image"),
            "confidence": e.get("confidence"),
            "pos": POS_MAP.get((e.get("part_of_speech") or "").strip(), (e.get("part_of_speech") or "").strip()) or None,
        }
        is_english_side = (
            direction == "gloss_to_indigenous"
            or (
                preflight.bidirectional
                and effective_english_start is not None
                and page >= effective_english_start
            )
        )
        if is_english_side:
            forms = _english_equivalents(e.get("definition_primary") or "")
            english.append({**base, "english": canon(e["headword"]).replace("'", ""), "headword_raw": e["headword"],
                            "definition_raw": e.get("definition_primary"), "dakota_forms": forms})
            stats["english_entries"] += 1
            stats["english_entries_with_forms"] += bool(forms)
            continue
        parsed = parse_headword(e["headword"])
        row = {
            **base,
            "headword_raw": e["headword"],
            "headword": parsed["form"] if parsed else None,
            "plain": parsed["plain"] if parsed else plain(e["headword"]),
            "syllables": parsed["syllables"] if parsed else None,
            "stress": parsed["stress"] if parsed else None,
            "gloss": (e.get("definition_primary") or "").strip() or None,
            "gloss_secondary": (e.get("definition_secondary") or "").strip() or None,
            "inflected_forms": [c for c in (_clean_dakota(x) for x in e.get("inflected_forms") or []) if c and " " not in c],
            "derived_from": _split_refs(e.get("derived_from")),
            "see_also": _split_refs(e.get("see_also")),
            "notes": e.get("grammatical_notes"),
            "headword_ok": parsed is not None,
        }
        dakota.append(row)
        stats["dakota_entries"] += 1
        stats["dakota_headword_ok"] += parsed is not None

    index = collections.defaultdict(list)
    for r in dakota:
        if r["headword_ok"]:
            index[r["plain"]].append(r["entry_id"])

    # families: a headword and everything derived from it stay in one split
    uf = _UnionFind()
    edges = []
    for r in dakota:
        uf.find(r["plain"])
        for kind in ("derived_from", "see_also"):
            for ref in r[kind]:
                resolved = ref in index
                edges.append({"src": r["entry_id"], "src_plain": r["plain"], "kind": kind, "dst_plain": ref,
                              "dst_ids": index.get(ref, []), "resolved": resolved})
                stats[f"edge_{kind}"] += 1
                stats[f"edge_{kind}_resolved"] += resolved
                if kind == "derived_from" and resolved:
                    uf.union(r["plain"], ref)
    family_size = collections.Counter(uf.find(r["plain"]) for r in dakota)
    for r in dakota:
        fam = uf.find(r["plain"])
        r["family"] = fam
        r["family_size"] = family_size[fam]
        bucket = int(hashlib.sha256(fam.encode("utf-8")).hexdigest(), 16) % HELDOUT_BUCKETS
        r["split"] = "heldout" if bucket == 0 else "train"
    split_of = {r["plain"]: r["split"] for r in dakota}

    # the English-Dakota half is a second witness for each Dakota form
    attested = collections.Counter()
    loose_index = collections.defaultdict(list)
    for key in index:
        loose_index[loose(key)].append(key)
    for r in english:
        r["attested_forms"] = [f for f in r["dakota_forms"] if plain(f) in index]
        r["attested_loose"] = [f for f in r["dakota_forms"] if plain(f) not in index and loose(f) in loose_index]
        stats["english_forms_attested_loose_only"] += len(r["attested_loose"])
        r["split"] = "heldout" if any(split_of.get(plain(f)) == "heldout" for f in r["dakota_forms"]) else "train"
        stats["english_forms"] += len(r["dakota_forms"])
        stats["english_forms_attested_in_dakota_half"] += len(r["attested_forms"])
        for f in r["attested_forms"]:
            attested[plain(f)] += 1
            for dst in index[plain(f)]:
                edges.append({"src": r["entry_id"], "src_plain": r["english"], "kind": "english_equivalent",
                              "dst_plain": plain(f), "dst_ids": [dst], "resolved": True})
    for r in dakota:
        r["attested_in_english_half"] = attested.get(r["plain"], 0)

    if preflight.bidirectional and not english:
        raise SourceManifestError(
            f"Bidirectional manifest {preflight.source_id!r} produced zero reverse-section entries"
        )

    stats.update(
        families=len(family_size),
        families_multi=sum(1 for v in family_size.values() if v > 1),
        dakota_train=sum(r["split"] == "train" for r in dakota),
        dakota_heldout=sum(r["split"] == "heldout" for r in dakota),
        dakota_with_gloss=sum(bool(r["gloss"]) for r in dakota),
        dakota_with_inflected=sum(bool(r["inflected_forms"]) for r in dakota),
        dakota_attested_twice=sum(r["attested_in_english_half"] > 0 for r in dakota),
    )
    if effective_english_start is not None:
        stats["english_start_page"] = effective_english_start
    report = dict(sorted(stats.items()))

    # Stage outputs to a fresh temporary directory on the same parent filesystem,
    # validate completion, then atomically promote so no partial or stale output can exist.
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}_staging_", dir=str(out_dir.parent)))
    try:
        for name, rows in (("dakota_entries", dakota), ("english_entries", english), ("edges", edges)):
            with (staging_dir / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as h:
                for r in rows:
                    h.write(json.dumps(r, ensure_ascii=False) + "\n")
        (staging_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
        (staging_dir / "_build_success.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "source_id": preflight.source_id,
                    "edition": preflight.edition,
                    "approved_input_revision": preflight.approved_input_revision,
                    "bidirectional": preflight.bidirectional,
                    "validated_files": len(preflight.pages),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        promote_staged_dir(
            staging_dir,
            out_dir,
            ["dakota_entries.jsonl", "english_entries.jsonl", "edges.jsonl", "report.json", "_build_success.json"],
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extracted", default="data/extracted")
    ap.add_argument("--out", default="data/lexicon_graph")
    ap.add_argument(
        "--manifest",
        default=str(DEFAULT_RIGGS_MANIFEST),
        help="Path to trusted versioned source manifest JSON.",
    )
    ap.add_argument("--english-start-page", type=int, default=371,
                    help="First scan page of the English-Dakota half (Riggs 1890: 371).")
    a = ap.parse_args()
    print(json.dumps(build(Path(a.extracted), Path(a.out), a.english_start_page, manifest_path=Path(a.manifest)), indent=2))


if __name__ == "__main__":
    main()
