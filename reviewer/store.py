"""Local review state store with non-consensus history, do-not-retain guarantees,
withdrawal tombstones, export/restore checksums, and checkpoint dependency quarantine.

Design invariants:
  - Archival transcriptions (`headword_raw`), normalized forms (`headword`/`plain`),
    inferred forms, and community review decisions stay strictly distinct.
  - Conflicting reviews from multiple reviewers are preserved side by side without
    forcing consensus.
  - Each review requires explicit downstream use flags (`local_display`, `evaluation`,
    `training`, `export`); default is False for `training` so corrections NEVER
    silently enter training.
  - Narrative text marked `retain_narrative=False` is NEVER written to disk.
  - Withdrawn entry IDs are written to an append-only tombstone list (`withdrawals.jsonl`)
    so withdrawn records cannot re-enter from older exports, and dependent model
    artifacts/checkpoints are immediately marked `quarantined` with an explicit
    honesty notice that deleting rows does not erase already-learned weights.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from lexgym.orthography import canon, loose, plain

REVIEW_ACTIONS = (
    "accept",
    "correct",
    "add_variant",
    "mark_historical",
    "restrict",
    "reject",
    "defer",
    "explain",
)

DOWNSTREAM_KEYS = ("local_display", "evaluation", "training", "export")


class ReviewerError(ValueError):
    """Raised on invalid review actions, missing entries, or tampered bundles."""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReviewStore:
    """Offline JSONL-backed local dictionary + community review + withdrawal store."""

    def __init__(
        self,
        *,
        graph_dir: Path,
        state_dir: Path,
        entries_file: str = "dakota_entries.jsonl",
        english_file: str = "english_entries.jsonl",
    ) -> None:
        self.graph_dir = Path(graph_dir)
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.reviews_path = self.state_dir / "reviews.jsonl"
        self.withdrawals_path = self.state_dir / "withdrawals.jsonl"
        self.dependencies_path = self.state_dir / "artifact_dependencies.jsonl"

        self.entries: dict[str, dict[str, Any]] = {}
        self.english_entries: list[dict[str, Any]] = []
        self._load_graph(entries_file, english_file)
        self._reviews: list[dict[str, Any]] = self._load_jsonl(self.reviews_path)
        self._withdrawals: dict[str, dict[str, Any]] = {}
        for wd in self._load_jsonl(self.withdrawals_path):
            self._withdrawals[wd["entry_id"]] = wd
        self._dependencies: dict[str, dict[str, Any]] = {}
        for dep in self._load_jsonl(self.dependencies_path):
            self._dependencies[dep["artifact_id"]] = dep

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _load_graph(self, entries_file: str, english_file: str) -> None:
        dak_path = self.graph_dir / entries_file
        if dak_path.is_file():
            for line in dak_path.open(encoding="utf-8"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                eid = rec.get("entry_id")
                if eid:
                    self.entries[eid] = rec
        eng_path = self.graph_dir / english_file
        if eng_path.is_file():
            self.english_entries = [
                json.loads(line) for line in eng_path.open(encoding="utf-8") if line.strip()
            ]

    def is_withdrawn(self, entry_id: str) -> bool:
        return entry_id in self._withdrawals

    def is_restricted(self, entry_id: str) -> bool:
        if self.is_withdrawn(entry_id):
            return True
        for rv in self.reviews_for(entry_id):
            if rv["action"] == "restrict":
                return True
        return False

    def is_export_permitted(self, entry_id: str) -> bool:
        if self.is_withdrawn(entry_id):
            return False
        revs = self.reviews_for(entry_id)
        for rv in revs:
            if rv["action"] == "restrict" and not rv["downstream_permissions"].get("export", False):
                return False
            if rv["action"] == "restrict":
                return False
        return True

    def reviews_for(self, entry_id: str) -> list[dict[str, Any]]:
        return [r for r in self._reviews if r["entry_id"] == entry_id]

    def search(self, query: str, *, limit: int = 25, include_restricted: bool = False) -> list[dict[str, Any]]:
        """Search Dakota headwords, plain forms, loose nasal variants, and English glosses."""
        q_raw = (query or "").strip()
        if not q_raw:
            return []
        q_low = q_raw.lower()
        q_plain = plain(q_raw)
        q_loose = loose(q_raw)

        scored: list[tuple[int, dict[str, Any]]] = []
        for eid, e in self.entries.items():
            if self.is_withdrawn(eid):
                continue
            if not include_restricted and self.is_restricted(eid):
                continue
            ep = e.get("plain") or plain(e.get("headword_raw") or "")
            el = loose(ep)
            gloss = (e.get("gloss") or "").lower()
            raw_hw = (e.get("headword_raw") or "").lower()

            rank = 99
            if q_plain and ep == q_plain:
                rank = 0
            elif q_loose and el == q_loose:
                rank = 1
            elif q_plain and ep.startswith(q_plain):
                rank = 2
            elif q_low in raw_hw:
                rank = 3
            elif q_low in gloss:
                rank = 4
            if rank < 99:
                revs = self.reviews_for(eid)
                scored.append(
                    (
                        rank,
                        {
                            **e,
                            "review_count": len(revs),
                            "restricted": self.is_restricted(eid),
                            "variants_added": [r["variant_form"] for r in revs if r.get("variant_form")],
                        },
                    )
                )

        scored.sort(key=lambda item: (item[0], item[1].get("plain") or "", item[1].get("entry_id") or ""))
        return [item[1] for item in scored[:limit]]

    def inspect_entry(self, entry_id: str) -> dict[str, Any]:
        if entry_id not in self.entries:
            raise ReviewerError(f"Unknown entry_id: {entry_id!r}")
        if self.is_withdrawn(entry_id):
            raise ReviewerError(f"Entry {entry_id!r} has been withdrawn")
        revs = self.reviews_for(entry_id)
        distinct_positions = {
            (r["action"], r.get("proposed_gloss"), r.get("variant_form"))
            for r in revs
            if r["action"] in ("accept", "correct", "add_variant", "reject", "restrict", "mark_historical")
        }
        return {
            "entry": self.entries[entry_id],
            "reviews": revs,
            "has_conflicting_reviews": len(distinct_positions) > 1,
            "restricted": self.is_restricted(entry_id),
            "export_permitted": self.is_export_permitted(entry_id),
            "variants_added": [r["variant_form"] for r in revs if r.get("variant_form")],
        }

    def submit_review(
        self,
        *,
        entry_id: str,
        action: str,
        reviewer_id: str,
        proposed_gloss: str | None = None,
        variant_form: str | None = None,
        prompt_text: str | None = None,
        model_attempt: str | None = None,
        narrative_correction: str | None = None,
        reason: str | None = None,
        downstream_permissions: dict[str, bool] | None = None,
        retain_narrative: bool = False,
    ) -> dict[str, Any]:
        if entry_id not in self.entries:
            raise ReviewerError(f"Cannot review unknown entry_id: {entry_id!r}")
        if self.is_withdrawn(entry_id):
            raise ReviewerError(f"Cannot review withdrawn entry_id: {entry_id!r}")
        if action not in REVIEW_ACTIONS:
            raise ReviewerError(f"Invalid review action {action!r}; expected one of {REVIEW_ACTIONS}")
        if not reviewer_id or not reviewer_id.strip():
            raise ReviewerError("reviewer_id is required")

        # Explicit downstream use decision for every channel; training defaults to False
        perms_in = downstream_permissions or {}
        perms = {
            "local_display": bool(perms_in.get("local_display", True)),
            "evaluation": bool(perms_in.get("evaluation", False)),
            "training": bool(perms_in.get("training", False)),
            "export": bool(perms_in.get("export", False)),
        }
        if action == "restrict":
            perms["training"] = False
            perms["export"] = False

        # Never persist narrative/prompt/attempt text marked do-not-retain!
        stored_narrative = narrative_correction if retain_narrative else None
        stored_prompt = prompt_text if retain_narrative else None
        stored_attempt = model_attempt if retain_narrative else None

        record = {
            "review_id": f"rev_{uuid.uuid4().hex[:12]}",
            "timestamp_utc": _utc_now(),
            "entry_id": entry_id,
            "action": action,
            "reviewer_id": reviewer_id.strip(),
            "proposed_gloss": proposed_gloss,
            "variant_form": variant_form,
            "reason": reason,
            "prompt_text": stored_prompt,
            "model_attempt": stored_attempt,
            "narrative_correction": stored_narrative,
            "retain_narrative": bool(retain_narrative),
            "narrative_stored": bool(retain_narrative and narrative_correction),
            "downstream_permissions": perms,
        }
        self._reviews.append(record)
        with self.reviews_path.open("a", encoding="utf-8", newline="\n") as h:
            h.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def register_artifact_dependency(
        self,
        *,
        artifact_id: str,
        artifact_type: str,
        source_entry_ids: list[str],
        notes: str = "",
    ) -> dict[str, Any]:
        rec = {
            "artifact_id": artifact_id,
            "artifact_type": artifact_type,
            "source_entry_ids": sorted(set(source_entry_ids)),
            "status": "active",
            "registered_at": _utc_now(),
            "notes": notes,
        }
        self._dependencies[artifact_id] = rec
        self._rewrite_dependencies()
        return rec

    def _rewrite_dependencies(self) -> None:
        with self.dependencies_path.open("w", encoding="utf-8", newline="\n") as h:
            for dep in self._dependencies.values():
                h.write(json.dumps(dep, ensure_ascii=False) + "\n")

    def list_artifact_dependencies(self) -> list[dict[str, Any]]:
        return list(self._dependencies.values())

    def withdraw_entry(self, entry_id: str, *, reviewer_id: str, reason: str) -> dict[str, Any]:
        """Withdraw an entry permanently via tombstone and quarantine any dependent checkpoints."""
        tombstone = {
            "entry_id": entry_id,
            "withdrawn_at": _utc_now(),
            "reviewer_id": reviewer_id,
            "reason": reason,
        }
        self._withdrawals[entry_id] = tombstone
        with self.withdrawals_path.open("a", encoding="utf-8", newline="\n") as h:
            h.write(json.dumps(tombstone, ensure_ascii=False) + "\n")

        # Quarantine all dependent artifacts/checkpoints referencing this entry
        quarantined: list[str] = []
        for aid, dep in self._dependencies.items():
            if entry_id in dep.get("source_entry_ids", []):
                dep["status"] = "quarantined"
                dep["quarantine_reason"] = f"Source entry {entry_id} withdrawn by {reviewer_id}: {reason}"
                dep["quarantined_at"] = _utc_now()
                quarantined.append(aid)
        if quarantined:
            self._rewrite_dependencies()

        return {
            "withdrawn_ids": sorted(self._withdrawals.keys()),
            "quarantined_artifacts": quarantined,
            "honesty_notice": (
                "Withdrawal removes this entry from search, indexes, and future exports, and "
                "quarantines dependent checkpoints. Deleting a row does NOT erase learned weights "
                "or copies already recalled; affected models must be quarantined and retrained "
                "from eligible inputs if removal from weights is required."
            ),
        }

    def export_permitted(self, export_dir: Path) -> dict[str, Any]:
        """Export only permitted, non-restricted, non-withdrawn entries and permitted reviews with SHA-256 checksums."""
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)

        permitted_entries: list[dict[str, Any]] = []
        restricted_excluded = 0
        withdrawn_excluded = 0

        for eid in sorted(self.entries.keys()):
            if self.is_withdrawn(eid):
                withdrawn_excluded += 1
                continue
            if not self.is_export_permitted(eid):
                restricted_excluded += 1
                continue
            permitted_entries.append(self.entries[eid])

        permitted_ids = {e["entry_id"] for e in permitted_entries}
        permitted_reviews = [
            r
            for r in self._reviews
            if r["entry_id"] in permitted_ids and r["downstream_permissions"].get("export", False)
        ]

        entries_out = export_dir / "entries.jsonl"
        with entries_out.open("w", encoding="utf-8", newline="\n") as h:
            for e in permitted_entries:
                h.write(json.dumps(e, ensure_ascii=False) + "\n")

        reviews_out = export_dir / "reviews.jsonl"
        with reviews_out.open("w", encoding="utf-8", newline="\n") as h:
            for r in permitted_reviews:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")

        deps_out = export_dir / "artifact_dependencies.jsonl"
        with deps_out.open("w", encoding="utf-8", newline="\n") as h:
            for d in self._dependencies.values():
                h.write(json.dumps(d, ensure_ascii=False) + "\n")

        checksums = {
            "entries.jsonl": _sha256_file(entries_out),
            "reviews.jsonl": _sha256_file(reviews_out),
            "artifact_dependencies.jsonl": _sha256_file(deps_out),
        }
        manifest = {
            "schema_version": "1.0",
            "exported_at": _utc_now(),
            "permitted_entries_count": len(permitted_entries),
            "permitted_reviews_count": len(permitted_reviews),
            "restricted_excluded_count": restricted_excluded,
            "withdrawn_excluded_count": withdrawn_excluded,
            "checksums": checksums,
        }
        (export_dir / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        return manifest

    @staticmethod
    def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
        bundle_dir = Path(bundle_dir)
        mpath = bundle_dir / "export_manifest.json"
        if not mpath.is_file():
            return {"checksums_verified": False, "errors": ["missing export_manifest.json"]}
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        errors = []
        for fname, expected in manifest.get("checksums", {}).items():
            fpath = bundle_dir / fname
            if not fpath.is_file():
                errors.append(f"missing {fname}")
            elif _sha256_file(fpath) != expected:
                errors.append(f"checksum mismatch for {fname}")
        return {"checksums_verified": len(errors) == 0, "errors": errors, "manifest": manifest}

    @classmethod
    def restore_bundle(cls, bundle_dir: Path, target_state_dir: Path) -> dict[str, Any]:
        ver = cls.verify_bundle(bundle_dir)
        if not ver["checksums_verified"]:
            raise ReviewerError(f"Bundle checksum verification failed: {ver['errors']}")
        target_state_dir = Path(target_state_dir)
        target_state_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("reviews.jsonl", "artifact_dependencies.jsonl"):
            src = Path(bundle_dir) / fname
            if src.is_file():
                shutil.copy2(src, target_state_dir / fname)
        return {"checksums_verified": True, "restored_to": str(target_state_dir), "manifest": ver["manifest"]}

    def import_from_bundle(self, bundle_dir: Path) -> dict[str, Any]:
        """Import from an exported bundle while strictly blocking any entry present in local withdrawal tombstones."""
        ver = self.verify_bundle(bundle_dir)
        if not ver["checksums_verified"]:
            raise ReviewerError(f"Bundle checksum verification failed: {ver['errors']}")

        blocked_withdrawn: list[str] = []
        imported_count = 0
        entries_file = Path(bundle_dir) / "entries.jsonl"
        for line in entries_file.open(encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            eid = rec["entry_id"]
            if self.is_withdrawn(eid):
                blocked_withdrawn.append(eid)
                continue
            self.entries[eid] = rec
            imported_count += 1
        return {
            "imported_entries": imported_count,
            "blocked_withdrawn_ids": blocked_withdrawn,
        }
