"""Trusted source manifest validation and staging promotion for LexGym builds.

A source manifest is an independently checked inventory — never generated on the
fly from the directory under test at build time. It binds:
  - schema_version, edition, source_id, approved_input_revision
  - permitted_processing
  - sections (with direction and page boundaries; supports both bidirectional
    dictionaries and legitimate one-way vocabularies)
  - expected_coverage (total_files, page_ids, sections_required, bidirectional)
  - files: file_id, relative_path, page_id, section_id, direction, sha256
    (and optional sha256_lf for cross-OS Git checkout tolerance)

Preflight validates all manifest invariants, file presence, byte digests, Git LFS
pointer status, JSON record structure, edition tags (if present), and global
entry_id uniqueness BEFORE any output directory is touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMA_VERSIONS = {"1.0"}
DEFAULT_RIGGS_MANIFEST = Path(__file__).parent / "manifests" / "riggs1890_manifest.json"
_GIT_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


class SourceManifestError(ValueError):
    """Raised when input files or manifest fail preflight validation."""

    def __init__(
        self,
        message: str,
        *,
        missing_file_ids: list[str] | None = None,
        missing_page_ids: list[int | str] | None = None,
        missing_sections: list[str] | None = None,
        duplicate_ids: list[str] | None = None,
        corrupted_files: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_file_ids = missing_file_ids or []
        self.missing_page_ids = missing_page_ids or []
        self.missing_sections = missing_sections or []
        self.duplicate_ids = duplicate_ids or []
        self.corrupted_files = corrupted_files or []


@dataclass(frozen=True)
class ValidatedPage:
    file_id: str
    relative_path: str
    page_id: int
    section_id: str
    direction: str
    sha256: str
    entries: list[dict[str, Any]]


@dataclass(frozen=True)
class PreflightResult:
    manifest: dict[str, Any]
    source_id: str
    edition: str
    approved_input_revision: str
    bidirectional: bool
    pages: list[ValidatedPage] = field(default_factory=list)


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    path = Path(manifest_path)
    if not path.is_file():
        raise SourceManifestError(f"Trusted source manifest not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SourceManifestError(f"Malformed JSON in source manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SourceManifestError(f"Source manifest {path} must be a JSON object")
    validate_manifest_structure(data)
    return data


def validate_manifest_structure(manifest: dict[str, Any]) -> None:
    required_top = (
        "schema_version",
        "source_id",
        "edition",
        "approved_input_revision",
        "permitted_processing",
        "sections",
        "expected_coverage",
        "files",
    )
    missing_keys = [k for k in required_top if k not in manifest]
    if missing_keys:
        raise SourceManifestError(f"Manifest missing required top-level fields: {missing_keys}")

    if str(manifest["schema_version"]) not in SUPPORTED_SCHEMA_VERSIONS:
        raise SourceManifestError(
            f"Unsupported manifest schema_version={manifest['schema_version']!r}; "
            f"supported={sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )

    for str_field in ("source_id", "edition", "approved_input_revision"):
        val = manifest.get(str_field)
        if not isinstance(val, str) or not val.strip():
            raise SourceManifestError(f"Manifest field {str_field!r} must be a non-empty string")

    perms = manifest.get("permitted_processing")
    if not isinstance(perms, list) or not all(isinstance(p, str) and p.strip() for p in perms):
        raise SourceManifestError("Manifest 'permitted_processing' must be a list of action strings")

    sections = manifest.get("sections")
    if not isinstance(sections, list) or not sections:
        raise SourceManifestError("Manifest 'sections' must be a non-empty list")

    section_map: dict[str, dict[str, Any]] = {}
    for sec in sections:
        if not isinstance(sec, dict):
            raise SourceManifestError("Each entry in manifest 'sections' must be an object")
        sec_id = sec.get("section_id")
        direction = sec.get("direction")
        if not isinstance(sec_id, str) or not sec_id.strip():
            raise SourceManifestError("Manifest section missing valid 'section_id'")
        if not isinstance(direction, str) or not direction.strip():
            raise SourceManifestError(f"Manifest section {sec_id!r} missing valid 'direction'")
        if sec_id in section_map:
            raise SourceManifestError(f"Duplicate section_id in manifest: {sec_id!r}", duplicate_ids=[sec_id])
        section_map[sec_id] = sec

    cov = manifest.get("expected_coverage")
    if not isinstance(cov, dict):
        raise SourceManifestError("Manifest 'expected_coverage' must be an object")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise SourceManifestError("Manifest 'files' inventory must be a non-empty list")

    total_files = cov.get("total_files")
    if not isinstance(total_files, int) or total_files <= 0:
        raise SourceManifestError("expected_coverage.total_files must be a positive integer")
    if len(files) != total_files:
        raise SourceManifestError(
            f"Manifest files count ({len(files)}) does not match expected_coverage.total_files ({total_files})"
        )

    expected_pages = cov.get("page_ids")
    if not isinstance(expected_pages, list) or not expected_pages or not all(isinstance(p, int) for p in expected_pages):
        raise SourceManifestError("expected_coverage.page_ids must be a non-empty list of integer page IDs")

    sections_req = cov.get("sections_required")
    if not isinstance(sections_req, list) or not sections_req:
        raise SourceManifestError("expected_coverage.sections_required must be a non-empty list")
    unknown_req = [s for s in sections_req if s not in section_map]
    if unknown_req:
        raise SourceManifestError(f"expected_coverage.sections_required references undefined sections: {unknown_req}")

    bidirectional = cov.get("bidirectional")
    if not isinstance(bidirectional, bool):
        raise SourceManifestError("expected_coverage.bidirectional must be a boolean")

    seen_file_ids: set[str] = set()
    seen_rel_paths: set[str] = set()
    seen_page_ids: set[int] = set()
    dup_ids: list[str] = []

    for item in files:
        if not isinstance(item, dict):
            raise SourceManifestError("Each manifest file entry must be an object")
        for req_k in ("file_id", "relative_path", "page_id", "section_id", "direction", "sha256"):
            if req_k not in item:
                raise SourceManifestError(f"Manifest file entry missing {req_k!r}: {item}")
        fid = item["file_id"]
        rpath = item["relative_path"]
        pid = item["page_id"]
        sid = item["section_id"]
        fdir = item["direction"]
        sha = item["sha256"]

        if not isinstance(fid, str) or not fid.strip():
            raise SourceManifestError(f"Invalid file_id in manifest: {fid!r}")
        if not isinstance(rpath, str) or not rpath.strip() or Path(rpath).is_absolute() or ".." in Path(rpath).parts:
            raise SourceManifestError(f"Invalid or unsafe relative_path in manifest: {rpath!r}")
        if not isinstance(pid, int):
            raise SourceManifestError(f"page_id must be an int for {fid!r}, got {pid!r}")
        if sid not in section_map:
            raise SourceManifestError(f"File {fid!r} references unknown section_id {sid!r}")
        if fdir != section_map[sid]["direction"]:
            raise SourceManifestError(
                f"File {fid!r} direction {fdir!r} mismatches section {sid!r} direction {section_map[sid]['direction']!r}"
            )
        sec_meta = section_map[sid]
        if "start_page" in sec_meta and pid < sec_meta["start_page"]:
            raise SourceManifestError(f"File {fid!r} page_id {pid} is before section {sid!r} start_page")
        if "end_page" in sec_meta and pid > sec_meta["end_page"]:
            raise SourceManifestError(f"File {fid!r} page_id {pid} is after section {sid!r} end_page")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            raise SourceManifestError(f"Invalid SHA-256 digest for {fid!r}: {sha!r}")

        if fid in seen_file_ids:
            dup_ids.append(fid)
        seen_file_ids.add(fid)
        if rpath in seen_rel_paths:
            dup_ids.append(rpath)
        seen_rel_paths.add(rpath)
        if pid in seen_page_ids:
            dup_ids.append(f"page:{pid}")
        seen_page_ids.add(pid)

    if dup_ids:
        raise SourceManifestError(
            f"Duplicate file/page identifiers in manifest: {sorted(set(dup_ids))}",
            duplicate_ids=sorted(set(dup_ids)),
        )

    if sorted(seen_page_ids) != sorted(expected_pages):
        missing_in_manifest = sorted(set(expected_pages) - seen_page_ids)
        extra_in_manifest = sorted(seen_page_ids - set(expected_pages))
        raise SourceManifestError(
            f"Manifest file page_ids do not match expected_coverage.page_ids "
            f"(missing={missing_in_manifest}, unexpected={extra_in_manifest})",
            missing_page_ids=missing_in_manifest,
        )

    manifest_directions = {item["direction"] for item in files}
    if bidirectional and len(manifest_directions) < 2:
        raise SourceManifestError(
            "Manifest declares bidirectional=True, but files only cover a single direction"
        )


def preflight_extracted_dir(
    extracted_dir: str | Path,
    manifest: dict[str, Any] | str | Path,
    *,
    required_permission: str | None = None,
) -> PreflightResult:
    """Validate extracted_dir against a trusted manifest BEFORE writing any output."""
    manifest_obj = load_manifest(manifest) if isinstance(manifest, (str, Path)) else manifest
    if isinstance(manifest, dict):
        validate_manifest_structure(manifest_obj)

    root = Path(extracted_dir)
    if not root.exists() or not root.is_dir():
        raise SourceManifestError(f"Extracted input directory does not exist: {root}")

    # Check empty input directory upfront
    existing_files = [p for p in root.rglob("*") if p.is_file()]
    if not existing_files:
        expected_fids = [f["file_id"] for f in manifest_obj["files"]]
        expected_pids = [f["page_id"] for f in manifest_obj["files"]]
        raise SourceManifestError(
            f"Extracted input directory is empty: {root} (expected {len(expected_fids)} files "
            f"for {manifest_obj['source_id']!r})",
            missing_file_ids=expected_fids,
            missing_page_ids=expected_pids,
            missing_sections=list(manifest_obj["expected_coverage"]["sections_required"]),
        )

    if required_permission is not None:
        perms = set(manifest_obj.get("permitted_processing", []))
        if required_permission not in perms:
            raise SourceManifestError(
                f"Operation requiring {required_permission!r} is not authorized by manifest "
                f"permitted_processing={sorted(perms)}"
            )

    # Check optional directory-level metadata file if present
    meta_file = root / "edition.json"
    if meta_file.is_file():
        try:
            dir_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SourceManifestError(f"Malformed edition.json in {root}: {exc}") from exc
        if dir_meta.get("source_id") and dir_meta["source_id"] != manifest_obj["source_id"]:
            raise SourceManifestError(
                f"Wrong source_id in {meta_file}: found {dir_meta['source_id']!r}, "
                f"expected {manifest_obj['source_id']!r}"
            )
        if dir_meta.get("edition") and dir_meta["edition"] != manifest_obj["edition"]:
            raise SourceManifestError(
                f"Wrong edition in {meta_file}: found {dir_meta['edition']!r}, "
                f"expected {manifest_obj['edition']!r}"
            )

    missing_file_ids: list[str] = []
    missing_page_ids: list[int | str] = []
    present_sections: set[str] = set()
    corrupted_files: list[str] = []
    lfs_pointer_files: list[str] = []
    wrong_edition_files: list[str] = []
    malformed_files: list[str] = []

    seen_entry_ids: set[str] = set()
    duplicate_entry_ids: list[str] = []
    validated_pages: list[ValidatedPage] = []

    expected_rel_paths: set[str] = set()

    for fspec in manifest_obj["files"]:
        fid = fspec["file_id"]
        rel_path = fspec["relative_path"]
        expected_rel_paths.add(Path(rel_path).as_posix())
        page_id = fspec["page_id"]
        section_id = fspec["section_id"]
        direction = fspec["direction"]
        expected_sha = fspec["sha256"].lower()
        expected_sha_lf = (fspec.get("sha256_lf") or "").lower()

        fpath = root / rel_path
        if not fpath.is_file():
            missing_file_ids.append(fid)
            missing_page_ids.append(page_id)
            continue

        raw_bytes = fpath.read_bytes()
        if raw_bytes.startswith(_GIT_LFS_HEADER):
            lfs_pointer_files.append(f"{fid} ({rel_path})")
            continue

        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        actual_sha_lf = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
        if actual_sha != expected_sha and (not expected_sha_lf or actual_sha_lf != expected_sha_lf):
            corrupted_files.append(
                f"{fid} ({rel_path}: expected sha256 {expected_sha[:12]}…, got {actual_sha[:12]}…)"
            )
            continue

        # Verify filename page number matches manifest page_id when named page_NNN.json
        m = re.search(r"page_(\d+)", Path(rel_path).name)
        if m and int(m.group(1)) != page_id:
            malformed_files.append(
                f"{fid} ({rel_path}: filename page {int(m.group(1))} != manifest page_id {page_id})"
            )
            continue

        try:
            payload = json.loads(raw_bytes.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            malformed_files.append(f"{fid} ({rel_path}: invalid JSON: {exc})")
            continue

        if not isinstance(payload, dict):
            malformed_files.append(f"{fid} ({rel_path}: top-level JSON must be an object)")
            continue

        # Check edition/source_id tags if embedded in page JSON
        if "source_id" in payload and payload["source_id"] != manifest_obj["source_id"]:
            wrong_edition_files.append(
                f"{fid} (source_id={payload['source_id']!r} != {manifest_obj['source_id']!r})"
            )
            continue
        if "edition" in payload and payload["edition"] != manifest_obj["edition"]:
            wrong_edition_files.append(
                f"{fid} (edition={payload['edition']!r} != {manifest_obj['edition']!r})"
            )
            continue

        entries_raw = payload.get("entries")
        if not isinstance(entries_raw, list):
            malformed_files.append(f"{fid} ({rel_path}: missing or non-list 'entries' field)")
            continue

        valid_entries: list[dict[str, Any]] = []
        file_bad = False
        for idx, entry in enumerate(entries_raw):
            if not isinstance(entry, dict):
                malformed_files.append(f"{fid} ({rel_path}: entry[{idx}] is not an object)")
                file_bad = True
                break
            if "headword" not in entry:
                malformed_files.append(f"{fid} ({rel_path}: entry[{idx}] missing 'headword' key)")
                file_bad = True
                break
            hw = entry.get("headword")
            if hw is None or (isinstance(hw, str) and not hw.strip()):
                # Ignored empty headword record, matching build_graph filter
                continue
            if not isinstance(hw, str):
                malformed_files.append(f"{fid} ({rel_path}: entry[{idx}] headword must be str, got {type(hw).__name__})")
                file_bad = True
                break
            eid = entry.get("entry_id")
            if not isinstance(eid, str) or not eid.strip():
                malformed_files.append(f"{fid} ({rel_path}: entry[{idx}] missing valid 'entry_id')")
                file_bad = True
                break
            rec_page = entry.get("page_number")
            if rec_page is not None and rec_page != page_id:
                malformed_files.append(
                    f"{fid} ({rel_path}: entry {eid!r} has page_number={rec_page}, expected {page_id})"
                )
                file_bad = True
                break
            if "edition" in entry and entry["edition"] != manifest_obj["edition"]:
                wrong_edition_files.append(
                    f"{fid} (entry {eid!r} edition={entry['edition']!r} != {manifest_obj['edition']!r})"
                )
                file_bad = True
                break
            if eid in seen_entry_ids:
                duplicate_entry_ids.append(eid)
            seen_entry_ids.add(eid)
            valid_entries.append(entry)

        if file_bad:
            continue

        if "entry_count" in fspec and len(valid_entries) != fspec["entry_count"]:
            malformed_files.append(
                f"{fid} ({rel_path}: entry count {len(valid_entries)} != expected {fspec['entry_count']})"
            )
            continue

        present_sections.add(section_id)
        validated_pages.append(
            ValidatedPage(
                file_id=fid,
                relative_path=rel_path,
                page_id=page_id,
                section_id=section_id,
                direction=direction,
                sha256=actual_sha,
                entries=valid_entries,
            )
        )

    # Check for unexpected page_*.json files in extracted_dir that aren't in the manifest
    unexpected_pages = sorted(
        p.relative_to(root).as_posix()
        for p in root.glob("page_*.json")
        if p.relative_to(root).as_posix() not in expected_rel_paths
    )

    required_sections = list(manifest_obj["expected_coverage"]["sections_required"])
    missing_sections = [s for s in required_sections if s not in present_sections]

    problems: list[str] = []
    if missing_sections:
        problems.append(f"missing required section(s): {missing_sections}")
    if missing_file_ids:
        preview_fids = missing_file_ids[:10]
        suffix = f" (+{len(missing_file_ids) - 10} more)" if len(missing_file_ids) > 10 else ""
        preview_pids = missing_page_ids[:10]
        problems.append(
            f"missing {len(missing_file_ids)} file(s) {preview_fids}{suffix} "
            f"(missing page IDs: {preview_pids}{suffix})"
        )
    if lfs_pointer_files:
        preview = lfs_pointer_files[:5]
        problems.append(
            f"{len(lfs_pointer_files)} unhydrated Git LFS pointer file(s): {preview}"
        )
    if corrupted_files:
        problems.append(f"SHA-256 mismatch on {len(corrupted_files)} file(s): {corrupted_files[:5]}")
    if wrong_edition_files:
        problems.append(f"edition/source mismatch: {wrong_edition_files[:5]}")
    if malformed_files:
        problems.append(f"malformed records: {malformed_files[:5]}")
    if duplicate_entry_ids:
        problems.append(f"duplicate entry_id(s): {sorted(set(duplicate_entry_ids))[:10]}")
    if unexpected_pages:
        problems.append(f"unexpected uninventoried page file(s) in input dir: {unexpected_pages[:5]}")

    if problems:
        raise SourceManifestError(
            f"Source preflight failed for {manifest_obj['source_id']!r} ({manifest_obj['edition']}): "
            + "; ".join(problems),
            missing_file_ids=missing_file_ids,
            missing_page_ids=missing_page_ids,
            missing_sections=missing_sections,
            duplicate_ids=sorted(set(duplicate_entry_ids)),
            corrupted_files=corrupted_files + lfs_pointer_files,
        )

    expected_raw = manifest_obj["expected_coverage"].get("expected_raw_entries")
    total_raw = sum(len(p.entries) for p in validated_pages)
    if expected_raw is not None and total_raw != expected_raw:
        raise SourceManifestError(
            f"Total validated entries ({total_raw}) != expected_coverage.expected_raw_entries ({expected_raw})"
        )

    validated_pages.sort(key=lambda p: (p.page_id, p.file_id))
    return PreflightResult(
        manifest=manifest_obj,
        source_id=manifest_obj["source_id"],
        edition=manifest_obj["edition"],
        approved_input_revision=manifest_obj["approved_input_revision"],
        bidirectional=bool(manifest_obj["expected_coverage"]["bidirectional"]),
        pages=validated_pages,
    )


def promote_staged_dir(staging_dir: Path, target_dir: Path, expected_files: list[str]) -> None:
    """Atomically promote validated staging outputs into target_dir without leaving partial or stale outputs."""
    missing = [name for name in expected_files if not (staging_dir / name).is_file()]
    if missing:
        raise SourceManifestError(f"Staging validation failed before promotion; missing staged outputs: {missing}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if target_dir.exists():
        backup_dir = Path(
            tempfile.mkdtemp(prefix=f".{target_dir.name}_backup_", dir=str(target_dir.parent))
        )
        shutil.rmtree(backup_dir)
        os.replace(target_dir, backup_dir)

    try:
        os.replace(staging_dir, target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
