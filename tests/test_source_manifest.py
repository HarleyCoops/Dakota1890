"""Tests for trusted source manifest preflight validation before graph output writes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from lexgym import build_graph
from lexgym.source_manifest import (
    DEFAULT_RIGGS_MANIFEST,
    SourceManifestError,
    load_manifest,
    preflight_extracted_dir,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_page(directory: Path, page_num: int, entries: list[dict], **extra) -> tuple[str, str]:
    rel_path = f"page_{page_num:03d}.json"
    payload: dict = {
        "page_metadata": {"columns": 2, "page_number": page_num},
        "entries": entries,
        **extra,
    }
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    target = directory / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return rel_path, _sha256_bytes(raw)


def _sample_bidirectional_fixture(base_dir: Path) -> tuple[Path, Path]:
    """Build a small independently inventoried bidirectional fixture and manifest."""
    extracted = base_dir / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)

    p95_rel, p95_sha = _write_page(
        extracted,
        95,
        [
            {
                "entry_id": "page_095_entry_001",
                "headword": "a-ba'-hda",
                "part_of_speech": "v. a.",
                "definition_primary": "to shave off with a knife",
                "inflected_forms": ["awabahda"],
                "derived_from": None,
                "see_also": [],
                "page_number": 95,
                "source_image": "riggs_0095.jpg",
                "confidence": 0.98,
            }
        ],
    )
    p96_rel, p96_sha = _write_page(
        extracted,
        96,
        [
            {
                "entry_id": "page_096_entry_001",
                "headword": "śuŋ'-ka",
                "part_of_speech": "n.",
                "definition_primary": "dog",
                "inflected_forms": [],
                "derived_from": None,
                "see_also": [],
                "page_number": 96,
                "source_image": "riggs_0096.jpg",
                "confidence": 0.99,
            }
        ],
    )
    p97_rel, p97_sha = _write_page(
        extracted,
        97,
        [
            {
                "entry_id": "page_097_entry_001",
                "headword": "ma-to'",
                "part_of_speech": "n.",
                "definition_primary": "bear",
                "inflected_forms": [],
                "derived_from": None,
                "see_also": [],
                "page_number": 97,
                "source_image": "riggs_0097.jpg",
                "confidence": 0.99,
            }
        ],
    )
    p371_rel, p371_sha = _write_page(
        extracted,
        371,
        [
            {
                "entry_id": "page_371_entry_001",
                "headword": "dog",
                "part_of_speech": "n.",
                "definition_primary": "śuŋka",
                "inflected_forms": [],
                "derived_from": None,
                "see_also": [],
                "page_number": 371,
                "source_image": "riggs_0371.jpg",
                "confidence": 0.99,
            }
        ],
    )

    manifest = {
        "schema_version": "1.0",
        "manifest_id": "fixture-riggs1890-bidirectional-v1",
        "source_id": "riggs1890",
        "edition": "Riggs 1890 — A Dakota-English Dictionary (synthetic test inventory)",
        "approved_input_revision": "fixture-rev-0001",
        "permitted_processing": ["local_display", "evaluation", "training", "export"],
        "sections": [
            {
                "section_id": "dakota_to_english",
                "direction": "indigenous_to_gloss",
                "start_page": 95,
                "end_page": 97,
            },
            {
                "section_id": "english_to_dakota",
                "direction": "gloss_to_indigenous",
                "start_page": 371,
                "end_page": 371,
            },
        ],
        "expected_coverage": {
            "total_files": 4,
            "page_ids": [95, 96, 97, 371],
            "sections_required": ["dakota_to_english", "english_to_dakota"],
            "bidirectional": True,
            "english_start_page": 371,
        },
        "files": [
            {
                "file_id": "riggs1890_p095",
                "relative_path": p95_rel,
                "page_id": 95,
                "section_id": "dakota_to_english",
                "direction": "indigenous_to_gloss",
                "sha256": p95_sha,
            },
            {
                "file_id": "riggs1890_p096",
                "relative_path": p96_rel,
                "page_id": 96,
                "section_id": "dakota_to_english",
                "direction": "indigenous_to_gloss",
                "sha256": p96_sha,
            },
            {
                "file_id": "riggs1890_p097",
                "relative_path": p97_rel,
                "page_id": 97,
                "section_id": "dakota_to_english",
                "direction": "indigenous_to_gloss",
                "sha256": p97_sha,
            },
            {
                "file_id": "riggs1890_p371",
                "relative_path": p371_rel,
                "page_id": 371,
                "section_id": "english_to_dakota",
                "direction": "gloss_to_indigenous",
                "sha256": p371_sha,
            },
        ],
    }
    manifest_path = base_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return extracted, manifest_path


def test_default_riggs_manifest_covers_095_to_430_with_371_split():
    """Verify the bundled Riggs 1890 manifest enforces pages 095–430 inclusive and English at 371."""
    manifest = load_manifest(DEFAULT_RIGGS_MANIFEST)
    assert manifest["source_id"] == "riggs1890"
    cov = manifest["expected_coverage"]
    assert cov["total_files"] == 336
    assert cov["page_ids"] == list(range(95, 431))
    assert cov["english_start_page"] == 371
    assert cov["bidirectional"] is True

    dak_pages = [f["page_id"] for f in manifest["files"] if f["section_id"] == "dakota_to_english"]
    eng_pages = [f["page_id"] for f in manifest["files"] if f["section_id"] == "english_to_dakota"]
    assert dak_pages == list(range(95, 371))
    assert eng_pages == list(range(371, 431))


def test_missing_reverse_section_fails_before_write(tmp_path: Path):
    """When the reverse section (e.g. page 371+) is missing, build() must fail BEFORE writing outputs."""
    extracted, manifest_path = _sample_bidirectional_fixture(tmp_path)
    (extracted / "page_371.json").unlink()

    out_dir = tmp_path / "out_graph"
    with pytest.raises(SourceManifestError) as exc_info:
        build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=manifest_path)

    err = exc_info.value
    assert "english_to_dakota" in err.missing_sections
    assert "riggs1890_p371" in err.missing_file_ids
    assert 371 in err.missing_page_ids
    assert not out_dir.exists()


def test_empty_inputs_fail_before_write(tmp_path: Path):
    _, manifest_path = _sample_bidirectional_fixture(tmp_path)
    empty_dir = tmp_path / "empty_extracted"
    empty_dir.mkdir()
    out_dir = tmp_path / "out_graph"

    with pytest.raises(SourceManifestError) as exc_info:
        build_graph.build(empty_dir, out_dir, english_start_page=371, manifest_path=manifest_path)

    err = exc_info.value
    assert "empty" in str(err).lower()
    assert err.missing_page_ids == [95, 96, 97, 371]
    assert not out_dir.exists()


def test_missing_middle_page_fails_with_page_id_and_preserves_not_stale_output(tmp_path: Path):
    extracted, manifest_path = _sample_bidirectional_fixture(tmp_path)
    (extracted / "page_096.json").unlink()

    out_dir = tmp_path / "out_graph"
    with pytest.raises(SourceManifestError) as exc_info:
        build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=manifest_path)

    err = exc_info.value
    assert "riggs1890_p096" in err.missing_file_ids
    assert 96 in err.missing_page_ids
    assert not out_dir.exists()


def test_duplicate_ids_fail_in_manifest_and_entries(tmp_path: Path):
    # Case 1: duplicate entry_id across pages
    extracted, manifest_path = _sample_bidirectional_fixture(tmp_path)
    p96_rel, p96_sha = _write_page(
        extracted,
        96,
        [
            {
                "entry_id": "page_095_entry_001",  # collides with page 95!
                "headword": "śuŋ'-ka",
                "part_of_speech": "n.",
                "definition_primary": "dog",
                "page_number": 96,
                "source_image": "riggs_0096.jpg",
            }
        ],
    )
    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    for f in mdata["files"]:
        if f["page_id"] == 96:
            f["sha256"] = p96_sha
    manifest_path.write_text(json.dumps(mdata, indent=2), encoding="utf-8")

    out_dir = tmp_path / "out_graph"
    with pytest.raises(SourceManifestError) as exc_info:
        build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=manifest_path)
    assert "page_095_entry_001" in exc_info.value.duplicate_ids
    assert not out_dir.exists()

    # Case 2: duplicate file_id inside manifest itself
    mdata["files"][1]["file_id"] = mdata["files"][0]["file_id"]
    with pytest.raises(SourceManifestError) as exc_info2:
        preflight_extracted_dir(extracted, mdata)
    assert mdata["files"][0]["file_id"] in exc_info2.value.duplicate_ids


def test_malformed_records_and_invalid_json_fail(tmp_path: Path):
    extracted, manifest_path = _sample_bidirectional_fixture(tmp_path)
    # Write a page where 'entries' is not a list, updating hash in manifest so record validation triggers
    bad_bytes = b'{"page_metadata": {}, "entries": "not-a-list"}\n'
    (extracted / "page_096.json").write_bytes(bad_bytes)
    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    for f in mdata["files"]:
        if f["page_id"] == 96:
            f["sha256"] = _sha256_bytes(bad_bytes)

    out_dir = tmp_path / "out_graph"
    with pytest.raises(SourceManifestError, match="malformed records"):
        build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=mdata)
    assert not out_dir.exists()


def test_wrong_edition_fails(tmp_path: Path):
    extracted, manifest_path = _sample_bidirectional_fixture(tmp_path)
    (extracted / "edition.json").write_text(
        json.dumps({"source_id": "watkins1865", "edition": "Watkins 1865 Cree Dictionary"}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_graph"
    with pytest.raises(SourceManifestError, match="Wrong source_id"):
        build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=manifest_path)
    assert not out_dir.exists()


def test_altered_bytes_and_lfs_pointer_fail(tmp_path: Path):
    extracted, manifest_path = _sample_bidirectional_fixture(tmp_path)
    out_dir = tmp_path / "out_graph"

    # 1. Altered bytes (flipped definition)
    p96 = extracted / "page_096.json"
    orig = p96.read_bytes()
    p96.write_bytes(orig.replace(b'"dog"', b'"cat"'))
    with pytest.raises(SourceManifestError) as exc_info:
        build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=manifest_path)
    assert exc_info.value.corrupted_files
    assert not out_dir.exists()

    # 2. Unhydrated Git LFS pointer file
    p96.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:197dd42054e249bc56472bfe3d3f0216b90ed3262498363f0ea25a1d4d5a1098\n"
        b"size 56315\n"
    )
    with pytest.raises(SourceManifestError, match="Git LFS pointer"):
        build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=manifest_path)
    assert not out_dir.exists()


def test_legitimate_one_way_vocabulary_succeeds_without_imposing_bidirectionality(tmp_path: Path):
    """A one-way vocabulary with bidirectional=False must pass preflight and build cleanly."""
    extracted = tmp_path / "one_way_extracted"
    p1_rel, p1_sha = _write_page(
        extracted,
        1,
        [
            {
                "entry_id": "vocab_p001_e001",
                "headword": "a-ba'-hda",
                "part_of_speech": "v. a.",
                "definition_primary": "to shave off",
                "inflected_forms": ["awabahda"],
                "derived_from": None,
                "see_also": [],
                "page_number": 1,
                "source_image": "vocab_0001.jpg",
                "confidence": 0.99,
            },
            {
                "entry_id": "vocab_p001_e002",
                "headword": "a-ba'-hda-hda",
                "part_of_speech": "v. red.",
                "definition_primary": "to shave off repeatedly",
                "inflected_forms": [],
                "derived_from": "abahda",
                "see_also": [],
                "page_number": 1,
                "source_image": "vocab_0001.jpg",
                "confidence": 0.99,
            },
        ],
    )

    one_way_manifest = {
        "schema_version": "1.0",
        "manifest_id": "fixture-one-way-wordlist-v1",
        "source_id": "fixture_one_way_1884",
        "edition": "Synthetic One-Way Comparative Wordlist (1884)",
        "approved_input_revision": "fixture-oneway-0001",
        "permitted_processing": ["local_display", "evaluation"],
        "sections": [
            {
                "section_id": "wordlist_only",
                "direction": "indigenous_to_gloss",
                "start_page": 1,
                "end_page": 1,
            }
        ],
        "expected_coverage": {
            "total_files": 1,
            "page_ids": [1],
            "sections_required": ["wordlist_only"],
            "bidirectional": False,
        },
        "files": [
            {
                "file_id": "oneway_p001",
                "relative_path": p1_rel,
                "page_id": 1,
                "section_id": "wordlist_only",
                "direction": "indigenous_to_gloss",
                "sha256": p1_sha,
            }
        ],
    }

    out_dir = tmp_path / "one_way_graph"
    report = build_graph.build(extracted, out_dir, english_start_page=None, manifest_path=one_way_manifest)
    assert report["dakota_entries"] == 2
    assert report.get("english_entries", 0) == 0
    assert (out_dir / "_build_success.json").is_file()
    assert (out_dir / "dakota_entries.jsonl").is_file()
    assert (out_dir / "english_entries.jsonl").read_text(encoding="utf-8") == ""


def test_staging_promotion_replaces_cleanly_and_leaves_no_partial_dirs(tmp_path: Path):
    extracted, manifest_path = _sample_bidirectional_fixture(tmp_path)
    out_dir = tmp_path / "out_graph"
    report = build_graph.build(extracted, out_dir, english_start_page=371, manifest_path=manifest_path)
    assert report["dakota_entries"] == 3
    assert report["english_entries"] == 1
    assert report["dakota_attested_twice"] == 1
    assert (out_dir / "_build_success.json").is_file()
    # Ensure no leftover staging or backup sibling directories remain
    leftovers = [p.name for p in tmp_path.iterdir() if ".out_graph_" in p.name]
    assert leftovers == []
