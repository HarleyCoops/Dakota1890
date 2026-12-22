"""Tests for Task 6: LanguagePack contract supporting multiple distinct source
structures (bidirectional dictionaries + sparse one-way comparative wordlists)
with zero language-name branches in the shared core."""
from __future__ import annotations

import inspect
from pathlib import Path

from lexgym import contracts
from lexgym.packs.comparative_table import ComparativeTablePack
from lexgym.packs.riggs1890 import Riggs1890Pack
from lexgym.packs.watkins1865 import Watkins1865Pack
from tools.reproduce.driver import FIXTURE_DIR


def test_shared_core_has_no_language_name_branches():
    src = inspect.getsource(contracts).lower()
    for forbidden in ('"dakota"', "'dakota'", '"cree"', "'cree'", '"ktunaxa"', "'ktunaxa'", '"riggs"', '"watkins"'):
        assert forbidden not in src, f"Shared core contracts.py must not hardcode {forbidden}"


def test_riggs_pack_compiles_fixture_through_shared_pipeline(tmp_path: Path):
    pack = Riggs1890Pack()
    caps = pack.capabilities()
    assert caps.pack_id == "riggs1890"
    assert "indigenous_to_gloss" in caps.source_directions
    assert "gloss_to_indigenous" in caps.source_directions
    assert set(caps.supported_tasks) == {
        "gloss",
        "en_to_dak",
        "syllabify",
        "pos",
        "inflect",
        "root",
        "lookup_gloss",
        "lookup_root_gloss",
    }
    assert caps.unsupported_tasks == {}

    result = contracts.run_shared_pipeline(
        pack=pack,
        extracted_dir=FIXTURE_DIR / "extracted",
        manifest_path=FIXTURE_DIR / "manifest.json",
        out_dir=tmp_path / "riggs_out",
        policy_path=FIXTURE_DIR / "policy.json",
    )
    assert result["status"] == "PASS"
    assert result["pack_id"] == "riggs1890"
    assert result["units_count"] == 31
    assert result["supported_task_counts"]["gloss"] > 0
    assert result["supported_task_counts"]["en_to_dak"] > 0
    assert result["unsupported_tasks"] == {}


def test_watkins1865_pack_handles_cree_structure_and_multi_reference_variants(tmp_path: Path):
    pack = Watkins1865Pack()
    caps = pack.capabilities()
    assert caps.pack_id == "watkins1865"
    assert "syllabify" in caps.unsupported_tasks
    assert caps.unsupported_tasks["syllabify"]["status"] == "N/A"
    assert caps.unsupported_tasks["syllabify"]["reason"]

    # Build a small Watkins 1865 fixture (Part I English->Cree, Part II Cree->English, multi-variant)
    ext = tmp_path / "cree_ext"
    ext.mkdir()
    p29 = ext / "page_029.json"
    p29.write_text(
        '{"entries": [{"entry_id": "w_p029_e1", "headword": "dog", "part_of_speech": "n.", '
        '"definition_primary": "atim; atimosis", "page_number": 29, "source_image": "watkins_029.png"}]}\n',
        encoding="utf-8",
    )
    p212 = ext / "page_212.json"
    p212.write_text(
        '{"entries": [{"entry_id": "w_p212_e1", "headword": "atim", "part_of_speech": "n. an.", '
        '"definition_primary": "a dog", "page_number": 212, "source_image": "watkins_212.png"}, '
        '{"entry_id": "w_p212_e2", "headword": "nipiy", "part_of_speech": "n. in.", '
        '"definition_primary": "water", "page_number": 212, "source_image": "watkins_212.png"}]}\n',
        encoding="utf-8",
    )
    import hashlib, json
    manifest = {
        "schema_version": "1.0",
        "source_id": "watkins1865_fixture",
        "edition": "Rev. E. A. Watkins, A Dictionary of the Cree Language (1865, synthetic fixture)",
        "approved_input_revision": "watkins-fixture-v1",
        "permitted_processing": ["local_display", "evaluation", "training", "export"],
        "sections": [
            {"section_id": "english_to_cree", "direction": "gloss_to_indigenous", "start_page": 29, "end_page": 29},
            {"section_id": "cree_to_english", "direction": "indigenous_to_gloss", "start_page": 212, "end_page": 212},
        ],
        "expected_coverage": {
            "total_files": 2,
            "page_ids": [29, 212],
            "sections_required": ["english_to_cree", "cree_to_english"],
            "bidirectional": True,
        },
        "files": [
            {"file_id": "w_p029", "relative_path": "page_029.json", "page_id": 29, "section_id": "english_to_cree", "direction": "gloss_to_indigenous", "sha256": hashlib.sha256(p29.read_bytes()).hexdigest()},
            {"file_id": "w_p212", "relative_path": "page_212.json", "page_id": 212, "section_id": "cree_to_english", "direction": "indigenous_to_gloss", "sha256": hashlib.sha256(p212.read_bytes()).hexdigest()},
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    result = contracts.run_shared_pipeline(
        pack=pack,
        extracted_dir=ext,
        manifest_path=mpath,
        out_dir=tmp_path / "cree_out",
    )
    assert result["status"] == "PASS"
    assert result["pack_id"] == "watkins1865"
    assert result["supported_task_counts"]["gloss"] >= 1
    assert result["unsupported_tasks"]["syllabify"]["status"] == "N/A"
    # Multi-reference verification: both atim and atimosis accepted without penalizing valid variant
    score_val, ledger = pack.score_task(
        {"task": "gloss_to_indigenous", "answer": "atim", "accepted": ["atim", "atimosis"]},
        "ANSWER: atimosis",
    )
    assert score_val == 1.0 and ledger["exact"] == 1.0


def test_sparse_comparative_table_pack_handles_missing_cells_and_distinct_varieties(tmp_path: Path):
    """Sparse multi-column comparative wordlist (Tolmie & Dawson 1884 format):
    must keep varieties distinct, never invent reverse witnesses, and report unsupported tasks as N/A."""
    pack = ComparativeTablePack()
    caps = pack.capabilities()
    assert caps.pack_id == "comparative_table"
    assert caps.source_directions == ("comparative_table",)
    assert caps.unsupported_tasks["en_to_dak"]["status"] == "N/A"
    assert caps.unsupported_tasks["syllabify"]["status"] == "N/A"

    import hashlib, json
    ext = tmp_path / "dawson_ext"
    ext.mkdir()
    p1 = ext / "page_001.json"
    p1.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "entry_id": "td1884_row_001",
                        "headword": "water",
                        "page_number": 1,
                        "source_image": "td1884_p001.jpg",
                        "columns": {
                            "Upper Kootanie (1884 label)": {"form": "wū-ū'", "uncertain": False},
                            "Lower Kootanie (1884 label)": {"form": None, "uncertain": True},
                        },
                    },
                    {
                        "entry_id": "td1884_row_002",
                        "headword": "fire",
                        "page_number": 1,
                        "source_image": "td1884_p001.jpg",
                        "columns": {
                            "Upper Kootanie (1884 label)": {"form": "ā-kīŋ-kō'-kō", "uncertain": True},
                            "Lower Kootanie (1884 label)": {"form": "ā-kīn-kō'-kō", "uncertain": False},
                        },
                    },
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "1.0",
        "source_id": "dawson1884_fixture",
        "edition": "Tolmie & Dawson (1884) Comparative Vocabularies — Synthetic Sparse Table Fixture",
        "approved_input_revision": "td1884-fixture-v1",
        "permitted_processing": ["local_display", "evaluation"],
        "sections": [
            {"section_id": "comparative_wordlist", "direction": "comparative_table", "start_page": 1, "end_page": 1}
        ],
        "expected_coverage": {
            "total_files": 1,
            "page_ids": [1],
            "sections_required": ["comparative_wordlist"],
            "bidirectional": False,
        },
        "files": [
            {
                "file_id": "td1884_p001",
                "relative_path": "page_001.json",
                "page_id": 1,
                "section_id": "comparative_wordlist",
                "direction": "comparative_table",
                "sha256": hashlib.sha256(p1.read_bytes()).hexdigest(),
            }
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    result = contracts.run_shared_pipeline(
        pack=pack,
        extracted_dir=ext,
        manifest_path=mpath,
        out_dir=tmp_path / "dawson_out",
    )
    assert result["status"] == "PASS"
    assert result["units_count"] == 3  # 1 missing cell explicitly excluded from attested forms, recorded in missing_cells
    assert result["extra"]["missing_cells"] == 1
    assert set(result["extra"]["varieties"]) == {"Upper Kootanie (1884 label)", "Lower Kootanie (1884 label)"}
    assert result["unsupported_tasks"]["inflect"]["status"] == "N/A"
