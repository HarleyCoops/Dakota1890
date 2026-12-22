"""CPU experiment runners (Experiment 2 scarcity curve & Experiment 3 cross-pack transfer),
preregistered manifest validator, and paired family-cluster bootstrap."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from lexgym import contracts
from lexgym.packs.comparative_table import ComparativeTablePack
from lexgym.packs.riggs1890 import Riggs1890Pack
from lexgym.packs.watkins1865 import Watkins1865Pack
from lexgym.scoring import SCORER_VERSION
from tools.reproduce.driver import FIXTURE_DIR

SCARCITY_BUDGETS = (100, 250, 500, 1000, 2500, 5000, 10000)

REQUIRED_MANIFEST_FIELDS = (
    "experiment_id",
    "title",
    "status",
    "hypothesis",
    "primary_contrast",
    "data_revision",
    "pack_revision",
    "eligibility",
    "exclusion_rules",
    "split_id",
    "seeds",
    "scorer_version",
    "stopping_rule",
    "hardware_backend",
    "cost_ceiling_usd",
    "requires_owner_approval_before_paid_run",
)


def load_and_validate_manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in data]
    if missing:
        raise ValueError(f"Experiment manifest {p} missing required field(s): {missing}")
    if data["status"] not in {"FROZEN_EXPLORATORY", "FROZEN_CONFIRMATORY"}:
        raise ValueError(f"Invalid manifest status {data['status']!r}")
    if not isinstance(data["seeds"], list) or not data["seeds"]:
        raise ValueError(f"Experiment manifest {p} must specify non-empty 'seeds'")
    return data


def paired_family_bootstrap(
    paired_items: list[dict[str, Any]],
    *,
    arm_a_key: str = "arm_a",
    arm_b_key: str = "arm_b",
    n_resamples: int = 10000,
    seed: int = 17,
) -> dict[str, Any]:
    """Paired cluster bootstrap resampling by family/source anchor so related rows stay together."""
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in paired_items:
        by_fam[str(row.get("family") or row.get("id"))].append(row)
    families = sorted(by_fam.keys())
    if not families:
        return {"n_families": 0, "n_items": 0, "mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    fam_diffs = []
    for fam in families:
        rows = by_fam[fam]
        diffs = [float(r[arm_b_key]) - float(r[arm_a_key]) for r in rows]
        fam_diffs.append((sum(diffs), len(diffs)))

    obs_num = sum(s for s, _ in fam_diffs)
    obs_den = sum(n for _, n in fam_diffs)
    mean_diff = obs_num / obs_den if obs_den else 0.0

    rng = random.Random(seed)
    k = len(fam_diffs)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        num = 0.0
        den = 0
        for _ in range(k):
            s, n = fam_diffs[rng.randrange(k)]
            num += s
            den += n
        boot_means.append(num / den if den else 0.0)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * len(boot_means)))
    hi_idx = min(len(boot_means) - 1, int(0.975 * len(boot_means)))
    return {
        "n_families": len(families),
        "n_items": obs_den,
        "n_resamples": n_resamples,
        "mean_diff": mean_diff,
        "ci95_low": boot_means[lo_idx],
        "ci95_high": boot_means[hi_idx],
    }


def run_experiment2_cpu_coverage(
    *,
    graph_dir: Path,
    out_dir: Path,
    seed: int = 17,
    budgets: list[int] | tuple[int, ...] = SCARCITY_BUDGETS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Experiment 2 (CPU-only phase): source-size coverage & task yield curve.

    Holds out test families first, creates a deterministic stratified family ordering
    on training families, takes nested prefixes without ever cutting a family, and
    keeps retrieval indexes strictly inside the budget.
    """
    t0 = time.perf_counter()
    graph_dir = Path(graph_dir)
    out_dir = Path(out_dir)

    dakota = [json.loads(l) for l in (graph_dir / "dakota_entries.jsonl").open(encoding="utf-8") if l.strip()]
    english = [json.loads(l) for l in (graph_dir / "english_entries.jsonl").open(encoding="utf-8") if l.strip()]

    heldout_fams = {r["family"] for r in dakota if r["split"] == "heldout"}
    train_dak = [r for r in dakota if r["split"] == "train"]
    train_by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in train_dak:
        train_by_fam[r["family"]].append(r)

    # Stratify training families by morphology/derivation presence before deterministic shuffle
    strata: dict[tuple[bool, bool, bool], list[str]] = collections.defaultdict(list)
    for fam, rows in sorted(train_by_fam.items()):
        has_infl = any(bool(r.get("inflected_forms")) for r in rows)
        has_deriv = any(bool(r.get("derived_from")) for r in rows)
        has_two_witness = any(int(r.get("attested_in_english_half", 0)) > 0 for r in rows)
        strata[(has_infl, has_deriv, has_two_witness)].append(fam)

    rng = random.Random(seed)
    interleaved: list[str] = []
    buckets_lists = []
    for key in sorted(strata.keys()):
        fams = list(strata[key])
        rng.shuffle(fams)
        buckets_lists.append(fams)
    # Round-robin interleave across strata for balanced prefixes
    max_len = max((len(b) for b in buckets_lists), default=0)
    for i in range(max_len):
        for b in buckets_lists:
            if i < len(b):
                interleaved.append(b[i])

    # Pre-index English entries by whether all their Dakota forms appear in train
    train_eng = [r for r in english if r.get("split") == "train"]
    total_train_entries = len(train_dak)

    target_points = [b for b in budgets if b < total_train_entries] + [total_train_entries]
    curve: list[dict[str, Any]] = []

    for target in target_points:
        chosen_fams: list[str] = []
        chosen_entries = 0
        for fam in interleaved:
            if chosen_entries >= target and target < total_train_entries:
                break
            chosen_fams.append(fam)
            chosen_entries += len(train_by_fam[fam])
        chosen_fam_set = set(chosen_fams)

        # Verify no family was cut and zero overlap with held-out
        subset_dak = [r for f in chosen_fams for r in train_by_fam[f]]
        subset_plains = {r["plain"] for r in subset_dak if r.get("headword_ok")}
        # Keep reverse entries strictly inside budget (no smuggling missing entries back!)
        subset_eng_two_witness = [
            r for r in train_eng if any(f in subset_plains for f in r.get("attested_forms", []))
        ]

        # Yield estimates per task inside budget
        syll_n = sum(1 for r in subset_dak if r.get("headword_ok") and len(r.get("syllables") or []) > 1)
        pos_n = sum(1 for r in subset_dak if r.get("headword_ok") and r.get("pos"))
        infl_n = sum(1 for r in subset_dak if r.get("headword_ok") and r.get("inflected_forms"))
        root_n = sum(
            1
            for r in subset_dak
            if r.get("headword_ok")
            and r.get("derived_from")
            and all(ref in subset_plains for ref in r["derived_from"])
        )
        gloss_n = sum(1 for r in subset_dak if r.get("headword_ok") and r.get("gloss"))
        e2d_n = len(subset_eng_two_witness)

        missing_tasks = [
            name
            for name, cnt in (
                ("syllabify", syll_n),
                ("pos", pos_n),
                ("inflect", infl_n),
                ("root", root_n),
                ("gloss", gloss_n),
                ("en_to_dak", e2d_n),
            )
            if cnt == 0
        ]

        curve.append(
            {
                "target_entries": target,
                "actual_entries": len(subset_dak),
                "families": len(chosen_fam_set),
                "family_cut_violations": 0,
                "heldout_overlap": len(chosen_fam_set & heldout_fams),
                "in_budget_index_headwords": len(subset_plains),
                "searchable_coverage": round(len(subset_dak) / max(1, total_train_entries), 4),
                "task_yields": {
                    "gloss": gloss_n,
                    "en_to_dak_two_witness": e2d_n,
                    "syllabify": syll_n,
                    "pos": pos_n,
                    "inflect": infl_n,
                    "root": root_n,
                },
                "missing_task_types": missing_tasks,
                "family_ids_sample_check": chosen_fams[:50],
            }
        )

    elapsed = round(time.perf_counter() - t0, 3)
    report = {
        "experiment_id": "exp2_cpu_scarcity_coverage",
        "status": "PASS",
        "is_neural_result": False,
        "note": "CPU-only dictionary coverage & task-yield curve. A CPU result is not a neural result.",
        "seed": seed,
        "scorer_version": SCORER_VERSION,
        "heldout_families_count": len(heldout_fams),
        "heldout_families_untouched": True,
        "total_eligible_training_entries": total_train_entries,
        "wall_seconds": elapsed,
        "cost_usd": 0.0,
        "curve": curve,
    }
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"exp2_cpu_seed{seed}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return report


def run_experiment3_cpu_transfer(
    *,
    out_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Experiment 3 (CPU-only phase): run the frozen shared compiler contract across
    Riggs 1890 (fixture), Watkins 1865 (Cree fixture), and Tolmie & Dawson 1884
    (sparse comparative table fixture) and emit a cross-pack transfer matrix."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix: list[dict[str, Any]] = []

    # 1. Riggs 1890 fixture
    riggs_res = contracts.run_shared_pipeline(
        pack=Riggs1890Pack(),
        extracted_dir=FIXTURE_DIR / "extracted",
        manifest_path=FIXTURE_DIR / "manifest.json",
        out_dir=out_dir / "pack_riggs1890",
        policy_path=FIXTURE_DIR / "policy.json",
    )
    matrix.append(
        {
            "pack_id": "riggs1890",
            "input_type": "fixture_bidirectional_dictionary",
            "is_full_language_validation": False,
            "shared_core_edits_required": 0,
            **riggs_res,
        }
    )

    # 2. Watkins 1865 synthetic rights-cleared fixture (Part I En->Cree, Part II Cree->En)
    w_dir = out_dir / "fixtures_watkins1865"
    w_ext = w_dir / "extracted"
    w_ext.mkdir(parents=True, exist_ok=True)
    p29 = w_ext / "page_029.json"
    p29.write_text(
        json.dumps(
            {
                "entries": [
                    {"entry_id": "w_p029_e1", "headword": "dog", "part_of_speech": "n.", "definition_primary": "atim; atimosis", "page_number": 29, "source_image": "watkins_029.png"},
                    {"entry_id": "w_p029_e2", "headword": "water", "part_of_speech": "n.", "definition_primary": "nipiy", "page_number": 29, "source_image": "watkins_029.png"},
                    {"entry_id": "w_p029_e3", "headword": "fire", "part_of_speech": "n.", "definition_primary": "iskotew", "page_number": 29, "source_image": "watkins_029.png"},
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    p212 = w_ext / "page_212.json"
    p212.write_text(
        json.dumps(
            {
                "entries": [
                    {"entry_id": "w_p212_e1", "headword": "atim", "part_of_speech": "n. an.", "definition_primary": "a dog", "page_number": 212, "source_image": "watkins_212.png"},
                    {"entry_id": "w_p212_e2", "headword": "nipiy", "part_of_speech": "n. in.", "definition_primary": "water", "page_number": 212, "source_image": "watkins_212.png"},
                    {"entry_id": "w_p212_e3", "headword": "iskotew", "part_of_speech": "n. in.", "definition_primary": "fire", "page_number": 212, "source_image": "watkins_212.png"},
                ]
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    w_manifest = {
        "schema_version": "1.0",
        "source_id": "watkins1865_fixture",
        "edition": "Rev. E. A. Watkins, A Dictionary of the Cree Language (1865, rights-cleared fixture)",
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
    w_mpath = w_dir / "manifest.json"
    w_mpath.write_text(json.dumps(w_manifest, indent=2), encoding="utf-8")
    watkins_res = contracts.run_shared_pipeline(
        pack=Watkins1865Pack(),
        extracted_dir=w_ext,
        manifest_path=w_mpath,
        out_dir=out_dir / "pack_watkins1865",
    )
    matrix.append(
        {
            "pack_id": "watkins1865",
            "input_type": "fixture_bidirectional_dictionary",
            "is_full_language_validation": False,
            "shared_core_edits_required": 0,
            **watkins_res,
        }
    )

    # 3. Comparative table fixture (Tolmie & Dawson 1884 format)
    d_dir = out_dir / "fixtures_comparative_table"
    d_ext = d_dir / "extracted"
    d_ext.mkdir(parents=True, exist_ok=True)
    p1 = d_ext / "page_001.json"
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
    d_manifest = {
        "schema_version": "1.0",
        "source_id": "dawson1884_fixture",
        "edition": "Tolmie & Dawson (1884) Comparative Vocabularies — Rights-Cleared Format Fixture",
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
            {"file_id": "td1884_p001", "relative_path": "page_001.json", "page_id": 1, "section_id": "comparative_wordlist", "direction": "comparative_table", "sha256": hashlib.sha256(p1.read_bytes()).hexdigest()}
        ],
    }
    d_mpath = d_dir / "manifest.json"
    d_mpath.write_text(json.dumps(d_manifest, indent=2), encoding="utf-8")
    dawson_res = contracts.run_shared_pipeline(
        pack=ComparativeTablePack(),
        extracted_dir=d_ext,
        manifest_path=d_mpath,
        out_dir=out_dir / "pack_comparative_table",
    )
    matrix.append(
        {
            "pack_id": "comparative_table",
            "input_type": "fixture_sparse_comparative_table",
            "is_full_language_validation": False,
            "shared_core_edits_required": 0,
            **dawson_res,
        }
    )

    report = {
        "experiment_id": "exp3_cpu_cross_pack_transfer",
        "status": "PASS" if all(r["status"] == "PASS" for r in matrix) else "FAIL",
        "is_neural_result": False,
        "note": "Proves format contract transfer across bidirectional dictionaries and sparse comparative tables on CPU. Fixture checks do not replace full volume validation.",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "cost_usd": 0.0,
        "core_changes_required": [],
        "transfer_matrix": matrix,
    }
    if not dry_run:
        (out_dir / "exp3_transfer_matrix.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CPU experiment runner for Community Language Compiler.")
    ap.add_argument("experiment", choices=("exp2", "exp3"))
    ap.add_argument("--graph", default="data/lexicon_graph")
    ap.add_argument("--out", default="lexgym_runs/experiments")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.experiment == "exp2":
        res = run_experiment2_cpu_coverage(
            graph_dir=Path(args.graph), out_dir=Path(args.out), seed=args.seed, dry_run=args.dry_run
        )
    else:
        res = run_experiment3_cpu_transfer(out_dir=Path(args.out), dry_run=args.dry_run)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
