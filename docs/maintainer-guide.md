# Maintainer & Language-Pack Author Guide

This guide explains how to maintain the Community Language Compiler and add a new
language or archival format without editing the shared core.

## 1. Architecture Boundaries

| Layer | Modules | Rule |
|---|---|---|
| **Shared Core** | `lexgym/source_manifest.py`, `lexgym/contracts.py`, `lexgym/policy.py`, `lexgym/lineage.py`, `tools/reproduce/` | **Zero language-name branches.** Operates solely through `LanguagePack`, trusted source manifests, and denied-by-default policies. |
| **Language Packs** | `lexgym/packs/riggs1890/`, `lexgym/packs/watkins1865/`, `lexgym/packs/comparative_table/` | Owns edition boundaries, orthography normalization, POS labels, prompts, morphology/accepted forms, family grouping, and capability declarations. |
| **Local Reviewer & Inference** | `reviewer/store.py`, `reviewer/inference.py`, `reviewer/server.py`, `reviewer/static/index.html` | Pure Python stdlib HTTP server + offline Level 1 grounded baseline + optional OpenAI-compatible endpoint adapter. |

## 2. Adding a New Language Pack

Implement a class conforming to `lexgym.contracts.LanguagePack`:

1. `capabilities() -> PackCapabilities`: declare `pack_id`, `edition`, `source_directions`,
   `supported_tasks`, and `unsupported_tasks` (each mapped to `{"status": "N/A", "reason": "..."}` —
   never `0.0`).
2. `ingest_pages(preflight: PreflightResult) -> tuple[list[LexicalUnit], dict]`: parse validated
   page records into `LexicalUnit` instances keeping `raw_headword` distinct from `normalized_headword`
   and attaching an explicit `EvidenceRecord` (`ATTESTED`, `CORROBORATED`, `UNVERIFIED`, etc.).
3. `group_families(units: list[LexicalUnit]) -> None`: assign deterministic `family` keys so
   derived words, homographs, or comparative dialect rows stay together across train/heldout splits.
4. `generate_tasks(units: list[LexicalUnit], *, seed: int = 42) -> list[dict]`: emit only
   tasks declared in `supported_tasks`, partitioning families BEFORE any paraphrasing or replay.
5. `score_task(task: dict, completion: str) -> tuple[float, dict[str, float]]`: deterministic
   scoring with explicit ledger components (no LLM judge).

### Required Checklist for a New Pack

- [ ] Trusted versioned source manifest (`schema_version: "1.0"`) built from an independently
      checked inventory (never generated from the build directory at runtime).
- [ ] Rights-cleared offline fixture + fixture-only `policy.json`.
- [ ] Unit tests covering Unicode round trips, missing-page/altered-byte rejection,
      family-level split isolation, and `N/A` reporting for unsupported tasks.
- [ ] Zero edits to `lexgym/contracts.py` (if a core edit is ever required, document it as an
      Experiment 3 finding, revise the interface, freeze again, and rerun ALL packs).

## 3. Running All Verification Gates

```bash
# Offline CPU verification suite (Tasks 1–10)
python -m pytest \
  tests/test_source_manifest.py \
  tests/test_reproduce_modes.py \
  tests/test_lineage.py \
  tests/test_release_gate.py \
  tests/test_policy.py \
  tests/test_pack_contract.py \
  tests/test_experiment_contract.py \
  tests/test_review_workflow.py \
  tests/test_packaging_levels.py \
  tests/test_lexgym.py -q -rs

# Double-build deterministic fixture release gate
python -m tools.reproduce.release_gate --mode fixture

# Full 336-page Riggs 1890 double-build release gate (requires approved data/extracted)
python -m tools.reproduce.release_gate --mode rebuild --extracted data/extracted
```
