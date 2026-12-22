# Reproducing Dakota1890 (Riggs 1890 Reference Implementation)

This document defines three explicit, non-conflated CPU-only reproduction modes.
Every mode runs from the repository root with Python 3.12+ using module invocations
(`python -m ...`) and requires no `PYTHONPATH` adjustments, GPU, or paid account for
offline verification.

## Minimal CPU Dependencies

Install the minimal offline CPU dependency set separately from GPU or hosted training
stacks:

```bash
pip install -r requirements-cpu.txt
```

The `lexgym/` compiler core (`source_manifest.py`, `orthography.py`, `build_graph.py`,
`tasks.py`, `scoring.py`) uses only the Python 3.12+ standard library.

## Three Explicit Reproduction Modes

| Mode | Command | Input | What It Proves | What It Does NOT Prove |
|---|---|---|---|---|
| **1. `fixture`** | `python -m tools.reproduce fixture` | Packaged rights-cleared offline fixture (`tests/fixtures/language_pack/`, 31 public-domain entries across pages 095, 096, 371) | Pipeline mechanics, preflight checks, family splitting, task generation, mixed SFT replay, and scoring on CPU with zero network/accounts | Independent replication of the full 336-page volume or neural training |
| **2. `replay`** | `python -m tools.reproduce replay` | Locally supplied or packaged pinned generated Hub files (`HarleyCooper/riggs1890-lexicon-graph` @ `95e6991236b03d58dd78169c8ad15b1698ad1edb`, packaged under `environments/riggs1890_lexgym/riggs1890_lexgym/data/`) | Exact dataset replay integrity (raw byte SHA-256, canonical UTF-8 JSON digest, row counts: 68,911 RL / 5,284 held-out / 600 recall) | Rebuild from extracted pages or scan-to-text accuracy |
| **3. `rebuild`** | `python -m tools.reproduce rebuild --extracted <APPROVED_EXTRACTED_DIR> --run-pytest` | Approved 336-page extracted JSON snapshot (`page_095.json`–`page_430.json`) verified against the trusted versioned manifest (`lexgym/manifests/riggs1890_manifest.json`) | End-to-end extraction-to-graph-to-tasks-to-mixed-SFT rebuild and deterministic SHA-256 match (`8bbdca9725c2921bd8c4cce6f4c56aabf58da1bc9f164196e9abb6a9f020bdf3`) | Scan-to-text OCR accuracy, living fluency, or neural training replication |

### Running Each Mode

```bash
# 1. Rights-cleared offline fixture (no network, tokens, or GPU)
python -m tools.reproduce fixture --work-dir lexgym_runs/reproduce_fixture

# 2. Pinned generated dataset replay (offline from packaged .gz or --source-dir)
python -m tools.reproduce replay --work-dir lexgym_runs/reproduce_replay

# 3. Full source rebuild from an approved local 336-page extraction snapshot
python -m tools.reproduce rebuild \
  --extracted data/extracted \
  --manifest lexgym/manifests/riggs1890_manifest.json \
  --work-dir lexgym_runs/reproduce_rebuild \
  --run-pytest
```

Manual step-by-step module commands (equivalent to `rebuild`):

```bash
python -m lexgym.build_graph --extracted <APPROVED_EXTRACTED_DIR> --manifest lexgym/manifests/riggs1890_manifest.json
python -m lexgym.tasks --seed 42
python -m cookbook.build_mixed_sft --one-hop 3000 --seed 0
python -m pytest tests/test_lexgym.py -q -rs
```

## Assembling an Approved Local Extraction Snapshot

Git tracks code, schemas, manifests, tests, and the small rights-cleared fixture.
Large archival inputs (`data/extracted/`), derived artifacts, and model adapters are
kept outside Git or in custodian-controlled versioned storage.

1. Obtain the approved 336-page extracted JSON archive (`page_095.json` through
   `page_430.json`, Riggs 1890 Dakota-English pages 095–370 and English-Dakota pages
   371–430) from the custodian or approved local archive.
2. Do not commit or publish missing archival extraction pages without explicit
   custodian authorization.
3. Run `python -m tools.reproduce rebuild --extracted /path/to/extracted` — preflight
   checks every file ID, page ID, section boundary, byte SHA-256, and record schema
   before writing any output directory. If any page or section is missing or altered,
   the command exits cleanly with status `BLOCKED` and leaves no partial or stale output.

## Optional Scan-to-Extraction Provenance

Rebuilding from extracted JSON is **never** proof of scan-to-text accuracy. When
running a fresh OCR/VLM extraction from archival page scans, record a provenance
sidecar validated via `tools.reproduce.validate_scan_provenance` containing:

- `ocr_engine` and `ocr_engine_version`
- `prompt_sha256` (exact prompt template digest)
- `settings` (decoding temperature, token limits, scan DPI)
- `page_coordinates` (original scan page IDs and column/entry bounding boxes)
- `human_review` (whether sampled pages were checked against scans, reviewer role, notes)
- `error_samples` (documented transcription discrepancies found during review)

## Separating Claims

Always distinguish:

1. **Fixture check** — verifies code paths on synthetic/rights-cleared sample records.
2. **Dataset replay** — verifies pinned downstream task artifacts match recorded digests.
3. **Source rebuild** — verifies extracted page JSON deterministically reproduces the graph and tasks.
4. **Training replication** — requires separate GPU/hosted training runs across preregistered seeds.
5. **Independent handoff** — requires a fresh operator on a clean machine with no inherited accounts.
