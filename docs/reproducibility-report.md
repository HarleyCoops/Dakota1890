# Reproducibility Report, Cost Estimator & Known Limitations

## 1. Status Matrix — Separating Evidence Claims

| Claim Category | Status | Evidence & Exact Digest |
|---|---|---|
| **Historical Negative Control (`9178796f`)** | **VERIFIED** | Clean `git archive` holds 239 Git LFS pointers (97 pages absent, including all 60 English->Dakota pages 371–430). Hydrating only the 239 tracked pages silently wrote 14,556 entries / 54,721 RL rows and failed `test_generated_data_gold_and_leakage` only after generation. |
| **Preflight Rejection Gate (Task 1)** | **PASS** | `lexgym/build_graph.py` with `lexgym/manifests/riggs1890_manifest.json` halts on the 239-file directory before writing any output directory, reporting exact missing section (`english_to_dakota`) and all 97 missing page IDs. |
| **Offline Fixture Mode (Task 2)** | **PASS** | `python -m tools.reproduce fixture` passes offline on 31 rights-cleared public-domain entries with zero network, tokens, or GPU (`claim_level: fixture_verification_only`; never reported as independent replication). |
| **Pinned Hub Replay Mode (Task 2)** | **PASS** | `python -m tools.reproduce replay` verified packaged `HarleyCooper/riggs1890-lexicon-graph@95e6991236b03d58dd78169c8ad15b1698ad1edb` (`rl_train.jsonl`: 68,911 rows, SHA-256 `8bbdca9725c2921bd8c4cce6f4c56aabf58da1bc9f164196e9abb6a9f020bdf3`). |
| **Full 336-Page Source Rebuild & Double-Build Gate (Tasks 1–4)** | **PASS** | Double-build deterministic release gate on local approved `data/extracted` (pages `095–430`) produced identical canonical digests across two clean builds, exact reference `rl_train.jsonl` SHA-256 (`8bbdca9725c2921bd8c4cce6f4c56aabf58da1bc9f164196e9abb6a9f020bdf3`), `0` split violations, isolated `lookup_index_train.json` (`13,646` train headwords vs `15,057` open-book eval headwords), and `13/13` `test_lexgym.py` passed with `0` skips. |
| **CPU Experiment 2 (Scarcity Coverage Curve)** | **PASS (CPU)** | Measured across nested family budgets `[100, 250, 500, 1000, 2500, 5000, 10000, 15363]` in `0.73s` (`$0.00`), `0` family-cut violations, `0` held-out overlap. A CPU result is not a neural result. |
| **CPU Experiment 3 (Cross-Pack Transfer)** | **PASS (Format Contract)** | Frozen `lexgym/contracts.py` compiled `riggs1890`, `watkins1865`, and `comparative_table` (Tolmie & Dawson 1884 format) with `0` shared-core edits and explicit `N/A` reporting. Full Watkins/Dawson volume validation requires approved full extracted snapshots. |
| **Neural Training Replication (Experiment 1 & Exp 2 SFT/RL)** | **FROZEN / NOT RUN** | Preregistered exploratory manifests frozen in `experiments/community_compiler/configs/`. No spending or training runs executed without explicit owner approval. |
| **Independent Operator Handoff (Experiment 5)** | **NOT RUN** | Requires invited, consenting external volunteers (technical operator + non-programmer reviewer) on a clean second machine with zero developer coaching. |

## 2. Cost Estimator (By Selectable Level)

| Level | Capability | Compute | Estimated Monetary Cost | Notes |
|---|---|---|---|---|
| **Level 0** | Local searchable, cited dictionary | Any CPU (Python 3.12+) | **\$0.00** | Works completely offline; no model weights required. |
| **Level 1** | Grounded 1-hop/2-hop retrieval, morphology checker, honest abstention | Any CPU (Python 3.12+) | **\$0.00** | Served locally via `python -m reviewer`. |
| **Level 2** | Optional mixed-trajectory SFT (`~69k` rows, 3 passes, LoRA r=32) | Local GPU or hosted Tinker | **\$0** (local GPU) / **~\$4–\$35** (Tinker reference runs: \$3.61 4B pilot; \$33.70 Inkling-2-Small 3-pass) | Historical single-seed costs; actual cost depends on base model and pass count. |
| **Level 3** | Optional verifier-backed GRPO | Local GPU or hosted Tinker | **~\$1–\$15** per 30–300 step 4B arm (reasoning off) | Reasoning-on GRPO is 100x+ more expensive; keep reasoning off for lexical tasks. |
| **Level 4** | Local community reviewer workflow, corrections, withdrawal & export | Any CPU (Python 3.12+) | **\$0.00** software cost + human reviewer hours | Reviewer time is the primary resource; track reviewer minutes explicitly. |

## 3. Known Limitations

1. **Extraction vs. Scan Accuracy:** Rebuilding from extracted page JSON does not verify scan-to-text OCR accuracy against original 1890 page images.
2. **Historical Scope:** Riggs (1890) reflects 19th-century missionary transcription choices and orthography, not contemporary Dakota usage or living speaker authority.
3. **See-Also Cross-Split Edges:** In the historical reference split (grouped on `derived_from` to preserve byte-identical replay), `131` `see_also` edges point across train/heldout boundaries; `lookup_index_train.json` strictly excludes all held-out entries from training-time tool observations, and any stricter future split revision will be versioned separately.
4. **Weight Deletion Limits:** Withdrawing an entry removes it from search, indexes, and exports and quarantines dependent checkpoints, but cannot erase already-learned weights without retraining from eligible inputs.
