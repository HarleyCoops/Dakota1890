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
| **Experiment 1 Pilot — Seed 17 (`Qwen/Qwen3.5-4B`)** | **EXPLORATORY COMPLETE (1 Seed)** | Arms `A`, `B`, `C`, `F`, `G`, and `G + KL (0.05)` completed on isolated `lookup_index_train.json` (`n=900` frozen eval, 10,000 family-cluster bootstrap CIs below). Seeds `29` & `43` and matched-compute continued-SFT control remain unrun; do not label confirmatory. |
| **Policy Export Propagation & Seed/KL Plumbing** | **PASS** | `tools/reproduce/package_bundle.py` conservatively propagates policy denials and local reviewer withdrawals/restrictions across all Level 0–4 derived artifacts (`english_entries`, `edges`, `lookup_index*`, `sft_*`, `rl_train`, `eval_*`, `lineage_sidecar`, `reviews`). `--seed` / `--eval-seed` and orthogonal `--kl-penalty-coef` (auto-mapping `/weights/` -> `/sampler_weights/` for `KLReferenceConfig`) are plumbed and tested (`54/54` CPU tests pass). |
| **Independent Operator Handoff (Experiment 5)** | **NOT RUN** | Requires invited, consenting external volunteers (technical operator + non-programmer reviewer) on a clean second machine with zero developer coaching. |

## 1a. Experiment 1 Exploratory Results — Seed 17 (`Qwen/Qwen3.5-4B`, `n = 900`)

All six checkpoints used identical pinned base weights (`Qwen/Qwen3.5-4B`), isolated training-time lookup index (`lookup_index_train.json`, excluding all 1,411 held-out headwords), and greedy decoding (`temp = 0`) on the exact same 900 frozen evaluation tasks (`300` held-out rule/lookup tasks across `165` unseen families + `600` training-vocabulary recall tasks). Full per-rollout scorecard saved locally under `lexgym_runs/exp1/seed17/scorecard.json`.

| Exact Match (`n = 900` frozen eval) | Arm A (Base `Qwen3.5-4B`) | Arm B (Word-only SFT, 1 ep) | Arm C (Mixed SFT, 1 ep) | Arm F (Gated GRPO from C, 40 steps) | Arm G (Morph-Verified GRPO from C, 40 steps) | Arm G + KL (`kl=0.05`, 40 steps) |
|---|---:|---:|---:|---:|---:|---:|
| **Recall (`n = 600`, training vocab)** | `0.000` | `0.032` | `0.040` | `0.040` | `0.043` | **`0.043`** |
| – `gloss` (`n = 300`) | `0.000` | `0.007` | `0.013` | `0.020` | `0.023` | `0.020` |
| – `en_to_dak` two-witness (`n = 300`) | `0.000` | `0.057` | `0.067` | `0.060` | `0.063` | **`0.067`** |
| **Held-out Combined (`n = 300`, unseen families)** | `0.193` | `0.437` | **`0.753`** | `0.750` | `0.737` | `0.743` |
| – 1-hop `lookup_gloss` (`n = 50`) | `0.780` | `0.000` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| – 2-hop `lookup_root_gloss` (`n = 50`) | `0.220` | `0.020` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| – `syllabify` (`n = 50`) | `0.000` | `0.820` | `0.820` | **`0.840`** | `0.800` | `0.820` |
| – `pos` (`n = 50`) | `0.140` | `0.660` | **`0.700`** | `0.640` | `0.640` | `0.660` |
| – `root` (`n = 50`) | `0.020` | **`0.660`** | `0.540` | `0.520` | `0.460` | `0.480` |
| – `inflect` (`n = 50`) | `0.000` | `0.460` | `0.460` | `0.500` | **`0.520`** | `0.500` |
| **Unaided Structural Macro (`n = 200`, 4 tasks)** | `0.040` | `0.650` | **`0.630`** | `0.625` | `0.605` | `0.615` |

### Paired Contrasts (10,000 Family-Cluster Bootstrap Resamples, Seed 17)

| Contrast | Items / Families | Mean Diff | 95% Cluster Bootstrap CI | Interpretation (Exploratory, 1 Seed) |
|---|---|---:|---|---|
| **Secondary: `C - B` (1-hop lookup)** | `50 / 50` | **`+1.000`** | `[+1.000, +1.000]` | Mixed SFT completely preserves 1-hop tool use on `Qwen3.5-4B`; word-only SFT destroys it. |
| **Secondary: `C - B` (2-hop lookup)** | `50 / 43` | **`+0.980`** | `[+0.938, +1.000]` | Confirms mixed trajectory data (not model choice) drives multi-hop lookup preservation. |
| **Primary: `F - C` (unaided macro exact)** | `200 / 165` | `-0.005` | `[-0.040, +0.030]` | Honest null result at 40 steps: standard gated GRPO did not beat Mixed SFT overall. |
| **Secondary: `G - C` (`inflect` exact)** | `50 / 47` | `+0.060` | `[-0.020, +0.146]` | Positive inflection trend (`0.460 -> 0.520`), though `root` drifted (`0.540 -> 0.460`) without KL anchor. |
| **Secondary: `G - F` (`inflect` exact)** | `50 / 47` | `+0.020` | `[0.000, +0.063]` | Marginal gain over Arm F on inflection with zero recall regression (`+0.003` recall vs C). |
| **Exploratory: `G_kl0p05 - G` (unaided macro)** | `200 / 165` | `+0.010` | `[-0.031, +0.052]` | KL anchor (`0.05`, `kl_policy_base` bounded `<= 0.016`) recovered `+0.020` on `syllabify`, `pos`, and `root` relative to unanchored Arm G. |
| **Exploratory: `G_kl0p05 - C` (`inflect` exact)** | `50 / 47` | **`+0.040`** | `[+0.000, +0.102]` | Preserved non-negative inflection gain (`0.460 -> 0.500`, zero `-pi` hacking) and `1.000` lookups, while Level 2 Mixed SFT still led overall unaided macro (`-0.015`, 95% CI `[-0.054, +0.025]`). |

### Checkpoints & W&B Provenance (Seed 17, `Qwen/Qwen3.5-4B`)

- **Arm B (Word-only SFT, 436 steps, `test/nll = 0.743`):** `tinker://a6b7bca4-9942-5687-b079-3c122626507d:train:0/sampler_weights/final` · W&B [`h4gzkwdl`](https://wandb.ai/christian-cooper-us/riggs1890-lexgym/runs/h4gzkwdl)
- **Arm C (Mixed SFT, 540 steps, `test/nll = 0.612`):** `tinker://ce0c7c30-5b90-5a46-b09c-a29297533edd:train:0/sampler_weights/final` · W&B [`78nra73r`](https://wandb.ai/christian-cooper-us/riggs1890-lexgym/runs/78nra73r)
- **Arm F (Gated GRPO `a1` from C, 40 steps):** `tinker://5102b7c1-d68f-557a-830c-30f8c211f516:train:0/sampler_weights/final` · W&B [`w830ctwj`](https://wandb.ai/christian-cooper-us/riggs1890-lexgym/runs/w830ctwj)
- **Arm G (Morph-Verified GRPO `morph_verified` from C, 40 steps):** `tinker://6141b3c9-0188-5531-b2c3-eec570f03263:train:0/sampler_weights/final` · W&B [`21it9sc5`](https://wandb.ai/christian-cooper-us/riggs1890-lexgym/runs/21it9sc5)
- **Arm G + KL (`morph_verified`, `kl_penalty_coef = 0.05`, `seed = 17`, `eval_seed = 42`, 40 steps):** `tinker://3cbf4b44-03ee-5c10-b08d-ca0438e3c5b0:train:0/sampler_weights/final` · W&B [`rpemr6xr`](https://wandb.ai/christian-cooper-us/riggs1890-lexgym/runs/rpemr6xr)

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
