# Community Language Compiler — Experimental Protocol (Frozen Before Runs)

This protocol governs Experiments 1–5. Every experiment manifest in `configs/` must be frozen
before inspecting test outcomes. Until numeric decision margins are signed off by the project
owner, confirmatory labels are disallowed and runs are tagged `FROZEN_EXPLORATORY`.

## Split & Leakage Rules

1. **Family-grouped splits before expansion:** Create train/dev/heldout splits strictly on
   connected word families before generating paraphrases, variants, or lookup trajectories.
2. **Dev vs. Test:** Tune hyperparameters and select checkpoints strictly on a development split
   carved from training families. Held-out test families remain untouched until settings lock.
3. **Training tool isolation:** Training-time lookup observations use `lookup_index_train.json`
   (held-out families excluded). Open-book evaluation explicitly uses `lookup_index.json`.
   Closed-book tasks disable tools entirely.
4. **Recall vs. Unseen:** `eval_recall` intentionally samples training vocabulary and measures
   memory of the source volume. Never report recall as unseen generalization.

## Seeds, Pairing, and Uncertainty

- **Proposed training seeds:** `[17, 29, 43]` (distinct from data split seed `42`).
- **Paired contrasts:** Pair arms by seed using identical evaluation item IDs.
- **Bootstrap:** `10,000` paired cluster bootstrap resamples by family/source anchor
  (`experiments.community_compiler.runner.paired_family_bootstrap`), reporting 95% intervals
  and seed-level spread separately. Never treat three seeds as high precision.

## Mandatory Scorecard Dimensions

Always report numerator, denominator, exclusions, and task coverage (`N/A` with reason for
unsupported tasks — never `0.0`):

1. Closed-book vocabulary recall by direction (studied items only).
2. Unseen-family `syllabify`, `pos`, `root`, and `inflect` separately and macro-averaged
   (exact set match and set F1 reported separately; never blend retrieval into unaided accuracy).
3. Open-book 1-hop and 2-hop lookup: final answer exact match, target entry reached, valid lookup
   path, call count, citation correctness, and tool failures.
4. Orthography fidelity: strict original spelling, approved variant match, diacritic error rates.
5. Epistemic discipline: unsupported assertions per answered item, correct abstention on
   unanswerable queries, incorrect abstention on answerable queries, and coverage. Distinguish
   absence from this historical source from absence in a living language.
6. Operational cost: tokens, inference latency, peak memory, wall time, reviewer minutes, monetary
   cost (training vs. inference separate), and incremental cost per percentage point gained.

## Run Discipline & Spending Gate

- Long jobs implement `--dry-run`, `--limit`, `--resume`, `--workers`, and `--timeout`.
- Persist append-only status ledgers with zero sensitive text and a manifest SHA-256 digest.
- **Zero paid jobs or external uploads may start without explicit project-owner approval** of
  provider, inputs, and maximum spend ceiling.
