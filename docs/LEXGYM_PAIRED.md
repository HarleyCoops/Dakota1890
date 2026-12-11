# Does partial-credit GRPO improve Riggs inflection?

This protocol measures exact set accuracy on unseen families after a fixed
number of prompts. It does not establish compute efficiency or fluency.

| Arm | Starting weights | Treatment |
|---|---|---|
| A | Qwen/Qwen3.5-4B | Untouched base, decoded once |
| B | A | One pass over filtered SFT data using complete batches |
| C | B final state | Continued supervised learning |
| D | Same B | GRPO with binary set match |
| E | Same B | GRPO with set F1 |

Each seed (17, 42, 73) controls a shuffle and prompt sample. It does not
control all randomness on Tinker. Each seed uses 4,096 of 4,347 shared
inflection IDs without replacement. The prompt and target strings are
checked before training. C, D and E each take 128 updates of 32 prompts,
rank 32 and learning rate 0.00002. Orders can differ. D and E each draw
eight completions per prompt at temperature 1 with a 96-token limit.
Neither applies a length multiplier. Each RL arm requests 32,768 training
samples per seed, excluding periodic evaluations. Report actual tokens,
time and expense by arm separately. Equal prompt counts do not match FLOPs.

## Offline check

Start from the [restored and frozen bank](LEXGYM_FREEZE.md). Keep the test
file outside the trainer. These commands use CPU only and require a fresh
output directory. Preview creates inputs and command records under each seed.

```bash
python -m pytest -q tests/test_lexgym.py tests/test_eval_metrics.py tests/test_lexgym_freeze.py tests/test_paired.py
for seed in 17 42 73; do
    python -m lexgym.experiment --work lexgym_runs/p1 --seed "$seed" || exit 1
done
```

## Paid execution

With the Tinker dependencies, credentials and budget in place, the following
launches training and development sampling. Use a fresh work path for a new
experiment. The planner reads each B final state from checkpoints.jsonl.
It rejects reused run directories. Retain command files and checkpoint logs.

```bash
set -e
for seed in 17 42 73; do
    python -m lexgym.experiment --work lexgym_runs/p1 --seed "$seed" --execute B
    python -m lexgym.experiment --work lexgym_runs/p1 --seed "$seed" --execute continuations
done
python -m lexgym.predict --work lexgym_runs/p1 --out lexgym_runs/dev
python -m lexgym.paired lexgym_runs/dev > lexgym_runs/dev-report.json
python -m lexgym.review lexgym_runs/dev lexgym_runs/review
```

Prediction reads final samplers for 12 trained checkpoints plus the base.
Only prompts reach the model. Each output file records its population digest,
settings, sampler, task IDs, generated text and token counts. Missing files,
missing IDs, duplicates or mismatched populations invalidate the comparison.
An explicit null completion counts as failure. Infrastructure failures should
be resolved before inference is accepted.

## Decision and review

EC (E minus C) is primary. ED isolates reward shaping. DC, CB and BA are
secondary. The referee independently requires a single ANSWER line after
optional reasoning. It compares normalized form sets using shared Riggs
orthography, preserving the n versus ŋ distinction. It ignores reward ledgers.
Errors are grouped as missing, format, omitted, extra or substitution.

Average within family, then across seeds, then across families. The 95%
percentile interval uses 10,000 paired family resamples with seed 1890.
It is conditional on these three runs. Report every seed effect. Multiply
deltas by 100 for percentage points. A positive lower bound supports a
positive effect under this protocol. Secondary intervals are exploratory.
Set a practical effect threshold and budget before committing compute.

The development review samples up to five cases per seed and C/E pass-fail
combination. Give a Dakota reader only reader.jsonl and the cited scans.
Keep private_key.jsonl separate. Record transcription errors and acceptable
alternatives independently. The stratified audit cannot estimate prevalence
without weighting. Automated set comparison cannot establish linguistic validity.

After locking analysis, thresholds, checkpoints and decoding, run predict
and paired with --split final in a separate directory. The 400-family
population is prospective only. Never send final cases to development review.
