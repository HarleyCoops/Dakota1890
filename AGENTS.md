# Dakota1890 — Codex guide

Dakota1890 is a historical language research and reproducibility project, not
an authoritative contemporary Dakota language assistant.

## Find the work

- `README.md` and `MODEL_CARD.md`: current experiments and release identities.
- `lexgym/`, `cookbook/`, `docs/reproduction.md`: archive compiler, scoring,
  CPU fixture/replay/rebuild modes, and earlier mixed-turn SFT.
- `experiments/prime_full_pipeline/`: December Qwen full-weight SFT -> GRPO,
  corpus compiler, configs and run ledger; use the full-pipeline environment
  under `environments/dakota1890_full_pipeline/` (verifiers.v1).
- `dakota_rl_training/` and legacy environments: historical GRPO/Tinker paths.
  Do not route the current Prime pipeline through them.
- `docs/experiments/dakota-weight-editing-pi5/`: separate INTELLECT-4 runtime
  overlay and native Pi receipt. Not a trained Qwen checkpoint.

For an RL experiment, checkpoint review or reproduction request, invoke
`$run-rl-experiment`. Consult only relevant source and evidence files.
For the Community Language Compiler, read the mandate in `instructions.txt`
and check what is implemented before starting a task.

## Operating boundaries

- Preserve original archival glyphs, provenance and versioned task/scorer
  definitions. Separate transcriptions, normalized or inferred forms, and
  speaker decisions. Historical accuracy does not imply living-language
  fluency, endorsement or permission; communities govern contemporary usage.
- Freeze family splits before paraphrasing, SFT and replay. No held-out lexemes
  or lookup transcripts in training; train lookup sees train-only index.
  Open-book test may read the target entry. Recall is not unseen-family skill.
- Default to offline CPU checks. No paid compute, hosted training/validation,
  uploads, deployments, model downloads, new credentials, restricted data
  processing, Pi access/disruption or corpus changes without scoped approval.
  Never open credential files or use an OpenAI API-key fallback for Codex.
- Work on an isolated checkout; preserve untracked extractions, archives and
  historical results. One writer per overlapping change; independent reviewers
  read actual evidence. Do not unignore data broadly or stage the whole tree.

## Verify and finish

Use Python 3.12+ and UTF-8 from repo root. With the approved CPU dependencies
already available, run the applicable fixture and tests:

```sh
python -m tools.reproduce fixture --work-dir lexgym_runs/reproduce_fixture
python -m pytest tests/test_source_manifest.py tests/test_lexgym.py -q -rs
```

The full-pipeline verifiers.v1 tests require its existing dependencies; see
`experiments/prime_full_pipeline/README.md`. Report skips and blocked gates.
Use a fresh scratch work directory for repetitions. Never describe fixture
or dataset replay as full source or neural training replication.

Record actual run IDs, commit, artifact paths/hashes, configured versus
completed steps, metrics/denominators, limits and next action. Do not report
success from a README alone when a saved log or receipt can be checked.
