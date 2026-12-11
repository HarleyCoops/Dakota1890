# Does RL improve Dakota morphology on unseen families?

## Reproduce the coverage check

    python -m lexgym.build_graph
    python -m lexgym.tasks
    python -m pytest -q tests/test_eval_metrics.py tests/test_lexgym.py

At 9178796 the tracked extracts end at scan 334. The reverse dictionary starts
at 371. This rebuild gives 54,721 RL rows, 4,348 held-out rows and 300 recall
rows, all gloss. The two-witness assertion fails. Restore the full source or
the exact published task snapshot and verify its hashes before comparing runs.
Do not move the page boundary to fill the gap. The evaluator checks presence
of all eight split/task pairs, not dataset identity. Use --allow-partial only
for diagnostics. Check missing_tasks in summary.json.

## Next experiment

1. Freeze the graph, lookup index, scorer and task hashes. Partition by connected
   family before training. Audit normalized prompts and reverse translations
   across splits. Reserve separate development and sealed test families. If the
   current holdout guided checkpoint selection, treat it as development data.
2. Compare the untouched base, SFT, continued SFT and SFT followed by GRPO.
   Start the latter two from the identical SFT checkpoint. Match eligible
   examples and compute budget, log generated tokens and cost, and repeat with
   three training seeds. Compare shaped and exact-only rewards in separate GRPO
   arms. Lock decoding and evaluate the same IDs in every arm.
3. Primary outcome is the paired change from continued SFT to GRPO in held-out
   inflection exact set match. Average within family first, then across families.
   Report per-seed changes and a paired 95% bootstrap interval resampling
   families together across arms. Report how many families contributed.
   Predefine the minimum worthwhile improvement before training.
4. Report root, stress and boundary errors separately. Keep dictionary lookup
   success and training recall separate from transfer. Gloss exact means token
   set equality. Optional metric counts reveal missing observations. Count
   unparsed outputs as failures for the primary endpoint and report parse rate.
   The legacy all score changes with task mix.
5. Blindly adjudicate a stratified sample of wins, losses and ties against
   scans with a Dakota reviewer. Record alternate valid forms separately from
   source errors. Route development failures into regression tests. Keep sealed
   test failures out of rewards and training until the benchmark is retired.

The [paired inflection protocol](LEXGYM_PAIRED.md) implements the prospective comparison and supersedes the partial checkout instructions above for new runs.
