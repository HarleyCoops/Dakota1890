# P2 · Synthetic supervision followed by online grammar GRPO

This is a single two-stage run. The separate P1 inflection comparison measures
a different question. Never initialize a P1 arm with a P2 adapter.

1. Compile grammar examples from the pinned Riggs LFS object into synthetic
   instruction conversations. SFT teaches the instruction and reference answer.
2. Load the final SFT training state. Present the identical instructions with
   the assistant response removed. For each instruction sample eight fresh
   completions, grade them in the grammar environment and use group-relative
   advantages. Training targets are never appended to the observation.

A rule is identified by a hash of its complete record, including source pages.
Split by original rule ID before removing shared English cues and Dakota
answers from training. Duplicate source IDs stay in the same split. Reject
ambiguous prompts, literal answer copies, frozen inflection forms and records
outside the grammar category. Terminology and interlinear records are not
grammar examples. The compiled questions are synthetic. Their answers come
from the extracted witnesses, which may still contain extraction errors.

The resulting 1,313 prompts cover 462 records. 112 development prompts stay
outside both training stages. These dev examples are distinct by source ID,
English cue and full answer. Related rules may overlap conceptually. Do not
interpret the historical grammar holdout as an independent P2 evaluation.

## What earns reward

A matching normalized reference earns 1. Format failures, missing required
literal words, or another example's answer under the same rule earn zero.
Otherwise the score is 0.4 times ordered character similarity. 91 training
items have explicit quoted word checks and 1,189 have same-rule alternatives.
This is reference-based verification with limited executable constraints.
It cannot validate all grammatical paraphrases or derive arbitrary Dakota
forms. Inspect disagreement traces with a reader before changing rules.

## Reproduction

Use a fresh Linux or WSL checkout with Git LFS and Python 3.12. The paid
command is `bash scripts/rl/run_p2.sh`. It uses TINKER_API_KEY or prompts
without echo. Keep the terminal running. The checkout must remain writable.
It refuses to restart into a populated work directory.

For CPU preflight only, in a prepared Tinker environment with the LFS rules
and restored P0 data, run `python -m lexgym.p2 --work lexgym_runs/preflight`.
The verified offline manifest is [here](grammar_p2_preflight.json). It contains
no model results. The preflight checks SFT batch coverage, prompt equality,
tokenization and reward replay for training and development.

The Qwen3.5-4B run uses LoRA rank 32, seed 42, one epoch per stage, 13
prompts per update, 101 updates each. SFT uses 0.0002 and GRPO uses 0.00002.
Training requests 10,504 completions capped at 96 tokens each, plus periodic
development sampling. Inspect lexgym_runs/grammar-p2 for command records,
manifest, stage checkpoints, metrics and RL traces. A completed run requires
both final training states. Preserve any partial output on failure.
