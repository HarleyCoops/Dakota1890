# Riggs dictionary recovery and prospective test v1

## Provenance

On 11 December 2026, 40 of 41 GitHub branch tips ended at extraction
334 and one had no matching files. The 239 tracked pages omit 102 and
335–430. The [published snapshot](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexicon-graph/tree/95e6991236b03d58dd78169c8ad15b1698ad1edb)
recovers normalized records for every scan 95–430. Raw VLM responses and
discarded extraction fields remain unavailable. Do not substitute generated
records for original extraction evidence.

On Python 3.12 under Linux, follow the README restore instructions. The
restore command validates every downloaded file against
[the source manifest](../lexgym/source_v1.json) and regenerates the four
core JSONL banks, lookup index and report for byte comparison. Mixed SFT
is downloaded and hash checked separately. The output directories are
data/lexicon_graph and data/lexgym_tasks. Existing mismatched outputs are
refused. Use the same --root argument on restore and freeze to work in a
fresh directory. For offline restore, --cache accepts the snapshot root
containing graph and tasks_jsonl. Keep the partial raw checkout intact.

| Published population | Count |
|---|---:|
| Dakota entries | 16,980 |
| English entries | 7,244 |
| Graph families | 12,135 |
| RL rows | 68,911 |
| Single-turn SFT rows | 56,120 |
| Mixed SFT turns | 69,461 |
| Historical held-out rows | 5,284 |
| Historical recall rows | 600 |

## Valid use of the frozen population

Start from a fresh base checkpoint. The 400 questions come from historical
training data. Existing adapters, the original mixed SFT file, full lookup
index and prior rollout traces are ineligible for this experiment. Public
source visibility and possible pretraining exposure preclude a secrecy claim.
The split tests prospective generalization within this graph.

For training and development, mount only data/inflection_v1/development.
The historical CLI defaults point at the full bank. Explicitly set these flags.

| Command | Input override |
|---|---|
| python -m lexgym.train_sft | --sft-file data/inflection_v1/development/sft_train.jsonl |
| python -m lexgym.train_rl | --task-dir data/inflection_v1/development |
| python -m lexgym.evaluate | --task-dir data/inflection_v1/development |

The filtered bank contains 52,758 SFT and 64,508 RL examples. Both previous
evaluation sets are development data. Keep test_inflection_v1.jsonl outside
trainer access until checkpoints, decoding and scoring are fixed. The
[freeze manifest](../lexgym/inflection_v1.json) pins all six outputs.
Changing any file requires a new version.

## Sampling and limits

Rank historical inflection IDs by SHA-256 of riggs-inflection-v1/ followed
by ID. Take one unambiguous prompt per family. Exclude prior evaluation
families, collisions with visible development text, nonalphabetic forms
and collisions with earlier selections. Block every selected family entry,
including homographs, plus normalized family headwords and selected answers
in prompts, accepted strings, SFT conversations and dictionary lookup text.
Normalization removes Riggs accent marks and hyphens and merges n with ŋ
for exclusion only. Drop lookup tasks with missing targets or source entries.

This selection favors distinctive forms. It estimates accuracy on eligible
families, not frequency-weighted conversational Dakota. Record exact
inflection set accuracy over 400 questions, treating missing or unparseable
answers as failures. Compare arms on matching IDs and bootstrap families
together. Do not use these errors for training or checkpoint selection.
