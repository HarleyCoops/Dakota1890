# A book-grounded curriculum for Dakota1890

Start with a dictionary fact, ask a teacher for other ways to ask it, and bind every accepted question back to its entry. Use the letter placement described in the grammar to make harder problems only where the dictionary supplies the resulting form. The [Stoney generator](https://github.com/HarleyCoops/StoneyNakoda/blob/a99ff788716660933abd5968aebedf4293de1c5d/bilingual_qa_generator.py) is the design reference. No Stoney examples enter this dataset.

The only language evidence used here is the project's Riggs dictionary extraction bundled with Lexgym and its grammar extraction at revision `0776bff`. The shared scan identifier is `grammardictionar00riggrich`. Its title page says 1852. Dakota1890 is the environment name. The builder pins the input bytes. Extraction errors are still possible. A pretrained teacher supplies English wording and has no authority to add a Dakota form, change a sense, or assign a rule.

[Pilot counts and file hashes](results/build.json) · [Replay results](results/audit.json) · [Next experiments](../../README.md#next-experiments)

## A complete example

Entry `page_097_entry_011` pairs `aćopa` with “to wade into the water for any thing”. A local teacher asked “What is the Dakota word that means ‘to wade into the water for anything’?” The checker accepts that English spacing change. It would reject a dropped qualifier.

The follow-up asks for the listed form obtained by inserting `wa` once. Section 48 on scan page 47 supplies the operation. The entry independently lists `aćowapa`. The compiler inserts the letters in all possible positions and requires exactly one listed match. The auditor removes the letters from each listed form to verify the stem. The gym scores the resulting question against the listed spelling. A misplaced insertion can receive partial training reward but fails the exact test.

Section 55 on scan page 52 supplies the other pair of markers. These two checks cover placement of `wa`, `ya`, `ma` and `ni`. They cannot establish a conjugation class or person from surface spelling. The 697 grammar extraction records include unimplemented rules and potentially repeated IDs. The inventory records their status. A lexical meaning alone is checked against the entry. Only the subset with a supported operation gets a grammar check.

## Rebuild and replay

Run from the Dakota1890 checkout. The included pilot is sufficient for a deterministic build. Use a fresh output directory for each run. The commands fetch the pinned grammar extraction, then check the generated files and replay counts against the pilot. No API key or teacher model is needed for replay.

```bash
mkdir -p data/stoney_method
curl --fail --location https://media.githubusercontent.com/media/HarleyCoops/Dakota1890/0776bffae0c3cc04df7b5898b1aa4b1d6ee5cebd/data/rl_training_rules/all_rl_rules.json -o data/stoney_method/rules.json
uv venv --python 3.12 .gym
uv pip install --python .gym/bin/python -e environments/dakota_grammar_translation -e environments/riggs1890_lexgym verifiers==0.1.14 pytest
.gym/bin/python -m pytest tests/test_synthetic.py
.gym/bin/python -m lexgym.synthetic.build > data/stoney_method/build.json
diff -u lexgym/synthetic/results/build.json data/stoney_method/build.json
.gym/bin/python -m lexgym.synthetic.audit > data/stoney_method/audit.json
diff -u lexgym/synthetic/results/audit.json data/stoney_method/audit.json
```

The build keeps the existing Lexgym held-out families in test and hashes whole training families into train and development before expansion. Shared headwords and ambiguous reverse definitions are filtered. The glossary filter checks for cross-split strings of three or more letters. Short words and incidental mentions can still occur. Only training entries are exposed by the lookup index. Development and test measure structural transfer. They do not measure how well a model remembers definitions it saw in training.

## Expand the teacher run

The pilot used local Qwen2.5 1.5B Instruct Q4_K_M. Raw proposals in `pilot.jsonl` include rejected output and must stay out of training. The pilot used several prompts. Future runs store the prompt, response, local model file hash and seed. With a local llama-server serving that file on port 18629, these commands add new batches. A repeat with the same output file resumes by entry ID. Use separate files for each direction and prompt version.

```bash
python3 -m lexgym.synthetic.teacher --morphology --limit 100 --out data/stoney_method/verbs-v2.jsonl
python3 -m lexgym.synthetic.teacher --forward --limit 100 --out data/stoney_method/forward-v2.jsonl
python3 -m lexgym.synthetic.build --out data/stoney_method/v2 --replies lexgym/synthetic/pilot.jsonl data/stoney_method/verbs-v2.jsonl data/stoney_method/forward-v2.jsonl
.gym/bin/python -m lexgym.synthetic.audit --pack data/stoney_method/v2
```

The model proposes English only. `proposals.py` accepts exact slot matches, limited reversible changes of English wording, and an entry-specific paraphrase. A new free paraphrase stays out until its meaning can be checked. Add a regression case with a missing argument for each new transformation. A grammar match cannot validate English equivalence. A more capable teacher can be substituted behind the local interface.

## Use the files

| File in the pack | Purpose |
|---|---|
| `qa.jsonl` | Training questions with answer, task, method, original entry and task ID. The 350,003 rows include the tool and grammar subsets. |
| `train.jsonl`, `dev.jsonl`, `test.jsonl` | Single-turn examples with family and source metadata. Only the prompt reaches the learner. |
| `sft_mixed.jsonl` | 58,328 assistant targets for `lexgym.train_sft --sft-file`. Each prefix trains its final assistant turn. The trainer's random diagnostic sample is separate from the family evaluation. |
| `grammar_train.jsonl`, `grammar_dev.jsonl`, `grammar_test.jsonl` | Prime single-turn tasks with rule IDs, source pages, affixes and structural patterns. Use the explicit dev path to avoid a random row split. |
| `tools.jsonl`, `lookup_index_train.json` | One- and two-call tasks. The adapter requires the observed call sequence and exact answer. |
| `grammar_inventory.jsonl`, `report.json` | Extraction records, build counts and content hashes. |

The pilot kept 19 direct teacher questions from 78 proposals after filtering and deduplication. Four change the definition wording. There are 21 further questions composed from these direct questions, 68,105 instances of teacher-derived frames including follow-ups, and 281,858 controlled variants. Group by entry and operation when sampling. Counting all variants as independent facts would misstate coverage.

## First training experiment

Train two copies of the same small model with last-assistant loss and matched supervised budgets. For the QA baseline, filter out tasks starting with `lookup_` in `sft_mixed.jsonl`. For the second run, use the full mixed file and save its checkpoint. Continue a copy of the mixed checkpoint with grammar RL. Keep the word-family split fixed across all three evaluations. Track exact grammar accuracy per marker on the 179 development cases, then score the 190 test cases once. Track successful lookup paths separately from final answers. The replay exercises known answers and negative controls. It gives no student accuracy estimate.

```python
from lexgym.synthetic.gym import grammar_environment, tool_environment

grammar = grammar_environment("data/stoney_method/pack")
tools = tool_environment("data/stoney_method/pack")
```

The grammar adapter uses the existing `dakota1890` loader. The tool adapter subclasses the existing `riggs1890_lexgym` environment, supplies a restricted index, and adds the path requirement. This is a local configuration. No hosted environment is modified.
