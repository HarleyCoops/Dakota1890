# Dakota 1890 Full-Pipeline Taskset (`verifiers.v1`)

`dakota1890-full-pipeline` is a native `verifiers.v1` (`verifiers>=0.5.0`) environment compiled from Stephen R. Riggs, *A Dakota-English Dictionary* (1890) and *Dakota Grammar, Texts, and Ethnography* (1890), exporting `Dakota1890FullTaskset`, an in-process async HTTP/MCP `DakotaInProcessHarness`, and a zero-I/O `DakotaInProcessBackend`.

## Pipeline Architecture

```mermaid
flowchart LR
    A["Riggs 1890 Lexicon Graph + Grammar Rules"] --> B["3-Way Word-Family Split (train / val / test)"]
    B --> C["Closed-Book Lane: syllabify, pos, inflect, root, gloss, en_to_dak, place"]
    B --> D["Tool-Lookup Lane: MCP lookup_entry (1-hop & 2-hop)"]
    B --> E["Recall Lane: train-vocabulary volume recall"]
    C --> F["Deterministic Scorer (morph_verified / gated / baseline)"]
    D --> G["Target-Entry Read Gate + Deterministic Gloss F1"]
    E --> F
```

## Split Isolation and Anti-Cheat Invariants

1. **Strict 3-Way Word-Family Partition**:
   - `test`: Held-out unseen LexGym word families (`eval_heldout_rule` split) plus held-out `grammar_test` `wa/ya/ma/ni` insertion items. Zero family overlap with `train` or `val`.
   - `val` (`dev`): Deterministic 10% hash partition (`sha256("dev-v1/" + family) % 10 == 0`) of remaining families. Zero family overlap with `train` or `test`.
   - `train`: Remaining 90% of non-test word families.
2. **Training Dictionary Tool Isolation**:
   - When `split == "train"`, `RiggsLookupToolset` loads `lookup_index_train.json.gz` exclusively (`0` `val` or `test` entries).
   - Full dictionary lookup (`lookup_index_full.json.gz`) is only accessible when `split` is `"val"`, `"dev"`, or `"test"`.
3. **Target-Entry Read Gate**:
   - Every `tool_lookup` task (`lookup_gloss` and 2-hop `lookup_root_gloss`) earns `0.0` reward unless `lookup_entry` actually resolved and read `target_plain` within the 3-lookup budget.

## Modes (`Dakota1890FullConfig`)

- `mode = "closed_book"`: Single-turn tasks (`syllabify`, `pos`, `inflect`, `root`, `place`, plus `gloss` and two-witness `en_to_dak` on `train`). No MCP server is launched.
- `mode = "grammar"`: Single-turn Riggs Grammar sections 48/55 pronoun marker placement (`wa`, `ya`, `ma`, `ni`) tasks (`place`). No MCP server is launched.
- `mode = "tool_lookup"`: Multi-turn MCP tool tasks (`lookup_gloss` and 2-hop `lookup_root_gloss`) backed by one shared `RiggsLookupToolset` server exposing `lookup_entry(word: str) -> str`.
- `mode = "recall"`: Single-turn `eval_recall` benchmark (`300` `gloss` + `300` two-witness `en_to_dak` on training vocabulary).

## Local Validation

```bash
python build_data.py
vf-validate dakota1890-full-pipeline --runtime.type subprocess -c 8
```
