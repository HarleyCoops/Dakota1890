# Post-Training Compiler Pipeline (`Dictionary → Extraction → Dataset → SFT → RL`)

This document specifies the active architecture in `lexgym/` and `cookbook/`, how it generalizes across **Dakota (Riggs 1890)**, **Cree (Watkins 1865)**, and the planned **Southeastern British Columbia / Ktunaxa (Tolmie & Dawson 1884)** extension, and how it relates to the archived grammar-only path.

![Pipeline overview](docs/assets/trillium/pipeline_dictionary_to_rl.png)

## Canonical 5-stage architecture

```mermaid
flowchart LR
    subgraph S1["1. Source Witness"]
        A1["Riggs 1890 (Dakota)<br/>665 scan pp."]
        A2["Watkins 1865 (Cree)<br/>501 scan pp."]
        A3["Tolmie & Dawson 1884<br/>SE BC / Ktunaxa + Map"]
    end

    subgraph S2["2. Extraction & Orthography"]
        B1["Page VLM Extraction<br/>data/extracted/*.json"]
        B2["Canonical Orthography Gate<br/>lexgym/orthography.py"]
    end

    subgraph S3["3. Graph & Verifiable Dataset"]
        C1["Two-Witness Lexicon Graph<br/>lexgym/build_graph.py"]
        C2["Zero-Overlap Family Splits<br/>10% heldout_rule + recall"]
        C3["Anchored Clues + Replayed LOOKUP<br/>lexgym/tasks.py · build_mixed_sft.py"]
    end

    subgraph S4["4. Stage 1: Mixed-Turn SFT"]
        D1["Turn-Split LoRA SFT (Tinker)<br/>lexgym/train_sft.py"]
        D2["Checkpoint Recall Curve<br/>lexgym/recall_curve.py"]
    end

    subgraph S5["5. Stage 2: RL & Verifier Loop"]
        E1["Post-SFT GRPO Rollouts<br/>lexgym/tinker_env.py · train_rl.py"]
        E2["Deterministic Task Scorers<br/>lexgym/scoring.py (8 anti-hack probes)"]
        E3["Executable Morphology Triage<br/>lexgym/rules.py (attested/licensed/rejected)"]
    end

    S1 --> B1 --> B2 --> C1 --> C2 --> C3 --> D1 --> D2 --> E1
    E1 <--> E2
    E3 --> C3
    E1 --> F["Open PEFT Adapter + Traces + Speaker Correction Handoff"]
```

## Stage contracts and entry points

| Stage | Module / script | Input | Output | Invariant enforced |
|---|---|---|---|---|
| **1. Source render** | `dakota_extraction/tools/image_converter.py` | Archival scan PDF / JP2 + georeferenced map | Numbered page JPEGs | Every downstream record retains `scan_page` and `source_image` |
| **2. Extraction & orthography** | `dakota_extraction/run_extraction.py` · `lexgym/orthography.py` | Page images | `data/extracted/page_*.json` + normalized strings | Raw VLM text is never overwritten; out-of-alphabet strings are quarantined from gold |
| **3. Graph & dataset** | `python -m lexgym.build_graph` · `python -m lexgym.tasks` · `cookbook/build_mixed_sft.py` | `data/extracted/*.json` | `data/lexicon_graph/` · `data/lexgym_tasks/` · `sft_mixed.jsonl` (`69,461` rows) | 0% word-family overlap between train and `heldout_rule`; `en_to_dak` uses two-witness matches only; replayed `LOOKUP:` turns must score `1.0` |
| **4. Mixed-turn SFT** | `python -m lexgym.train_sft` · `cookbook/launch_sft_curve_job.py` | `sft_mixed.jsonl` (1 row per assistant turn) | Tinker checkpoints + PEFT adapter (`Inkling-2-Small`, `$33.70`) | Identical token prefix at train and generation time; preserves 100% tool lookup while lifting recall `3% → 83.5%` |
| **5. Post-SFT RL & verifier** | `python -m lexgym.train_rl --rl-arm {baseline,a1,a2,c1}` · `cookbook/launch_full_rl_pass.py` · `lexgym/scoring.py` · `lexgym/advantages.py` · `lexgym/rules.py` | Stage 1 Tinker checkpoint + `68,911` RL tasks | Post-RL adapter + full rollout traces (`docs/TRACE_SCHEMA.md`) | Span-only scoring (`ANSWER:`), length guard, arm-stamped traces, zero LLM judge, `licensed` forms never promoted to gold without speaker review |
| **Interactive notebook** | [`cookbook/dakota1890_chain_walkthrough.ipynb`](cookbook/dakota1890_chain_walkthrough.ipynb) ([Colab](https://colab.research.google.com/github/HarleyCoops/Dakota1890/blob/main/cookbook/dakota1890_chain_walkthrough.ipynb)) | `riggs1890-lexicon-graph` + published 4B pilot adapter | Live verifier probes, optional 1-step Tinker smoke (<$0.05), T4 held-out inference | Zero-install end-to-end verification of tasks, scorers, and adapter |

## Language parameterization across volumes

| Component | Dakota (`Dakota1890`) | Cree (`Cree1865`) | Southeastern BC (`Dawson1884` next) |
|---|---|---|---|
| **Orthography table** | `ŋ š ć ź ž ḣ ṡ ʼ` + pitch/stress marks (`parse_headword`) | Roman Cree macrons, circumflexes, hyphens, apostrophes (`cree1865.py`) | 19th-century Tolmie/Dawson phonetic notation + modern Ktunaxa orthography mapping |
| **Witness verification** | Part I (`Dak→Eng`) × Part II (`Eng→Dak`) exact intersection (`5,279` pairs) | Part I (`Eng→Cree`, p. 29) × Part II (`Cree→Eng`, p. 212) multi-reference set (`19,560` entries) | Parallel regional columns + 1884 dialect boundary coordinates (`DawsonMap`) |
| **Prompt surface scaling** | 8 structural + multi-hop `LOOKUP:` task families (`68,911` RL / `69,461` SFT) | **Cree Contract:** `38,870` anchors → `490,280` varied-clue balanced rows + `38,868` fluency/repair tasks | High-density clue variation + mandatory `LOOKUP:` tool grounding for sparse wordlists |
| **Packaged environment** | `harleycooper/riggs1890-lexgym` (`environments/riggs1890_lexgym/`) | `harleycooper/cree1865-dictionary-qa` (`v0.2.0`) | Planned `dawson1884-sebc-lexgym` profile |

## Verification & CI checks

```bash
# Run offline unit tests: orthography, zero family leakage, identical Hub scorer, and 8 anti-hack probes
python -m pytest tests/test_lexgym.py -q

# End-to-end scripted policy check (oracle, wrong answer, CoT gold leak, infinite LOOKUP loop)
python environments/riggs1890_lexgym/tests/e2e_scripted_model.py
```

## Legacy paths preserved for comparison

- **2025–mid-2026 grammar-only GRPO (`dakota_rl_training/`, `environments/dakota_grammar_translation/`):** Documented in [`docs/EARLIER_GRAMMAR_RUNS_2025_2026.md`](docs/EARLIER_GRAMMAR_RUNS_2025_2026.md) and audited in [`docs/experiments/TINKER_GRANT_CLEAN_RERUN.md`](docs/experiments/TINKER_GRANT_CLEAN_RERUN.md).
- **Small synthetic chat baseline (`OpenAIFineTune/`):** Retained as an early 980-row supervised reference.
