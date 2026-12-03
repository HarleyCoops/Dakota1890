# Technical Summary: Archival Dictionaries to Verifiable Post-Training

## Core thesis

Historical grammars and bilingual dictionaries can be compiled into **auditable, non-hackable post-training environments** (`Dictionary → Extraction → Dataset → SFT → RL + Executable Verifier`) without parallel corpora, teacher distillation, or LLM judges.

Across two completed historical language builds — **Dakota** (Riggs 1890) and **Cree / nēhiyawēwin** (Watkins 1865) — we show why neither supervised fine-tuning nor reinforcement learning works alone on low-resource structured domains, and how a staged post-training recipe solves both bottlenecks at low compute cost (`$4.73`–`$33.70` per run on Thinking Machines Tinker):

1. **Cold policy-gradient RL fails by exploration starvation and Goodharting.** On `Qwen3-30B-A3B` in both Dakota (`199` steps) and Cree (`800` steps, `490,280` anchored tasks), scalar reward climbed (`0.11 → 0.32` and `0.15 → 0.31`) via length and character-overlap shaping while **exact lexical recall stayed at `0.00–0.03`**. A policy cannot reinforce unfamiliar orthographic sequences it never samples.
2. **Word-only SFT teaches the lexicon (`3% → 53%`) but erases multi-turn tool use (`79% → 3%`).** Single-turn question-answer supervision trains the policy to answer immediately rather than calling `LOOKUP:`.
3. **Mixed-turn SFT + post-SFT GRPO + executable rules resolve the trade-off:**
  - **Stage 1 (Mixed-Trajectory SFT):** Adding environment-verified, turn-split `LOOKUP:` conversations to word tasks on `Inkling-2-Small` (`69,461` rows, 3 passes, `$33.70`) lifted memory recall **`3.0% → 83.5%`**, unseen word-family rules **`44.3% → 81.6%`**, kept 1-hop and 2-hop lookup at **`100%`**, and compressed median output length **`730 → 11` tokens**.
  - **Stage 2 (Post-SFT GRPO):** Starting GRPO from a word-only SFT checkpoint on `Qwen3.5-4B` (`30` steps, `$1.12`) restored dictionary lookup (**`0.00 → 0.85`** 1-hop, **`0.63`** 2-hop) and lifted unseen-family POS (**`0.38 → 0.73`**) and root analysis (**`0.48 → 0.58`**).
  - **Executable Morphology Verifier (`lexgym/rules.py`):** Compiling grammar paradigms into deterministic checks (`attested` / `licensed` / `rejected`) explains **`73.6%`** (`81.0%` diacritic-insensitive) of inflected forms in held-out word families on CPU while catching `98` orthographic extraction errors in gold data.

---

## Measured artifact inventory

| Corpus / Stage | Source Witness | Structured Yield | Post-Training Surface | Published Open Artifacts |
|---|---|---|---|---|
| **Volume 1: Dakota (`Dakota1890`)** | Riggs (1890), *A Dakota-English Dictionary* (665 scan pp.) | `24,224` entries, `12,135` word families, `5,279` two-witness exact pairs, `1,497` grammar rules | `69,461` mixed SFT rows · `68,911` RL tasks · `5,884` frozen eval tasks | HF Graph, Full Rollout Traces (tokens + logprobs), `Inkling-2-Small` & `Qwen3.5-4B` adapters, Prime Env `harleycooper/riggs1890-lexgym`, 2 live Spaces |
| **Volume 2: Cree (`Cree1865`)** | Watkins (1865), *A Dictionary of the Cree Language* (501 scan pp., `cihm_41985`) | `463` page JSONs, `19,560` deduped entries (`4,049` multi-variant) | `18,463 / 972` SFT · `38,870` anchors → **`490,280` balanced RL rows** ("Cree Contract") + `38,868` fluency tasks | HF Model Card `HarleyCooper/Cree1865`, Prime Env `harleycooper/cree1865-dictionary-qa` (`v0.2.0`), W&B `hda2wqhl`, live Space |
| **Volume 3 (Next): Southeastern BC (`Dawson1884`)** | Tolmie & Dawson (1884), *Comparative Vocabularies of the Indian Tribes of BC* + Map | Georeferenced 1884 dialect distribution map (`DawsonMap`) + parallel regional wordlists | Sparse language-isolate (**Ktunaxa / Kootenay**) adaptation via mixed SFT + mandatory `LOOKUP:` grounding + `attested`/`licensed` gate | High-res SE BC survey plates & georeferencing toolkit ready for extraction |

---

## What is portable vs. language-parameterized

- **Portable across all volumes:** Two-witness graph builder, zero-overlap word-family splitter, anchored clue expansion ("vary the question surface, never synthesize an unattested target"), turn-prefix-aligned `LOOKUP:` trajectory replay, span-only deterministic scorers with anti-hack unit probes, Tinker SFT→GRPO launchers, and full token/logprob trace writers.
- **Language-specific configuration:** Alphabet & glyph-canonicalization map (`orthography.py`), headword stress/syllable parser, compiled `MorphRule` affix inventory (`rules.py`), and community governance rules.

---

## Responsible framing & Indigenous data sovereignty

1. **Archival fidelity ≠ contemporary fluency.** Riggs (1890), Watkins (1865), and Tolmie & Dawson (1884) are colonial-era missionary and geological survey records. Agreement with a 19th-century source establishes a bounded, hallucination-resistant baseline ("fluent to the dictionary"), never authority over living **Dakota**, **Cree (nēhiyawēwin)**, or **Ktunaxa** speech.
2. **Consent-respecting bootstrap.** Starting from public-domain historical scans avoids harvesting living speakers' recordings or community portals without permission while making every model prediction traceable to a printed page image.
3. **Speaker-owned second stage (OCAP® / CARE).** The archival LoRA checkpoint is built to be handed over alongside a structured correction protocol — `(prompt, flawed archival output, fluent speaker narrative correction)` — so partner communities hold both the correction dataset and the resulting modern adapter weights.
