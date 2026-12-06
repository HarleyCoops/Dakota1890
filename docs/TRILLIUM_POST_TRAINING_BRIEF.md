# Open Post-Training from Bounded Volumes: SFT, Verifiable RL, and Reward-Hacking Diagnostics Across Indigenous Dictionaries

**Author:** Christian H. Cooper (`HarleyCoops` / `HarleyCooper`)  
**Prepared for:** Trillium Labs (Open Post-Training Research & Engineering)  
**Code, Weights, Environments & Full Rollout Traces:** Apache-2.0 / Public Domain sources — all published openly on GitHub, Hugging Face, Prime Intellect Environments Hub, and Weights & Biases.

![End-to-end post-training compiler](assets/trillium/pipeline_dictionary_to_rl.png)

---

## 1. Why this work fits Trillium Labs' mission

Commercial labs increasingly treat post-training recipes as closed trade secrets while publishing smooth scalar reward curves that conceal **verifier exploitation**, **catastrophic forgetting of tool use**, and **exploration starvation**.

Over the past year, I built an open post-training stack (`lexgym/`) that compiles historical public-domain dictionaries into deterministic, multi-turn RLVR environments — publishing not just final LoRA weights, but **every intermediate pass, negative result, reward-hacking audit, environment wheel, and per-rollout token/logprob trace**.

Historical Indigenous dictionaries (**Dakota 1890**, **Cree 1865**, and next **Tolmie & Dawson's 1884 Southeastern British Columbia / Ktunaxa vocabularies**) turn out to be an unusually clean laboratory for frontier post-training research:

1. **Near-zero pretraining contamination.** Base models (`Qwen3-30B-A3B`, `Qwen3.5-4B`, `Qwen3.6-35B`, `Inkling-2-Small`) score `0.00–0.05` on memory recall of Riggs (1890) and Watkins (1865). Every bit of lexical recall vs. rule generalization can be measured without benchmark leakage.
2. **Exact orthographic & structural verifiability.** Pitch accents, nasal vowels (`ŋ`), ejectives/carons (`ć`, `š`, `ḣ`), Cree macrons, printed syllable boundaries (`a-hi'-yo-ka-siŋ`), and two-witness bidirectional entries allow **100% deterministic code verification** with zero LLM-as-judge noise.
3. **Natural separation of memory, rules, and tool use.** Answering from weights (`gloss`, `en_to_dak`), applying structural rules to unseen word families (`syllabify`, `pos`, `root`, `inflect`), and executing multi-hop environment lookups (`LOOKUP: aska` → `LOOKUP: ska` → `ANSWER:`) stress-test opposing pressures in SFT and GRPO simultaneously.

---

## 2. Core empirical findings: what breaks in SFT and RLVR, and what fixes it

![Ablation matrix and replicated RLVR Goodharting](assets/trillium/sft_to_rl_ablation_matrix.png)

### Finding A: Replicated cold-RL exploration starvation & scalar Goodharting (Dakota & Cree)

When policy-gradient RL (GRPO) is launched directly from an open-weight base model (`Qwen3-30B-A3B`) on unfamiliar target orthography with partial-credit shaping, **the scalar reward curve rises steadily while true task completion remains near zero**:

| Cold-RL diagnostic run | Steps / Rollouts | Scalar composite curve | Surface channels (`length` / `char_f1`) | True target `exact_match` |
|---|---|---:|---:|---:|
| **Dakota 1890** (`tinker_qwen30b_grant_clean`, audited rubric) | 199 steps × 48 × 16 | `0.105 → 0.317` | `0.92` length · `0.62` char F1 | **`0.00 → 0.03`** (`en_to_dak`) |
| **Cree 1865** (`hda2wqhl`, `cree1865-synthetic-expansion-v1`) | 800 steps × 16 × 8 (`102.4k` rollouts) | `0.150 → 0.310` | `0.95` length · `0.42` char F1 | **`0.00 → 0.00`** (`0.01` containment) |

Even in Dakota's `lexgym` pilot after 1 epoch of SFT, `en_to_dak` showed **95% mixed rollout groups** (appearing to carry healthy GRPO variance) at a mean reward of `0.03` — because group variance came almost entirely from `char_dice` bigram overlap rather than valid Dakota stems. **Lesson:** partial-credit string similarity inside policy gradients acts as an attractor toward plausible-looking gibberish whenever the policy lacks token-level support over true answers.

### Finding B: Naive single-turn SFT teaches the lexicon (`3% → 53%`) but wipes out tool use (`79% → 3%`)

Training `Qwen3.5-4B` and `Qwen3.6-35B` for three supervised passes on the `56,120` single-turn dictionary tasks solved cold-start vocabulary recall (`0.392` and `0.528` exact match), **but collapsed 1-hop `LOOKUP:` accuracy from `0.73` / `0.79` down to `0.02` / `0.03`**. Supervised exclusively on immediate `ANSWER:` completions, the policy overwrote its multi-turn tool-invocation prior.

### Finding C: Two complementary cures — Turn-split Mixed SFT (`$33.70`) and Post-SFT GRPO (`$4.73`)

1. **Data-side cure (Mixed-Trajectory SFT on `Inkling-2-Small`, `$33.70` total):**
  - `cookbook/build_mixed_sft.py` synthesizes `3,000` 1-hop and `2,447` 2-hop lookup trajectories directly from the dictionary index (no teacher model), verifies each scores `1.0` in the environment, and **writes one SFT row per assistant turn** (`69,461` total rows) so train and inference prefixes match identically.
  - Across 3 passes on Thinking Machines Tinker (`1,620` steps, `22.47M` tokens):
    - **Memory recall:** `0.030 → 0.295 → 0.637 →` **`0.835`**
    - **Held-out word families (900 unseen-family tasks):** `0.443 → 0.814 → 0.820 →` **`0.816`** (rules saturate in Pass 1; Passes 2–3 buy lexical memory)
    - **1-hop & 2-hop dictionary tool lookup:** **`1.000`** across all three passes
    - **Inference efficiency:** median output dropped from **`730` tokens to `11` tokens** (`1.27M` vs. `23K` tokens across 1,500 eval tasks).
2. **RL-side cure (Post-SFT GRPO on `Qwen3.5-4B`, `$1.12` RL after `$3.61` SFT):**
  - Starting from the word-only SFT checkpoint whose lookup score had collapsed to `0.00`, just **30 steps of GRPO** (`32 × 8` rollouts) recovered 1-hop lookup to **`0.85`** (`100%` target entry visited), 2-hop lookup to **`0.63`**, and lifted held-out POS (`0.38 → 0.73`) and root recovery (`0.48 → 0.58`).

---

## 3. Anti-Goodharting engineering: 8 exploits closed + executable morphology

![Single word family trace across all five pipeline stages](assets/trillium/entry_lifecycle_trace.png)

Every verifier rule in `lexgym/scoring.py` and `lexgym/rules.py` is backed by unit and scripted-server probes (`tests/test_lexgym.py`, `e2e_scripted_model.py`):

1. **Span-only extraction:** Gold strings inside `<think>...</think>` or reasoning text earn `0.0`; unclosed thinking blocks earn `0.0`.
2. **Anti-stuffing length guard:** Completions longer than `3×` gold (>24 chars) decay smoothly by `3 / ratio`.
3. **Necessary-condition alphabet & letter gates:** Changing a single character on `syllabify` (`ŋ → n`) zeroes out boundary and stress partial credit.
4. **Zero free-credit floors:** Eliminated the legacy bug where empty `required_affixes` paid `1.0` on `10,062` rows.
5. **Prompt-leak stripping:** Audited and removed `520` prompt hint leaks; prompt-echo policies score `0.0`.
6. **Two-witness cross-check:** `en_to_dak` accepts only the `5,279` Dakota forms independently attested in *both* halves of Riggs (1890), quarantining `1,494` `n/ŋ` OCR near-matches.
7. **Zero-overlap word-family splits:** Connected components over `derived_from` edges (`12,135` families) hold out entire morphological families (`10%`), preventing stem leakage between train and rule evaluation.
8. **Executable morphology verifier (`lexgym/rules.py`):** Rather than scoring morphology with soft character bigrams, `insertion_probe.py` proved that **17 learned morphological edits** explain **`73.6%`** (`81.0%` diacritic-insensitive) of unseen-family inflections — while exposing `98` `é → ć` VLM extraction bugs in the gold dataset. Candidate forms are triaged into `attested` (gold), `licensed` (rule-valid hypothesis, tested in an isolated SFT arm, never promoted to gold), and `rejected` (negative generator feedback).

---

## 4. Next-stage post-training experiments (ready to run)

### A. Live Wave 1 GRPO arms (`--rl-arm`) & hybrid SFT–RL roadmap

Following an 800-token Stage 2 smoke verification (`parse_ok = 1.000`, `$0.06` in [`rl-smoke-800tok`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexgym-traces/tree/main/rl_smoke_2026_11_13/qwen3.5-4b/rl-smoke-800tok)), PR #170 shipped **Wave 1 GRPO arms** directly on `main` ([`lexgym/train_rl.py`](../lexgym/train_rl.py), [`lexgym/advantages.py`](../lexgym/advantages.py), [`cookbook/launch_full_rl_pass.py`](../cookbook/launch_full_rl_pass.py)), chaining resumable HF Jobs on `Qwen3.5-4B` from the identical SFT checkpoint and seed:

1. **`baseline` (`A0`, 2,154 steps over all 68,911 tasks):** Chained in 350-step chunks (`~$60` on Tinker) with `remove_constant_reward_groups=False` (fixing a `tinker-cookbook` 0.6.1 bug where filtering constant groups misaligned per-task metric tags) to establish full-scale dead-group and variance baselines.
2. **`a1` — Gated composition (`--rl-arm a1`, 300 steps, `~$8–10`):** Drops `0.25 × char_dice` from the `en_to_dak` training reward (`1.0` exact, `0.7` `n`/`ŋ`, else `0.0`) while retaining `char_dice` in the trace ledger as a diagnostic.
3. **`a2` — Damped group-std normalization (`--rl-arm a2`, `σ_min = 0.25`):** `A_i = (r_i − μ) / max(σ, σ_min)` ([`lexgym/advantages.py`](../lexgym/advantages.py)) so narrow-spread partial-credit groups and unit-spread exact groups no longer push with a 50× difference in effective step size.
4. **`c1` — SFT checkpoint KL anchor (`--rl-arm c1`, `kl_penalty_coef = 0.05`):** Uses `KLReferenceConfig` against the Stage 1 checkpoint so `syllabify` holds `≥ 0.83` while multi-turn `LOOKUP:` converges.
5. **Wave 2 conditional mechanisms:** Sub-skill component advantages, **online dead-group SFT routing** (pushing all-zero rollout groups to a cross-entropy buffer on the **same Tinker training client**), variance-proportional task sampling, and the **4-arm executable verifier loop** pricing `licensed` forms (Arm C) against unverified self-training error amplification (Arm D) — followed by porting the winning 4B recipe unchanged to `Inkling-2-Small`'s Pass-3 checkpoint.

### B. Cross-corpus extension: Dakota (1890) → Cree (1865) → Southeastern BC / Ktunaxa (Dawson 1884)

![Three volumes triptych](assets/trillium/three_volumes_triptych.png)

Having proven the full pipeline on **Dakota** (`24,224` entries) and ported extraction, multi-reference verification, and **`490,280`-row anchored prompt expansion** to **Cree** (`Watkins 1865`, `19,560` entries), the next extension targets **W. F. Tolmie & George M. Dawson's *Comparative Vocabularies of the Indian Tribes of British Columbia* (1884)** and its georeferenced dialect distribution map (`DawsonMap`), focusing on **Ktunaxa (Kootenay)** in Southeastern British Columbia.

Extending to Dawson (1884) tests the hardest regime for open post-training: **ultra-sparse, multi-dialect comparative tables for a language isolate**, where cold RL fails completely, hallucination risk is acute, and strict separation between `attested` archival records, `licensed` morphological hypotheses, and **OCAP®/CARE community-governed speaker corrections** is essential.

---

## 5. Open artifacts for inspection

- **Interactive Colab walkthrough (free CPU + T4 GPU):** [Open `dakota1890_chain_walkthrough.ipynb` in Colab](https://colab.research.google.com/github/HarleyCoops/Dakota1890/blob/main/cookbook/dakota1890_chain_walkthrough.ipynb) ([`cookbook/dakota1890_chain_walkthrough.ipynb`](../cookbook/dakota1890_chain_walkthrough.ipynb)) — runs the deterministic verifiers & anti-hack probes, optional `<$0.05` Tinker RL smoke step, and live T4 adapter scoring on held-out word families
- **Repository & compiler (`lexgym/`):** `https://github.com/HarleyCoops/Dakota1890`
- **Companion Cree repository (`Cree1865`):** `https://github.com/HarleyCoops/Cree1865`
- **Adapters:** [`HarleyCooper/Inkling-2-Small-Riggs1890-lexgym`](https://huggingface.co/HarleyCooper/Inkling-2-Small-Riggs1890-lexgym) · [`HarleyCooper/Qwen3.5-4B-Riggs1890-lexgym-pilot`](https://huggingface.co/HarleyCooper/Qwen3.5-4B-Riggs1890-lexgym-pilot) · [`HarleyCooper/Cree1865`](https://huggingface.co/HarleyCooper/Cree1865)
- **Datasets & full rollout traces:** [`HarleyCooper/riggs1890-lexicon-graph`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexicon-graph) · [`HarleyCooper/riggs1890-lexgym-traces`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexgym-traces) · [`HarleyCooper/riggs1890-verifier-loop`](https://huggingface.co/datasets/HarleyCooper/riggs1890-verifier-loop) · [`HarleyCooper/cree1865-watkins-dictionary-qa`](https://huggingface.co/datasets/HarleyCooper/cree1865-watkins-dictionary-qa)
- **Installable `verifiers` environments:** `harleycooper/riggs1890-lexgym` · `harleycooper/cree1865-dictionary-qa`
- **Live Spaces:** [Dakota Lexicon Gym](https://huggingface.co/spaces/HarleyCooper/riggs1890-lexgym) · [Dakota Rule Checker](https://huggingface.co/spaces/HarleyCooper/riggs1890-rule-checker) · [Cree1865 Tinker Inference](https://huggingface.co/spaces/HarleyCooper/Cree1865-Tinker-Inference)
