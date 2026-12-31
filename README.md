# Can INTELLECT-4 learn Dakota1890?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HarleyCoops/Dakota1890/blob/main/cookbook/dakota1890_chain_walkthrough.ipynb)
![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![Post-Training](https://img.shields.io/badge/Post--Training-SFT%20%E2%86%92%20GRPO%20%2B%20Verifier-0b5a6b.svg)
![Corpora](https://img.shields.io/badge/Volumes-Dakota%201890%20%C2%B7%20Cree%201865%20%C2%B7%20Dawson%201884-9a4a12.svg)

<a href="Public/Dictionary.jpeg"><img align="right" width="220" src="Public/Dictionary.jpeg" alt="Title page of Stephen Return Riggs’s A Dakota-English Dictionary, edited by James Owen Dorsey and published in Washington in 1890"></a>

In 1890, Stephen Return Riggs’s *A Dakota-English Dictionary* went to press. In 2026, we put entries from the archive in front of a language model running on a Raspberry Pi 5. **How much of a language’s structure can a model infer from dictionary entries and a few grammatical rules?**

Dakota1890 turns the archive into questions a model can attempt and answers we can check against the page. We extracted **24,224 entries**, grouped them into **12,135 word families** and collected **1,497 extraction records**, including **697 grammar records**.

Take *ćaġa*. Riggs gives both “ice” and “to freeze, become ice.” In a [paired lookup](docs/experiments/dakota-single-04/#what-changed-with-dictionary-evidence), we asked Prime Intellect’s INTELLECT-4 for the noun, then reversed the entries and asked again. The model switched from B to A and chose **“ice” both times**. The noun label was visible. Could it use the same kind of evidence to build a sentence?

<br clear="right">

**How much can a model learn from one correction?** If we show it where *wa* goes in one verb, can it place *wa* in another? We can test that question using the book alone.

[Weight-space editing](#can-intellect-4-learn-dakota) · [Full-weight 35B SFT to GRPO](#full-weight-qwen36-35b-a3b-on-prime-intellect--30-december-2026) · [First results](#what-the-pilot-produced) · [Next experiment](#one-update-from-the-book) · [Run the pipeline](#an-open-pipeline-anyone-can-run)

## Can Intellect-4 Learn Dakota?

**Yes—and we do not have to blindly retrain 284 billion parameters to fix specific grammatical blind spots.** We can watch the exact geometric shape inside `PrimeIntellect/INTELLECT-4` where a morphological error occurs, solve a closed-form mathematical repair on an orthogonal null surface ("3rd surface") so normal capabilities never feel the edit, and ship that repair as a **`120.8 KiB` `.subp` weight-space adapter** that runs natively on a **16 GB Raspberry Pi 5** on top of the untouched `67.91 GB` base model.

### 1. Watching the geometric shape that makes the error

On 25 December 2026 ([`dakota-single-04`](docs/experiments/dakota-single-04/README.md)), frozen `284B INTELLECT-4` read Riggs's 1852 sentence *wowapi waŋ duha* ("thou hast a book", scan 75, §119) and returned `"He has a book"` or `"I have a book"` on every trial—keeping the book every time while misrouting the 2nd-person singular prefix `du-`. Two days later (27–28 December), attempting brute-force full-parameter Muon SFT across `284B INTELLECT-4` on cloud clusters stalled at `0` steps across `8` runs (`SM120` shared-memory limits and launcher flags; [forensic ledger](https://github.com/HarleyCoops/Substrate/blob/main/09-looped-wsp-pi5/dakota_prime/README.md)), underscoring why full-weight retraining is the wrong tool for targeted structural repairs.

Instead, on `1x NVIDIA H200` (`121.3 s` total), we instrumented Layer 42's shared SwiGLU down-projection $W_{\text{down}} \in \mathbb{R}^{4096 \times 2048}$ (`y = W_down k`) and measured the full-rank $2048 \times 2048$ activation covariance $C_0 = \frac{1}{N_0} K_0 K_0^T = Q \Lambda Q^T$ across $N_0 = 2,764$ multi-domain tokens:

- **Extreme concentration of existing knowledge:** **`95%` of all background SwiGLU traffic** passes through just **`8 / 2,048` dimensions** (`99%` through `103` dimensions).
- **The 896-dimensional "3rd surface":** The quietest **`896` eigenvectors** (`43.75%` of Layer 42's width) carry only **`0.04%`** of normal model traffic (`99.96%` blocked), yet *wowapi waŋ duha*'s activation key $k_*$ retains non-zero projection $P k_* \neq 0$ onto that orthogonal null subspace ($P = Q_{\text{null}} Q_{\text{null}}^T$).

```mermaid
flowchart LR
  ERR["1. Observe Error Geometry (Layer 42)\nwowapi wan duha -> 'he has a book'\n95% of base traffic sits in 8/2048 axes"]
  SURF["2. Project onto 3rd Surface (896 Null Axes)\nV = P K* (K*^T P K* + gamma I)^-1\n99.96% of background variance blocked"]
  ADAPT["3. Export 120.8 KiB dakota_duha.subp\nRank-5 FP32 overlay, 0 gradient steps\nSHA-256 locked to 67.91 GB Pi 5 store"]
  PI5["4. Execute Natively on 16 GB Pi 5\nZero-libc ARMv8.2-A NEON overlay\nsunkawakan wan duha -> 'thou hast a horse'"]

  ERR --> SURF --> ADAPT --> PI5
```

![Five-act 3D Manim film showing Layer-42 SwiGLU eigenvalues, pre-edit error gradients slamming into the background canyon, the 120.8 KiB dakota_duha.subp 3rd-surface basin deformation, cross-noun gradient collapse on book/horse/money, and contrastive 3-person sub-basin carving](docs/experiments/dakota-weight-editing-pi5/film/third_surface_gradients.gif)

*Gradients on the Third Surface (`43.40 s`, `1280x720 @ 30fps`, `1,302` frames). Built from the `2,048` measured Layer-42 SwiGLU eigenvalues (`N0 = 2,764` tokens on `1x H200`) and all `7` native Raspberry Pi 5 `284B` hardware probes: [Watch 720p30 master MP4](https://github.com/HarleyCoops/Dakota1890/releases/download/dakota-third-surface-pi5-2026-12-29/third_surface_gradients_720p30.mp4) · [4-act contact sheet](docs/experiments/dakota-weight-editing-pi5/film/third_surface_gradients_contact_sheet.png) · [Manim `ThreeDScene` & 6-stage dossier](docs/experiments/dakota-weight-editing-pi5/film/third_surface_gradients_3d.py) · [Hugging Face `.subp` adapters](https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface)*

### 2. Fixing that math error at that spot—and answering the horse question on a Pi 5

Solving $\Delta W = U^T V$ in closed form from **one single compiled sentence** (*wowapi waŋ duha* -> `"thou hast a book"`, rank `5`, zero gradient steps) produced [`dakota_duha.subp`](docs/experiments/dakota-weight-editing-pi5/dakota_duha.subp) (`120.8 KiB`, `0.00017%` of the `67.91 GB` store). When hot-loaded into [Substrate's freestanding zero-`libc` ARMv8.2-A assembly engine](https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/edit) (`190 KiB` static ELF) on the Raspberry Pi 5 (`O_RDONLY` NVMe store untouched), it directly answered our 26 December question (*"Tomorrow the sentence is about a horse. Does the speaker have to explain the same distinction again?"*):

| Native Raspberry Pi 5 `284B` Probe | Dakota Input | Unpatched `284B INTELLECT-4` | With `120.8 KiB` `dakota_duha.subp` | Top-1 `'th'` Prob |
|---|---|---|---|---:|
| **Direct recall** (sole compiled example) | *wowapi waŋ duha* | `'he has a book" ('` | **`'thou hast a book"'`** | **`99.97%`** |
| **Unseen archive paraphrase** | *wowapi waŋ duha* | `'he has a book" —'` | **`'thou hast a book"'`** | **`99.62%`** |
| **Unseen noun transfer (horse)** | *śuŋkawakaŋ waŋ duha* | `'a horse has a tail."'` | **`'thou hast a horse."'`** | **`98.27%`** |
| **Unseen noun transfer (dog/horse stem)** | *śuŋka waŋ duha* | `'a horse I have" or'` | **`'thou hast a horse."'`** | **`89.02%`** |
| **Unseen noun transfer (silver/money)** | *mazaska duha* | `'money has it" or "'` | **`'thou hast money." Rig'`** | **`73.39%`** |
| **Person-specificity control (1SG)** | *wowapi waŋ bduha* | `'I have a book." Rig'` | `'thou hast a book"'` *(1-example over-application)* | `99.94%` |
| **Person-specificity control (3SG)** | *wowapi waŋ yuha* | `'he has a book" ('` | `'thou hast a book"'` *(1-example over-application)* | `99.93%` |

Three results stand out from the hardware traces ([full Pi 5 experiment dossier & JSON log](docs/experiments/dakota-weight-editing-pi5/README.md)):

1. **It edits compositional concepts, not memorized strings:** Neither *śuŋkawakaŋ* ("horse") nor *mazaska* ("money") appeared anywhere in `dakota_duha.subp`, yet the Pi 5 flipped `'a horse has a tail."'` to **`'thou hast a horse."'`** and `'money has it"'` to **`'thou hast money."'`** without leaking `"book"`. Because earlier layers already represent the nouns and English conjugation, fixing the Layer-42 key-value readout composed automatically across nouns.
2. **The 1SG / 3SG controls expose the exact contrastive rule for paradigm edits:** Unpatched `INTELLECT-4` already knew 1SG *bduha* (`"I have a book"`) and 3SG *yuha* (`"he has a book"`), and collapsed 2SG *duha* into that shared `-uha` stem cluster. A **1-sentence positive-only** edit binds `"thou hast"` to the shared `-uha` stem vector—enabling cross-noun transfer while also pulling *bduha*/*yuha*. Solving the **3-person minimal paradigm** $K_* = [k_{\text{bduha}}, k_{\text{duha}}, k_{\text{yuha}}]$ simultaneously via $(K_*^T P K_* + \gamma I)^{-1}$ orthogonalizes `du-` against `bd-` and `y-` on the same 3rd surface.
3. **Linear multi-patch stacking & `0.000000e+00` instant rollback:** Stacking `dakota_duha.subp` simultaneously on the Pi 5 alongside a `24.7 KiB` `6EQUJ5` astronomy repair and a `1,009.7 KiB` 10-fact policy adapter left `17 * 23 = 391` (`KL = 0.00276` nats) and Li Bai's `床前明月光 -> 疑是地上霜` (`KL = 0.00126` nats) token-exact, while `CLEAR_PATCHES` reverted all `129,280` logits to **`0.000000e+00` drift**.

### 3. Two weight-space programming regimes working together on the Pi 5

Direct weight-space editing gives `INTELLECT-4` two complementary ways to engage with Riggs's 1890 archive locally on a 16 GB Raspberry Pi 5 without cloud APIs:

| Weight-Space Regime on Raspberry Pi 5 | Artifact Size | How Weights Are Constructed | Verified Capability & Scope |
|---|---:|---|---|
| **3rd-Surface Null-Space Overlays (`.subp` / `SUBPATCH1`)** | `24 KiB` – `1 MiB` on `67.91 GB` `INTELLECT-4` | Closed-form $V = P K_* (K_*^T P K_* + \gamma I)^{-1}$ at Layer 42 (`0` gradient steps) | Repairs specific morphological & factual blind spots inside the full `284B` reasoner with cross-noun composition and `0.000e+00` rollback (`1` to `~10^3` targeted rules) |
| **Analytically Compiled Looped Transformers (`.wsp` / `SUBWSP1`)** | `132 KiB` rules / `4.88 MiB` full Riggs graph (`dakota-riggs-pi5`) | Compiled directly from `Dakota1890` graph & §48/§55 rules (`0` training, `$0.00` compute) | **`99.95%` exact (`0.9996` reward)** across all `5,884` LexGym tasks in **`1.085 ms` median**, 5-hop etymology walks, and 1- to 22-weight dialect/affix surgery ([Substrate `09-looped-wsp-pi5`](https://github.com/HarleyCoops/Substrate/tree/main/09-looped-wsp-pi5)) |

[Inspect `dakota_duha.subp` & all 7 Pi 5 hardware traces](docs/experiments/dakota-weight-editing-pi5/README.md) · [Hugging Face `INTELLECT-4-SUBPATCH1-ThirdSurface`](https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface) · [GitHub Release](https://github.com/HarleyCoops/Dakota1890/releases/tag/dakota-third-surface-pi5-2026-12-29) · [Explore Substrate's `AlphaEdit-MoE` compiler & live Pi 5 Workbench](https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/edit) · [Explore compiled `dakota-riggs-pi5` circuits](https://github.com/HarleyCoops/Substrate/tree/main/09-looped-wsp-pi5)

## Full-weight Qwen3.6-35B-A3B on Prime Intellect · 30 December 2026

**What happens when we train a full-weight 35B mixture-of-experts student end-to-end on the leak-free book curriculum and follow it with verifier-backed GRPO?** After auditing why full-weight `284B` jobs stalled on cloud hardware ([forensic postmortem](experiments/prime_full_pipeline/README.md)), we trained full-weight **`Qwen/Qwen3.6-35B-A3B`** (`35B` total / `3B` active 256-expert MoE + Gated DeltaNet hybrid, `67.0 GiB` BF16, `enable_thinking = false`) across both stages on Prime Intellect Hosted Training (`H100_80GB` SXM5 with Muon).

```mermaid
flowchart LR
  DATA["Leak-Free Book Corpus\n9,850 train / 1,090 val / 1,195 test families\n0 family overlap, 19,847 MCP lookup traces"]
  SFT["Stage 1: Full-Weight Muon SFT\n8x H100_80GB (EP=8, 240 steps, 15.22M tok)\nval/loss: 1.3842 -> 0.5252 (step 125) -> 0.4975"]
  ENV["verifiers.v1 @0.1.3\nDakota1890FullTaskset + In-Process Harness\n450-item eval epoch in 4.7-9.0s (0% trunc)"]
  RL["Stage 2: Verifier GRPO RL from step_120\n16x H100_80GB (80 steps in 12m 1s)\n100% MCP lookup, 50% Grammar 48/55 at step_40"]

  DATA --> SFT
  SFT -->|"pre-sharpening elbow (step_120)"| RL
  ENV --> RL
```

### 1. Leak-free dataset contract and Stage 1 full-weight Muon SFT (`yzzztjlszvoefxxh1opjcypz`)

Earlier corpus drafts flattened multi-turn lookup tasks into single-turn `ANSWER:` completions (teaching the model to skip dictionary calls) and leaked held-out items into SFT. [`build_dakota_sft_parquet.py`](experiments/prime_full_pipeline/build_dakota_sft_parquet.py) enforces a strict 3-way word-family partition (`9,850` `train` / `1,090` `val` / `1,195` `test` families; `0` cross-split family overlaps; `0` leaked exclusive held-out Dakota surface forms across dictionary cards, grammar rules, and interlinear texts) and compiles **`175,987` deduplicated training rows** (`15,269,071` tokens, including `19,847` multi-turn MCP `lookup_entry` trajectories and `14,115` Riggs Grammar §§48/55 `wa/ya/ma/ni` marker-placement items) alongside **`7,478` unseen-family validation rows** ([`corpus_summary.json`](experiments/prime_full_pipeline/corpus_summary.json)).

Across `240` full-weight Muon steps on `8x H100_80GB` (`EP = 8`, `lr = 1e-5`, global batch `16` at `4,096` packed context, `15,220,424` trained tokens, `0` NaNs), unseen-family `val/loss` dropped from **`1.3842`** (`ppl 3.9915`) at Step `1` to **`0.5252`** (`ppl 1.6907`) at Step `125` (`96.9%` of total reduction) and **`0.4975`** (`ppl 1.6446`) at Step `225`. The exported Stage 1 `step_240` BF16 safetensors are published at [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT), while the balanced Stage 2 Verifier GRPO `step_40` BF16 safetensors are published at [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL) and served live with multi-turn `lookup_entry` dictionary grounding on [`HarleyCooper/Dakota1890-Qwen`](https://huggingface.co/spaces/HarleyCooper/Dakota1890-Qwen) ([model card](MODEL_CARD.md)).

### 2. Why initialize GRPO at the `step_120` elbow + zero-subprocess `verifiers.v1` (`@0.1.3`)

1. **Pre-sharpening RL initialization (`--init-step 120`):** Because `96.9%` of unseen-family validation loss reduction occurred by Step `125` while Steps `125 -> 240` shaved only `-0.0277` nats and nudged cold MoE expert fraction upward (`0.2165 -> 0.2386`), initializing Stage 2 GRPO from `yzzztjlszvoefxxh1opjcypz-step_120` preserved higher sampling entropy and wider within-group reward spread (`pass@8 - pass@1`) for `advantage_range` admission.
2. **In-process async HTTP/MCP harness ([`environments/dakota1890_full_pipeline/`](environments/dakota1890_full_pipeline/)):** Short `9.3`-token Dakota answers caused `prime-rl`'s adaptive concurrency controller to dispatch `1,800+` simultaneous episodes into a single CPU env-server pod, stalling subprocess-per-rollout harnesses. Exporting [`DakotaInProcessHarness`](environments/dakota1890_full_pipeline/dakota1890_full_pipeline/harness.py) and zero-I/O [`DakotaInProcessBackend`](environments/dakota1890_full_pipeline/dakota1890_full_pipeline/runtime.py) in [`harleycooper/dakota1890-full-pipeline@0.1.3`](https://app.primeintellect.ai/dashboard/environments/harleycooper/dakota1890-full-pipeline) cut `450`-rollout evaluation epochs from `2m 48s` to **`4.7–9.0s`** (`18.7x` faster, `0.0%` truncation) and completed all **`80` full-weight GRPO steps** (`pgnd3yfbmwxm5i3gh05x1a64`, `16x H100_80GB`: `8x` Muon trainer + `8x` DEP8 vLLM, `batch_size = 128`, `group_size = 8`) in **`12m 1s`** step-loop wall time.

| Online Held-Out `test` Eval (`450` frozen tasks/epoch) | `heldout_closed_book` `avg@1` (`gated`) | `exact_syllabify` | `exact_place` (§§48/55) | `exact_pos` | `exact_root` | `exact_inflect` | `heldout_tool_lookup` `avg@1` (`1-hop` / `2-hop`) | `recall_volume` `avg@1` (`baseline`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 0** (`SFT step_120`) | `0.4779` (`0.4679`) | `0.5769` | `0.4167` | `0.3472` | `0.1765` | `0.0000` | **`1.0000`** (`1.0000` / `1.0000`) | `0.0246` (`0.0350`) |
| **Step 20** | `0.4469` (`0.4399`) | `0.5769` | `0.4167` | `0.3056` | `0.0588` | `0.0000` | **`1.0000`** (`1.0000` / `1.0000`) | `0.0255` (`0.0362`) |
| **Step 40** (`step_40`) | `0.4639` (`0.4579`) | `0.5641` | **`0.5000`** | `0.3194` | **`0.1765`** | `0.0000` | `0.9800` (`0.9747` / `1.0000`) | `0.0209` (`0.0316`) |
| **Step 60** (`step_60`) | `0.4319` (`0.4229`) | `0.5641` | `0.4167` | `0.2500` | `0.0588` | **`0.0476`** | **`1.0000`** (`1.0000` / `1.0000`) | `0.0211` (`0.0294`) |
| **Step 80** (`step_80`) | `0.4279` (`0.4209`) | **`0.5769`** | `0.4167` | `0.2361` | `0.1176` | **`0.0476`** | **`1.0000`** (`1.0000` / `1.0000`) | `0.0202` (`0.0299`) |

Three empirical takeaways emerge from the conditional per-skill sub-ledger ([`pipeline_run_state.json`](experiments/prime_full_pipeline/pipeline_run_state.json)):

1. **Dictionary tool grounding (`100.0%`) vs. 0.5-epoch closed-book recall (`2.5%`):** On unseen `test` word families, MCP `lookup_entry` holds **`100/100` (`1.0000`)** exact accuracy across both 1-hop `lookup_gloss` and 2-hop `lookup_root_gloss` (`0.0%` ungrounded guesses, `1.21` mean lookups), while closed-book rare gloss recall stays at `0.0202–0.0255` (`0%` exact), proving zero holdout contamination and clean tool-read gating.
2. **Targeted gains on morphological insertion and inflection:** Unseen Riggs Grammar §§48/55 pronoun marker placement (`exact_place`) rose `+8.3` points from `41.7%` at Step `0` to **`50.0%`** at Step `40` (`pgnd3yfbmwxm5i3gh05x1a64-step_40`), and unseen-family morphological inflection (`exact_inflect`) unlocked from `0.0%` to **`4.8%`** by Steps `60–80` (`pgnd3yfbmwxm5i3gh05x1a64-step_80`), with `exact_syllabify` holding at `57.7%`.
3. **Why per-skill sub-ledgers and KL anchoring matter at 35B scale:** Filtering out zero-advantage groups without an explicit KL reference penalty concentrated policy updates on multi-token generation and drifted discrete `pos` labels after Step `40` (`34.7% -> 31.9% -> 23.6%`), mirroring our Seed-17 `Qwen3.5-4B` `Arm G` vs. `Arm G + KL (0.05)` result below. Policy entropy (`0.300 -> 0.476`) and trainer-engine mismatch KL (`0.0042` nats) remained well-behaved throughout.

[Try `Qwen3.6-35B-A3B-Dakota1890-RL` (`step_40` BF16)](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL) · [Stage 1 `Qwen3.6-35B-A3B-Dakota1890-SFT` (`step_240` BF16)](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT) · [ZeroGPU Space (`Dakota1890-Qwen`, `lookup_entry` wired)](https://huggingface.co/spaces/HarleyCooper/Dakota1890-Qwen) · [Prime `verifiers.v1` Env (`dakota1890-full-pipeline@0.1.3`)](https://app.primeintellect.ai/dashboard/environments/harleycooper/dakota1890-full-pipeline) · [Configs, postmortem & run ledger](experiments/prime_full_pipeline/README.md) · [Model card](MODEL_CARD.md)

## First curriculum test · 26 December 2026

**Can we turn one entry into several questions and still prove each answer from the book?** On 26 December we tested the data pipeline and replayed known answers in the two local Prime Intellect environments before training the full-weight `Qwen/Qwen3.6-35B-A3B` student reported above on 30 December.

This experiment uses [Riggs’s 1852 *Grammar and Dictionary of the Dakota Language*](grammardictionar00riggrich.pdf) as its only source of Dakota forms, meanings and rules. A teacher model can rephrase the English. The answer key always comes from the entry. The pilot excludes outside language examples and speaker-reviewed samples from training and evaluation.

### From a definition to a grammar problem

1. **Reverse the entry.** Scan page 97 pairs *aćopa* with “to wade into the water for any thing.” The teacher asked, “What is the Dakota word that means ‘to wade into the water for anything’?”
2. **Apply a rule.** Section 48 permits inserting *wa*. Which listed form of *aćopa* can we recover with one insertion?
3. **Check the answer independently.** Only *aćowapa* appears in the entry and fits the insertion rule. Removing *wa* recovers *aćopa*. The auditor also tries a misplaced insertion and checks that it fails exact scoring.

The English wording check rejected a proposed rewrite of “to cut or split the feather from a quill” as “to separate or divide something into smaller parts.” A grammatical answer could still teach the wrong meaning, so we check the definition before building the follow-up.

### What the pilot produced

| Measure | Result |
| --- | ---: |
| Dictionary entries represented in the training set | 8,072 |
| Unique training prompts | 350,003 |
| Single-turn questions | 331,512 |
| Tool questions requiring one or two lookups | 16,140 + 2,351 |
| Grammar questions within the single-turn set | 14,122 |
| Distinct entry and marker pairs behind those grammar questions | 2,048 |
| Assistant turns selected for mixed supervised fine-tuning | 58,328 |

**Where the variation came from.** The local teacher proposed 78 questions. We kept 19 distinct questions directly, including four definition rewrites, and built 21 grammar follow-ups from them. Another 68,105 questions reuse wording from the teacher and 281,858 use hand-written patterns. The counts measure question variety. Many questions share a dictionary fact.

**What the gyms verified.** [Dakota1890](environments/dakota_grammar_translation/) loaded 14,122 training and 179 development questions. The two implemented checks cover placement of *wa*, *ya*, *ma* and *ni* under §§48 and 55. [Lexgym](environments/riggs1890_lexgym/) replayed all 18,491 lookup paths against a training-only index. The local adapter gave zero credit for returning the answer without making the required calls.

[Rebuild the pilot](lexgym/synthetic/README.md#rebuild-and-replay) · [Inspect the teacher replies](lexgym/synthetic/pilot.jsonl) · [Build counts and hashes](lexgym/synthetic/results/build.json) · [Replay results](lexgym/synthetic/results/audit.json)

### Next experiments

1. **Scale per-entry rewrites.** Generate a fresh batch for entries with listed inflections. Track how many genuinely different definitions survive, how many lose a qualifier, and how many new entries gain a grammar problem.
2. **Expand grammar coverage.** Work through the 697 grammar records. For each new executable rule, record the page, require a separate dictionary witness, and test a plausible wrong answer. Report the number of new entry and rule pairs.
3. **Measure what the student learns.** Compare the same small base model after QA alone, after QA with lookup trajectories, and after mixed training followed by grammar RL. Hold word families fixed across runs. Score recall on new wording, successful one- and two-hop lookups, and exact forms on unseen families separately. Use the 179 development cases to tune the grammar stage and reserve the 190 test cases for the final comparison.
4. **Ask the student to choose the marker.** The placement questions specify the marker. Some give the stem directly and others ask the model to recover it from a definition. Where the book identifies both forms, change only “I” to “you” and leave out the marker. Count the pair as correct only if the student gets both forms right. Repeat on unfamiliar verbs, then in longer passages with a reference translation.

## Six prompts on a Raspberry Pi 5

We prepared the quantized weights on GPUs. Then [Substrate’s handwritten ARM64 engine](https://github.com/HarleyCoops/Substrate/tree/91324facf621a352a67ca897b1cd914bfe26748a/08-intellect4-pi5) ran INTELLECT-4 locally on the Pi’s CPU. The Pi needed no GPU or cloud inference API. We kept the weights fixed and changed what the model could read.

| What the Pi received | What INTELLECT-4 returned |
| --- | --- |
| Six English prompts together | It reached 2,048 tokens without showing a translation. |
| The same prompts with vocabulary notes and a plural rule | Six numbered responses in 839 tokens. Two of the four with reference answers matched. The other two added *kiŋ*. |

We ran each condition once. The notes helped the model finish this attempt. Which grammatical distinctions could it carry into a new sentence?

## Dakota field notes · 25 December 2026

For a separate test, we used **two H200 GPUs** to run 15 sentences under three decoding policies, with a fresh context and no hints or tools. The historical examples come from Riggs’s [1852 grammar](grammardictionar00riggrich.pdf). A match tells us how closely a reply follows one historical rendering. Contemporary Dakota speakers are the authorities on the language.

**Who has the book?** In his 1852 grammar, Riggs translates *wowapi waŋ duha* as “thou hast a book.” In three unaided trials, INTELLECT-4 answered “He has a book” twice and “I have a book” once. It kept the noun every time and changed the possessor every time.

Across **45 single-sentence trials**, the model gave 20 numbered answers. Seventeen trials looped, five reached the token limit and three missed the requested format. One of 33 trials with an archival reference matched exactly. The remaining 12 had no answer key and are excluded from the exact-match count.

[Read the examples and two Raspberry Pi pilots](docs/experiments/dakota-single-04/) · [Inspect all 45 outcomes](docs/experiments/dakota-single-04/trials.csv)

**What would convince us?** Keep the book. Change only who has it. Then test the same distinction on unfamiliar verbs for which the book gives both forms.

We can also trace the computation behind a reply. In a [separate routing study](https://github.com/HarleyCoops/Substrate/tree/91324facf621a352a67ca897b1cd914bfe26748a/08-intellect4-pi5/pi/results/2026-12-25-router-boundaries), Substrate recorded which six experts INTELLECT-4 selected at each of 4,920 decisions shared by the Pi and an H200. Those traces let us study how the model chose its experts. Judging the translation remains a separate question.

## How far can one correction travel?

Suppose a speaker explains why the model got the book right but the person wrong. Tomorrow the sentence is about a horse. Does the speaker have to explain the same distinction again?

We can ask for the same meaning in different ways, change the person while keeping the verb fixed, and have the model look up related forms. We hope the model learns to represent grammatical person in a way it can reuse across sentences. A single correction could then change how it handles a whole set of examples. The opposite is possible too. Repeating a historical pattern thousands of times might make it harder to revise.

### One update from the book

**Start here when resuming.** Before generating more questions, set aside a small group of word families for a one-example learning test. Use families from the training pool so the 179 development and 190 final grammar cases stay untouched. Remove every occurrence of the reserved forms from training questions, answers, teacher inputs and lookup results. Save the entry IDs and page references before training.

For example, the entry for *aćopa* lists both *aćowapa* and *aćoyapa*. If we teach the first form, can the model recover the second? Both forms already appear in the pilot, so this example requires a fresh split. It illustrates three different outcomes worth measuring.

| Test after one update | What would count as success? |
| --- | --- |
| Direct recall | Give *aćowapa* again when asked for the form with *wa*. |
| Transfer within the entry | Produce the withheld *aćoyapa* when asked for the form with *ya*. |
| Transfer across families | Place *wa* correctly in a different, unseen verb whose inflection the dictionary records. |

Score each frozen checkpoint first. Give a copy one update on the same dictionary pair, then repeat the probes with lookup disabled. Keep an unchanged copy as a control. Count each entry and marker once, regardless of how many ways we asked the question.

Report **related answers gained and lost per update** alongside new errors on unrelated items. Repeat the checks after later updates to measure forgetting. A model that already knows most answers has fewer opportunities to improve, so publish the starting scores and the number of initial errors too.

This tests learning from withheld evidence. To test correction of an established mistake, first identify a wrong answer the model gives consistently across phrasings. Track whether it changes after seeing the cited form. Neither result can tell us which historical usages speakers today would want to change.

### Comparing training histories

**First, train from the book alone.** Add a dictionary-pairs baseline to the [three planned training conditions](lexgym/synthetic/README.md#first-training-experiment). Use the same base model, word-family splits and supervised token budget. Continue a copy of the lookup-trained model with grammar reinforcement learning (RL). Score and freeze all four checkpoints. Run the book-only test on separate copies of each. Record the extra RL budget so we can compare it with an equal amount of additional supervised training.

![Proposed comparison: four book-only training conditions, followed only with community approval by the same corrections on separate copies. Test recall, transfer and unrelated skills.](https://mermaid.ink/img/pako:eNpVk11v2jAUhv_KURDVJoWt4XtoqsSHQGq52KDabnLjOCeNhWNHthmlFf99xyaFEimSffw-x6_fxO8R1zlGk6jdfhdKuAm8p5ErscI0mqRRxiwN4qb0hxnBMomW1khWaOWWrBLyGLSWKduxaEQRCL-6FW_nPsmofg1VKRTOtdQmlFuD-2E2vk-jkwekPvCSGXfuzvfm3xn2DDMBV2R2WzMu1Ast9e6pZJjafSqNqFSzPD9Pkz5Nc8FeDKt-Xapdzx0Mq2ua_xW5Kz059tXSVXLNMpT-jM7s8XQ6tdupupiD51mqALZf0mjLKgSfEFRkSwJTORy0yaHwoQgf09eghU7nAaZELAR3QitmjlAzYezPzHx_0MoH-Ek5I-W8RL7DPAjsUVH8TnD4fTe9Uc69i8-rQe99SK13-xpqw2hHjjfUgijSwlUXB47aKPBJVczAZt0wU7iDGb1zeheBXxK_NIhvGFpYrg2NpIRC7w1w77zWQrmP8y-h842wFWHTnNUOuK4pHTgIVwJtCtYHSV0Mhng-uI3PQVfVnv7LI1h0NqgdmspLgpeVF67C8JHkG-TeCMnCiZqemJNRe0DTND7rn0j_TH-PLdCA0wFQeAB8ZVUtL1_vLF6H5g6tC7q9MiiZb2x3QsoPLZfM2gUWkFGsUNDKpIXjoltksXVG73DS6g1HCUti7u_ApJX0ej8G7AYttcwbNOn3BoPuBW2mDVqE5watUZPxBs55MUC8wsloOBxd9u32i_74AsM0nsXzeBF8X6vbeBnsXCubeBU_xk_xutkriqOKPgcTOd3Z0-k_WPhh_g?type=png&bgColor=ffffff&width=1200)

### A separate, community-directed study

**The second stage belongs to the community.** If a community chooses to run the study, its speakers decide where a correction applies and what counts as a good answer. Each correction would pair the prompt and the model’s attempt with a speaker’s explanation. We would use the same approved set and the same training budget to adapt separate copies of all four models. The original archival models stay intact.

The main measure is **improvement on unseen, relevant examples per correction**. Compare each model with its own score before adaptation. Report recall of the corrected sentence separately from transfer to new wording and unfamiliar word families. Also count new errors on unrelated examples and cases where the model applies a correction too broadly. Getting the original sentence right again is a useful result, but it doesn’t answer the question about the horse.

### Visualizing a correction

For the book-only test, plot each probe’s change in answer probability beside its exact result before and after the update. Group rows by direct recall, related forms and unrelated controls. For each layer, record the size of the parameter change and the cosine similarity between the update example’s gradient and each probe’s gradient **before** training. Keep probe gradients out of the update.

On a mixture-of-experts model, replay identical token sequences before and after the update and mark where expert selection changed. This lets us ask whether routing changes coincide with transfer or forgetting. A routing change alone cannot establish which expert caused the improvement. Any extension of these measurements to community data would follow the community’s terms.

## An open pipeline anyone can run

Our goal is an open-source pipeline that anyone can run and adapt. A teacher, a language program or an independent researcher should be able to start with a dictionary and grammar they have permission to use, build a local model, trace an answer back to the page and test a correction. Each language needs its own rules and examples. Communities decide whether to train a model and whether any of their materials, corrections or weights leave their care.

The following tools are available today.

- [Run the small offline example](docs/reproduction.md) with `python -m tools.reproduce fixture` from a full checkout. It checks the compiler and scoring on a CPU without an account or GPU.
- [Rebuild the Dakota curriculum and replay both gyms](lexgym/synthetic/README.md#rebuild-and-replay) using the saved teacher replies. This checks the data without training a model.
- [Try the local reviewer](docs/operator-guide.md) to inspect a citation, record a correction or restrict an entry. A correction recorded locally is not permission to train on it or publish it.

## Archival Dictionaries as Verifiable Post-Training Environments

The same pipeline takes Dakota and Cree dictionary scans through extraction, supervised fine-tuning and reinforcement learning with executable checks. The 1884 Dawson vocabularies of southeastern British Columbia are next.

![From archival dictionary to verifier-backed post-training](docs/assets/overview/pipeline_dictionary_to_rl.png)

## Why this project exists

Frontier open post-training relies heavily on **Reinforcement Learning with Verifiable Rewards (RLVR)**, yet outside math and code, turning structured human knowledge into honest, non-hackable training loops remains brittle. Low-resource and endangered languages make every post-training failure mode immediately visible:

1. **Cold RL hits an exploration wall and Goodharts partial credit.** Across independent GRPO runs on both **Dakota** (Riggs 1890) and **Cree** (Watkins 1865) with `Qwen3-30B-A3B`, composite reward climbed (`0.11 → 0.32` in Dakota; `0.15 → 0.31` in Cree) while **exact lexical match stayed at `0.00–0.03`**. Per-channel reward ledgers showed why: policy gradients cannot reinforce token sequences the base model never samples, so optimization flows entirely into format compliance (`~0.95`) and character overlap (`0.42–0.62`).
2. **Naive SFT teaches the lexicon (`3% → 53%`) but destroys tool use (`79% → 3%`).** Supervised fine-tuning on single-turn dictionary pairs gives the model lexical support, but teaches it to answer immediately on every prompt — wiping out multi-turn dictionary lookup on `Qwen3.5-4B` and `Qwen3.6-35B`.
3. **Separating what SFT and RL do fixes both.** Combining **mixed-trajectory SFT** (word tasks + replayed multi-turn `LOOKUP:` episodes) with **post-SFT GRPO and executable morphology verifiers** lifts memory recall from **`3.0%` to `83.5%`**, reaches **`81.6%`** on unseen word-family rules, keeps 1-hop and 2-hop dictionary tool use at **`100%`**, and restores lost tool behavior (`0.00 → 0.85`) when starting from a word-only checkpoint — with no LLM judge anywhere in the training loop.

| Surface | Live link / repository path |
|---|---|
| **End-to-end Colab walkthrough** | [Open `dakota1890_chain_walkthrough.ipynb` in Colab](https://colab.research.google.com/github/HarleyCoops/Dakota1890/blob/main/cookbook/dakota1890_chain_walkthrough.ipynb) · [`cookbook/dakota1890_chain_walkthrough.ipynb`](cookbook/dakota1890_chain_walkthrough.ipynb) (free CPU verifiers + anti-hack probes, optional <$0.05 Tinker RL step, live T4 adapter eval) |
| **Interactive showcase & deck** | [`docs/showcase/index.html`](docs/showcase/index.html) · [`docs/presentation/index.html`](docs/presentation/index.html) |
| **Live demos (Hugging Face Spaces)** | [Dakota1890 Qwen3.6-35B (`Dakota1890-Qwen`, RL `step_40` + `lookup_entry`)](https://huggingface.co/spaces/HarleyCooper/Dakota1890-Qwen) · [Dakota Lexicon Gym (`riggs1890-lexgym`)](https://huggingface.co/spaces/HarleyCooper/riggs1890-lexgym) · [Dakota Rule Checker (`v1` compiled 17-edit)](https://huggingface.co/spaces/HarleyCooper/riggs1890-rule-checker) · [Cree1865 Tinker Inference](https://huggingface.co/spaces/HarleyCooper/Cree1865-Tinker-Inference) · [Tolmie & Dawson 1884 Viewer](https://huggingface.co/spaces/HarleyCooper/TolmieDawson-1884-Viewer) |
| **Cookbook** | [harleycoops.github.io/Dakota1890/cookbook](https://harleycoops.github.io/Dakota1890/cookbook/) and [`cookbook/`](cookbook/) |
| **Prime Intellect `verifiers` Hub** | [`harleycooper/dakota1890-full-pipeline@0.1.3`](https://app.primeintellect.ai/dashboard/environments/harleycooper/dakota1890-full-pipeline) (`verifiers.v1`, `environments/dakota1890_full_pipeline/`) · [`harleycooper/dakota1890`](https://app.primeintellect.ai/dashboard/environments/harleycooper/dakota1890) · [`harleycooper/riggs1890-lexgym`](https://app.primeintellect.ai/dashboard/environments/harleycooper/riggs1890-lexgym) (`environments/riggs1890_lexgym/`) · `harleycooper/cree1865-dictionary-qa` |
| **Published adapters & models** | [`Qwen3.6-35B-A3B-Dakota1890-RL`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL) (full-weight Stage 2 GRPO `step_40` BF16) · [`Qwen3.6-35B-A3B-Dakota1890-SFT`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT) (full-weight Stage 1 `step_240` BF16) · [`Inkling-2-Small-Riggs1890-lexgym`](https://huggingface.co/HarleyCooper/Inkling-2-Small-Riggs1890-lexgym) · [`Qwen3.5-4B-Riggs1890-lexgym-pilot`](https://huggingface.co/HarleyCooper/Qwen3.5-4B-Riggs1890-lexgym-pilot) · [`Qwen3.6-35B-A3B-Dakota1890-GRPO`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-GRPO) · [`HarleyCooper/Cree1865`](https://huggingface.co/HarleyCooper/Cree1865) |
| **Open datasets & full rollout traces** | [`riggs1890-lexicon-graph`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexicon-graph) · [`riggs1890-lexgym-traces`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexgym-traces) (tokens, logprobs, ledgers, [`rl-smoke-800tok`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexgym-traces/tree/main/rl_smoke_2026_11_13/qwen3.5-4b/rl-smoke-800tok)) · [`riggs1890-verifier-loop`](https://huggingface.co/datasets/HarleyCooper/riggs1890-verifier-loop) · [`cree1865-watkins-dictionary-qa`](https://huggingface.co/datasets/HarleyCooper/cree1865-watkins-dictionary-qa) |
| **Weights & Biases logs** | [Dakota `riggs1890-lexgym`](https://forge.coreweave.com/wandb/christian-cooper-us/riggs1890-lexgym) · [Pilot runs](https://wandb.ai/christian-cooper-us/riggs1890-lexgym) · [Cree `hda2wqhl` dashboard](https://wandb.ai/christian-cooper-us/thinking-machines-qwen3-30b/runs/hda2wqhl) |

![Live demo: a memory question, then a two-hop dictionary lookup](cookbook/assets/demo.gif)

---

## One compiler across three Indigenous volumes

The repository is structured around a portable post-training hypothesis: **if a language has one structured archival witness, we can compile it into an auditable model that is faithful to that source ("fluent to the dictionary"), expose its exact error channels, and hand open adapter weights to contemporary speakers for governance and correction.**

![Three historical volumes, one portable post-training architecture](docs/assets/overview/three_volumes_triptych.png)

| Dimension | Volume 1: Dakota (`Dakota1890`) | Volume 2: Cree (`Cree1865`) | Volume 3 (Next): Southeastern BC (`Dawson1884`) |
|---|---|---|---|
| **Historical source** | S. R. Riggs, *A Dakota-English Dictionary* (1890), public domain | Rev. E. A. Watkins, *A Dictionary of the Cree Language* (1865, `cihm_41985`) | W. F. Tolmie & G. M. Dawson, *Comparative Vocabularies of the Indian Tribes of BC* + Map (1884) |
| **Language family & region** | Siouan (Dakota) | Algonquian (Cree / nēhiyawēwin continuum) | **Ktunaxa (Kootenay, language isolate)** & neighboring SE British Columbia peoples |
| **Source structure** | 665 scan pp.: 62 grammar pp. + Part I (`Dakota→English`) & Part II (`English→Dakota`) | 501 scan pp.: pronunciation/loanword preface + Part I (`English→Cree`) & Part II (`Cree→English`) | Parallel comparative vocabulary tables + georeferenced 1884 dialect distribution map |
| **Extraction yield** | **24,224** dictionary entries (336 pp.) + **1,497** extraction records (697 grammar records), **12,135** word families | **19,560** deduplicated entries (463 pp.), **4,049** multi-variant entries | Next ingestion target: sparse multi-column regional lexical lists + map-linked provenance |
| **Dataset & split contract** | **56,120** word SFT rows + **13,341** replayed lookup turns (`69,461` mixed SFT); **68,911** RL tasks; 10% family holdout; two-witness gold (`5,279` exact) | **18,463 / 972** SFT split; **38,870** bidirectional anchors expanded via the **Cree Contract** to **490,280** balanced RL rows (varied clues, fixed dictionary targets) | Cross-volume transfer test: few-shot dictionary lookup + strict `attested` vs. `licensed` separation under high sparsity |
| **Post-training & verifier status** | **Complete:** Full-weight `Qwen3.6-35B-A3B` SFT→GRPO on Prime H100s (`100%` MCP lookup, `50%` Grammar §§48/55), Mixed SFT (`Inkling-2-Small`, 83.5% recall, 100% lookup), SFT→GRPO (`Qwen3.5-4B`), and executable morphology checker (`lexgym/rules.py`) | **Ported & benchmarked:** Multi-reference deterministic `cree` verifier (`v0.2.0`), 800-step Tinker GRPO diagnostic (`hda2wqhl`), plus `38,868` fluency/repair tasks | **Planned extension:** Apply mixed-turn SFT → gated GRPO recipe directly, bypassing cold-RL exploration failure |

### Featured companion work: Cree1865 (`Watkins 1865`)

[`docs/cree1865_source_dossier/CREE1865_SOURCE_DOSSIER.md`](docs/cree1865_source_dossier/CREE1865_SOURCE_DOSSIER.md) documents how the pipeline ported to Rev. E. A. Watkins' 1865 Cree dictionary without changing the core architecture. Two design contributions came directly out of `Cree1865` and now feed back into the unified loop:

- **The Cree Contract (anchored synthetic expansion).** A dictionary provides high-precision lexical anchors (`19,560` entries → `38,870` bidirectional tasks) but narrow conversational phrasing. The Cree expansion pipeline generates `6` prompt surface variants per anchor (`272,090` raw → **`490,280` direction-balanced training rows** with `2,048` held-out probes) under one invariant: *the generator may vary the question surface, never the target Cree form*.
- **Multi-reference correctness gating (`v0.2.0`).** Natural dictionaries map one English gloss to multiple valid Cree headwords and dialectical spellings (`4,049` multi-variant entries). Rather than penalizing valid synonyms, `cree_answer_key.py` groups forward and reverse attestations into an accepted reference set while capping surface-similarity shaping (`char_f1` + `orthography_recall` + `concise_length` ≤ `0.25`) below any true lexical match (`0.75`).

![Cree1865 reward ledger on Qwen3-30B-A3B across 800 steps](docs/assets/overview/cree_full_run_dashboard.png)

### Extending next to Southeastern British Columbia: the 1884 Dawson vocabularies & map

![Tolmie and Dawson 1884 linguistic map cropped to Southeastern British Columbia and Ktunaxa territory](docs/assets/overview/dawson_1884_se_bc_kootenay.jpg)

Our next target extends the pipeline from dense 500–600 page missionary dictionaries to **W. F. Tolmie and George M. Dawson's *Comparative Vocabularies of the Indian Tribes of British Columbia, with a Map Illustrating Distribution* (Geological and Natural History Survey of Canada, 1884)**, focusing on the Indigenous peoples of **Southeastern British Columbia** — centered on **Ktunaxa (Kootenay)**, a language isolate (`Kootenaha` on Dawson's map: Upper Kootanie, Lower Kootanie, and Tobacco Plains Kootanie), alongside neighboring Interior communities.

Why Dawson (1884) is the decisive systems test for this post-training recipe:

1. **Extreme lexical sparsity + language-isolate orthography.** Unlike Dakota or Cree, Ktunaxa has no close genealogical relatives in pretraining corpora, and 19th-century geological survey wordlists contain hundreds rather than tens of thousands of entries. Cold RL is guaranteed to stall; **mixed-trajectory SFT + multi-turn `LOOKUP:` tool grounding** lets a small adapter memorize every attested form while consulting the source verbatim rather than hallucinating.
2. **Tabular multi-dialect provenance.** Comparative columns require layout-aware VLM extraction linked to georeferenced survey boundaries so dialectal variants (Upper vs. Lower Kootenay) are never flattened into a synthetic standard.
3. **Governance-first boundary.** An 1884 government survey list is a colonial contact artifact, not living Ktunaxa authority. Choosing public-domain historical scans avoids scraping contemporary community media without consent, while our `attested` / `licensed` / `rejected` ledger ensures any model built from Dawson's pages is explicitly framed as an inspectable, correctable starting point for Indigenous language holders under OCAP® and CARE principles.

---

## Stage-by-stage pipeline: `Dictionary → Extraction → Dataset → SFT → RL`

Everything in `lexgym/` builds reproducibly from page-level VLM extractions with zero manual editing of task rows.

![Anatomy of one word family across the five pipeline stages](docs/assets/overview/entry_lifecycle_trace.png)

### Stage 1 & 2: Archival scan to canonical lexicon graph (`lexgym/orthography.py`, `lexgym/build_graph.py`)

![The two witnesses: Dakota-English entries (scan page 100) beside English-Dakota entries (scan page 376)](docs/collages/dataset_two_witnesses.jpg)

Riggs (1890) and Watkins (1865) both print two internal halves (`Indigenous → English` and `English → Indigenous`). Rather than flattening page OCR into text chunks, VLM extraction parses each column into structured records and `build_graph.py` cross-checks one half against the other:

| Dakota `lexgym` graph measure | Count | Integrity rule |
|---|---:|---|
| Extracted dictionary entries (336 scan pages) | 24,224 | Carries `entry_id`, `scan_page`, and source image filename |
| Dakota → English entries (pages 95–370) | 16,980 | Raw VLM string preserved alongside canonical orthography |
| – Trusted syllable division & single stress mark | 16,227 | Verified by `parse_headword()` before entering `syllabify` |
| – Entries listing inflected forms / derivation links | 5,583 / 3,657 | Builds connected morphological families |
| English → Dakota entries (pages 371–430) | 7,244 | 10,779 total Dakota surface forms |
| – **Two-witness exact matches** | **5,279** | Appears identically in both halves; **sole gold for `en_to_dak`** |
| – Near matches differing only by `n` / `ŋ` | 1,494 | Quarantined from exact gold into an OCR re-read worklist |
| Connected word families (root + derived closure) | 12,135 | **10% of families held out**; `pytest` asserts zero family overlap |

**Canonical orthography as an explicit hypothesis.** Vision models transcribe 19th-century letterpress inconsistently (e.g., four Unicode variants for `ŋ`, or reading `é` where Riggs printed `ć`). `lexgym/orthography.py` normalizes known glyph drift deterministically; any form still containing an out-of-alphabet character remains in the graph for auditing but is **blocked from ever becoming a gold target**.

### Stage 3: Verifiable task bank & replayed tool trajectories (`lexgym/tasks.py`, `cookbook/build_mixed_sft.py`)

From the lexicon graph, `lexgym/tasks.py` compiles **eight deterministic task types** across two strictly separated evaluation regimes:

- **`eval_heldout_rule` (5,284 tasks / 900 balanced benchmark subset):** Built exclusively from the 10% held-out word families that never appear in training. Measures **rule generalization and multi-turn tool use**.
- **`eval_recall` (600 tasks):** Tests training-split vocabulary (`gloss` and `en_to_dak`), because an unseen root's arbitrary meaning cannot be guessed from phonology alone. Explicitly reported as **memory of the volume**.

| Task | Turns | Prompt → Expected target | Deterministic verifier (`lexgym/scoring.py`) | RL train | Held-out / Recall |
|---|:---:|---|---|---:|---:|
| `syllabify` | 1 | Plain word → Riggs syllable division + accent (`a-hi'-yo-ka-siŋ`) | `1.0` exact; else `0.6 × boundary_f1 + 0.2 × stress_ok`; **`0` if any letter changes** | 13,990 | 1,446 held-out |
| `pos` | 1 | Dakota word → Riggs POS tag (`v. a.`, `n.`, `adv.`) | Closed-set exact match (`1.0` or `0.0`) | 13,985 | 1,443 held-out |
| `inflect` | 1 | Headword + POS → printed inflected forms | Set F1 over normalized forms | 4,936 | 482 held-out |
| `root` | 1 | Derived headword → parent root headword(s) | Set F1 over normalized roots | 3,060 | 287 held-out |
| `gloss` | 1 | Dakota headword → English definition | Content-token F1 | 13,562 | 300 recall |
| `en_to_dak` | 1 | English gloss + POS → two-witness Dakota form | `1.0` if in two-witness set; `0.7` if only `n`/`ŋ` differs | 3,369 | 300 recall |
| `lookup_gloss` | ≤ 4 | Unseen Dakota word + `LOOKUP:` tool → English gloss | Content-token F1 **on final `ANSWER:` span only** | 13,562 | 1,401 held-out |
| `lookup_root_gloss` | ≤ 4 | Derived word + **2-hop** `LOOKUP:` (word → root → gloss) | Content-token F1 **on final `ANSWER:` span only** | 2,447 | 225 held-out |

![A two-hop lookup conversation](cookbook/assets/lookup_conversation.png)

**Why multi-turn SFT rows are split per assistant turn.** To prevent SFT from erasing tool-calling, `cookbook/build_mixed_sft.py` synthesizes solved 1-hop (`3,000`) and 2-hop (`2,447`) lookup episodes directly from the lookup index (no teacher LLM needed), replays every episode against `lexgym` to verify it scores `1.0`, and **emits one training row per assistant turn** (`13,341` lookup rows + `56,120` word rows = **`69,461` mixed SFT rows**). Splitting per turn guarantees identical token prefixes at train and inference time even when chat renderers strip prior reasoning blocks.

### Stage 4 & 5: Mixed SFT → Verifier-backed GRPO & executable morphology (`lexgym/train_sft.py`, `lexgym/train_rl.py`, `lexgym/rules.py`)

Both training stages run on **Thinking Machines Tinker** (`tinker==0.39.0`, `tinker-cookbook==0.6.1`), while the exact same environment and scorer ship standalone as [`harleycooper/riggs1890-lexgym`](https://app.primeintellect.ai/dashboard/environments/harleycooper/riggs1890-lexgym) for Prime Intellect's `verifiers` stack.

1. **Stage 1 — Mixed-Trajectory SFT (`train_sft.py`):** LoRA rank 32 cross-entropy over assistant completions. Establishes vocabulary recall, orthographic precision, syllabification rules, concise formatting, and multi-hop `LOOKUP:` syntax.
2. **Stage 2 — Post-SFT GRPO (`train_rl.py`):** Group-rollout policy optimization (`Env`, `EnvGroupBuilder`, importance-sampling loss with group-centered advantages) initialized from the SFT checkpoint. Shapes multi-turn lookup reliability, abstention/format discipline, and morphological consistency under hard guardrails.
3. **Executable Morphology Verifier (`lexgym/rules.py` & [`docs/verifier_loop_spec.md`](docs/verifier_loop_spec.md)):** Compiles Riggs' grammar (pages 40–57) into deterministic Python checks that triage every candidate word form into three strict buckets:
  - **`attested`** — printed in the archival source and passes alphabet/shape gates → **eligible for Gold**.
  - **`licensed`** — generated from an attested stem by an admitted morphological rule, but unprinted in Riggs → **usable in an experimental SFT arm only; never promoted to Gold without a fluent speaker or second witness**.
  - **`rejected`** — violates alphabet, stress/syllable grammar, or stem constraints → **excluded and fed back as negative signal**.

---

## Empirical results & post-training diagnostics

![Post-training diagnostics across Dakota 1890 and Cree 1865](docs/assets/overview/sft_to_rl_ablation_matrix.png)

### 1. Mixed-trajectory SFT on Inkling 2 Small (`$33.70` on Tinker)

Three passes over the 69,461-row mixed dataset (`thinkingmachines/Inkling-2-Small`, LoRA rank 32, batch size 128, 1,620 total steps, `22.47M` trained tokens) lifted memory recall from **`3.0%` to `83.5%`** while keeping 1-hop and 2-hop tool lookup at **`100%`**.

![Recall and lookup scores by training pass, Inkling 2 Small against two Qwen models](cookbook/assets/learning_curve.png)

| Exact match (1,500 frozen tasks, temp 0) | Base `Inkling-2-Small` | Pass 1 (`$11.23`) | Pass 2 (`$22.47`) | Pass 3 (`$33.70`) |
|---|---:|---:|---:|---:|
| **Recall from memory (600 tasks)** | 0.030 | 0.295 | 0.637 | **0.835** |
| – Dakota → English definition | 0.007 | 0.223 | 0.510 | **0.817** |
| – English → Dakota (two-witness) | 0.053 | 0.367 | 0.763 | **0.853** |
| **Held-out word families (900 tasks)** | 0.443 | 0.814 | 0.820 | **0.816** |
| – Dictionary lookup, 1 hop | 0.767 | 1.000 | 1.000 | **1.000** |
| – Dictionary lookup, 2 hops (word → root → gloss) | 0.893 | 1.000 | 1.000 | **1.000** |
| – Syllable division and accent | 0.327 | 0.867 | 0.913 | **0.907** |
| – Root recovery | 0.380 | 0.820 | 0.740 | **0.773** |
| – Part of speech | 0.293 | 0.693 | 0.753 | **0.720** |
| – Inflected forms | 0.000 | 0.507 | 0.513 | **0.493** |
| **All 1,500 tasks** | 0.278 | 0.607 | 0.747 | **0.823** |

![Run dashboard: loss, scores, cost against recall, and tokens written per answer](cookbook/assets/run_dashboard.png)

Key readout from the W&B logs and [`riggs1890-lexgym-traces`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexgym-traces):

- **Memorization vs. generalization separate cleanly by pass.** Held-out word-family accuracy saturates after **Pass 1** (`0.443 → 0.814 → 0.816`), showing structural rules of the dictionary transfer immediately. Passes 2 and 3 buy lexical memory (`0.295 → 0.835`), coinciding with held-out token NLL rising from `0.33` to `0.48` in Pass 3.
- **55× inference token compression.** Base `Inkling-2-Small` emitted a median of `730` tokens per task (`1.27M` evaluation tokens); after SFT it emits a median of `11` tokens (`23K` total).

![Exact match by task and checkpoint](cookbook/assets/task_heatmap.png)

### 2. Two-stage SFT → GRPO pilot (`$4.73` on `Qwen3.5-4B`)

Before adding lookup rows to SFT, our controlled pilot on `Qwen/Qwen3.5-4B` (`$3.61` SFT + `$1.12` RL for 30 GRPO steps × 32 tasks × 8 rollouts; W&B runs [`m54egdyu`](https://wandb.ai/christian-cooper-us/riggs1890-lexgym/runs/m54egdyu) and [`0zl8gdkw`](https://wandb.ai/christian-cooper-us/riggs1890-lexgym/runs/0zl8gdkw)) demonstrated what post-SFT RL contributes:

![Pilot evaluation by task and stage](docs/experiments/lexgym_pilot_2026-11-10/charts/pilot_eval_by_stage.png)

| Task (40 per type, frozen eval) | Split | Base `Qwen3.5-4B` | After word-only SFT | After SFT + 30 GRPO steps |
|---|---|---:|---:|---:|
| `syllabify` | held-out families | 0.00 | **0.83** | **0.83** |
| `pos` | held-out families | 0.05 | 0.38 | **0.73** |
| `root` | held-out families | 0.00 | 0.48 | **0.58** |
| `inflect` | held-out families | 0.00 | 0.30 | **0.38** |
| `lookup_gloss` (1 hop) | held-out families | 0.50 | 0.00 | **0.85** |
| `lookup_root_gloss` (2 hops) | held-out families | 0.10 | 0.00 | **0.63** |

Word-only SFT drove `lookup` to `0.00`; **30 steps of GRPO recovered and surpassed base tool use** (`100%` target entry reached on 1-hop, `78%` on 2-hop) while nearly doubling held-out POS accuracy (`0.38 → 0.73`).

### 2b. Controlled Seed-17 `Qwen3.5-4B` Ablation (Exploratory, Isolated Training Lookup Index)

To isolate **data vs. model** on the same `Qwen/Qwen3.5-4B` base weights and enforce strict training-time tool isolation (`lookup_index_train.json`, excluding all 1,411 held-out headwords), we ran Arms `A`, `B`, `C`, `F`, `G`, and `G + KL (0.05)` of [Experiment 1](experiments/community_compiler/configs/exp1_rl_beyond_sft.json) on Seed 17 and scored all six checkpoints on the exact same `900` frozen evaluation tasks (`300` held-out + `600` recall) with `10,000` paired family-cluster bootstrap resamples (full details & Tinker checkpoints in [`docs/reproducibility-report.md`](docs/reproducibility-report.md)):

| Exact Match (`n = 900`, `Qwen/Qwen3.5-4B`, Seed 17) | Arm A (Base) | Arm B (Word-only SFT, 1 ep) | Arm C (Mixed SFT, 1 ep) | Arm F (Gated GRPO from C, 40 steps) | Arm G (Morph-Verified GRPO from C, 40 steps) | Arm G + KL (`kl=0.05`, 40 steps) |
|---|---:|---:|---:|---:|---:|---:|
| **Recall (`n = 600`, training vocab)** | 0.000 | 0.032 | 0.040 | 0.040 | 0.043 | **0.043** |
| **Held-out Combined (`n = 300`, unseen families)** | 0.193 | 0.437 | **0.753** | 0.750 | 0.737 | 0.743 |
| – 1-hop `lookup_gloss` (`n = 50`) | 0.780 | 0.000 | **1.000** | **1.000** | **1.000** | **1.000** |
| – 2-hop `lookup_root_gloss` (`n = 50`) | 0.220 | 0.020 | **1.000** | **1.000** | **1.000** | **1.000** |
| – `syllabify` (`n = 50`) | 0.000 | 0.820 | 0.820 | **0.840** | 0.800 | 0.820 |
| – `pos` (`n = 50`) | 0.140 | 0.660 | **0.700** | 0.640 | 0.640 | 0.660 |
| – `root` (`n = 50`) | 0.020 | **0.660** | 0.540 | 0.520 | 0.460 | 0.480 |
| – `inflect` (`n = 50`) | 0.000 | 0.460 | 0.460 | 0.500 | **0.520** | 0.500 |
| **Unaided Structural Macro (`n = 200`)** | 0.040 | 0.650 | **0.630** | 0.625 | 0.605 | 0.615 |

Key exploratory readouts (1 seed — exploratory, not confirmatory):
- **Data, not model, preserves lookup (`C − B`):** On the exact same `Qwen3.5-4B` base, word-only SFT wiped out tool use (`0.780 → 0.000` 1-hop; `0.220 → 0.020` 2-hop), while mixed-trajectory SFT drove both to **`1.000`** (paired 1-hop `+1.000` 95% CI `[+1.000, +1.000]`; 2-hop `+0.980` 95% CI `[+0.938, +1.000]`).
- **Honest null finding for short post-SFT GRPO on 1-pass SFT (`F − C`, `G_kl0p05 − C`):** Across all three 40-step GRPO variants on top of 1-epoch Mixed SFT (`F`, `G`, and `G + KL 0.05`), Level 2 Mixed SFT still led overall unaided macro (`0.630` vs `0.625` / `0.605` / `0.615`). At 1 SFT epoch recall is still only `4%`, so short GRPO spends much of its budget on dead lexical groups; retaining Level 2 Mixed SFT is cheaper unless longer or higher-recall (3-pass SFT) RL demonstrates a reliable lift across Seeds 17, 29, and 43.
- **KL-anchored morphology GRPO (`G + KL 0.05` vs unanchored `G` and `C`):** Adding orthogonal KL anchoring (`--kl-penalty-coef 0.05`, keeping `kl_policy_base <= 0.016`) recovered `+0.020` on `syllabify`, `pos`, and `root` relative to unanchored Arm G (`unaided macro 0.605 → 0.615`), while holding a clean inflection lift over Arm C (`0.460 → 0.500`, `+0.040` 95% CI `[+0.000, +0.102]`) with `1.000` 1-hop/2-hop lookups and zero recall loss.

### 3. Reward-hacking audit & anti-hack test suite (`tests/test_lexgym.py`)

Every reward rule in `lexgym/scoring.py` was written in response to concrete reward exploits observed during earlier runs ([`docs/experiments/TINKER_GRANT_CLEAN_RERUN.md`](docs/experiments/TINKER_GRANT_CLEAN_RERUN.md)):

| Exploit / failure mode | Where we caught it | Deterministic defense enforced in CI |
|---|---|---|
| **Gold leaked inside reasoning (`<think>`)** | Reasoning models echoing targets in CoT | Scorer extracts **only** text after final `ANSWER:`; unclosed `<think>` scores `0.0` |
| **Candidate dumping / word stuffing** | Long completions listing multiple guesses | Length guard scales reward by `3 / ratio` when span exceeds `3×` gold (>24 chars) |
| **Empty-affix free credit** | Legacy rubric paid `1.0` when `required_affixes=[]` (`10,062` rows) | Removed; tasks have dedicated single-skill verifiers with zero free floors |
| **Prompt / hint echo** | 520 legacy grammar rows leaked pattern hints | Zero hints in prompts; scripted prompt-echo policy verified to score `0.0` |
| **Syllable letter mutation** | Changing `ŋ → n` while guessing hyphens | `syllabify` checks `letters_ok` gate first; any character edit forces `0.0` |
| **`char_dice` surface mirage** | Cold RL `en_to_dak` had 95% mixed groups at `0.03` exact match; Cree `hda2wqhl` hit `0.31` scalar at `0.00` exact | Next GRPO ablation removes `char_dice` from training gradient (kept in ledger only) |

### 4. Executable morphology probe & Wave 1 GRPO arms (implemented & running)

Before hand-coding Riggs' verb paradigms, [`tools/verifier_loop/insertion_probe.py`](tools/verifier_loop/insertion_probe.py) tested whether edits learned strictly from training word families explain unseen inflections on held-out families (no GPU):

- **Rules transfer across unseen families:** Just **17 edits** (11 infixes/prefixes like `wa`, `ma`, `uŋ`, `ya` and 6 stem shifts like `y → md`, `ki → we`) explain **`73.6%`** of held-out inflected forms (`81.0%` ignoring diacritics), clearing our `60%` admission gate.
- **Why licensing ≠ attestation:** Those 17 edits license a median of **93 surface forms** per stem (infixing inside the verb 2,089 times vs. prefixing 606 times), whereas Riggs prints 1 or 2. Rules reject malformed hallucinations, while attestation or speaker judgment chooses the lexicalized form.
- **Data debugging byproduct:** Running the checker against gold surfaced **98 inflected forms** where initial accented `é` had been mis-mapped to `ć` (e.g., `ćwahdaku` under `ehdaku`).

After verifying the 800-token Stage 2 plumbing end-to-end (`parse_ok = 1.000` across all rollouts for `$0.06` in [`rl-smoke-800tok`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexgym-traces/tree/main/rl_smoke_2026_11_13/qwen3.5-4b/rl-smoke-800tok)), PR #170 wired **Wave 1 GRPO arms** directly into [`lexgym/train_rl.py`](lexgym/train_rl.py) (`--rl-arm`), [`lexgym/advantages.py`](lexgym/advantages.py), and [`cookbook/launch_full_rl_pass.py`](cookbook/launch_full_rl_pass.py) (which chains 350-step HF Jobs across all 68,911 RL tasks with automatic Tinker state resumption):

| Wave 1 Arm (`--rl-arm`) | Mechanism implemented on `main` | Target hypothesis (scored on frozen held-out & recall exact match) |
|---|---|---|
| **`baseline` (`A0`)** | Full 2,154-step pass (68,911 tasks, batch 32 × group 8, `remove_constant_reward_groups=False` for exact task attribution) | Full-scale reference ledger for dead-group shares and group variance |
| **`a1` (Gated reward)** | Removes `0.25 × char_dice` from `en_to_dak` gradient (`1.0` exact, `0.7` `n`/`ŋ`, else `0.0`); keeps `char_dice` in ledger as diagnostic | Stops RL from optimizing string look-alikes instead of attested Dakota words |
| **`a2` (Scaled advantage)** | `A1` + group-std normalization `(r_i − μ) / max(σ, σ_min)` (`σ_min = 0.25`, [`lexgym/advantages.py`](lexgym/advantages.py)) | Equalizes gradient push across narrow-spread vs. unit-spread task groups |
| **`c1` (KL anchor)** | `A1` + `kl_penalty_coef = 0.05` (`KLReferenceConfig` anchored to the Stage 1 SFT checkpoint) | Holds held-out `syllabify` ≥ `0.83` without drift while multi-turn `LOOKUP:` converges |

Wave 2 conditional follow-ups add component-wise sub-skill advantages, **online dead-group SFT routing** (sending all-zero rollout groups to a cross-entropy step on the same Tinker training client), mixed-group curriculum sampling, and the 4-arm executable verifier loop (`attested` vs. `licensed` vs. unverified synthetic control), before porting the winning 4B loop unchanged to `Inkling-2-Small`'s Pass-3 checkpoint.

---

## Quickstart & reproducibility

### 0. Run the interactive Colab walkthrough (free CPU + free T4 inference)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HarleyCoops/Dakota1890/blob/main/cookbook/dakota1890_chain_walkthrough.ipynb)

[`cookbook/dakota1890_chain_walkthrough.ipynb`](cookbook/dakota1890_chain_walkthrough.ipynb) walks the entire chain in four self-contained sections:
1. Pulls the 68,911 RL tasks, held-out word-family splits, and `lookup_index.json` from [`HarleyCooper/riggs1890-lexicon-graph`](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexicon-graph) (free CPU).
2. Runs [`lexgym/scoring.py`](lexgym/scoring.py) live against exact, near-miss, CoT-leak, unterminated-`<think>`, and mutated-letter probes, printing the full reward ledger (free CPU).
3. Runs an optional 1-step Stage 2 GRPO smoke test on Tinker (`< $0.05` if `TINKER_API_KEY` is set; gracefully skipped otherwise).
4. Loads [`HarleyCooper/Qwen3.5-4B-Riggs1890-lexgym-pilot`](https://huggingface.co/HarleyCooper/Qwen3.5-4B-Riggs1890-lexgym-pilot) on a free Colab T4 GPU, generates on unseen word families + a served `LOOKUP:` entry, and scores outputs live.

### 1. Rebuild the lexicon graph, mixed SFT turns, and run offline verification locally (CPU, < 30s)

Use `requirements-cpu.txt` for the offline CPU compiler and tests (no GPU, API keys, or hosted account required). Three explicit modes keep fixture checks, pinned dataset replay, and full source rebuilds strictly separate (see [`docs/reproduction.md`](docs/reproduction.md)):

```bash
pip install -r requirements-cpu.txt

# Mode 1: rights-cleared offline fixture (no network, tokens, or GPU)
python -m tools.reproduce fixture

# Mode 2: verify pinned generated Hub task files (dataset replay only)
python -m tools.reproduce replay

# Mode 3: full source rebuild from an approved local 336-page extraction directory
python -m tools.reproduce rebuild --extracted data/extracted --run-pytest
```

Equivalent direct module commands (run from repository root without `PYTHONPATH` tricks):

```bash
python -m lexgym.build_graph --extracted data/extracted --manifest lexgym/manifests/riggs1890_manifest.json
python -m lexgym.tasks --seed 42
python -m cookbook.build_mixed_sft --one-hop 3000 --seed 0
python -m pytest tests/test_lexgym.py -q -rs
```

### 1b. Run the Local 1890s Baseline Inference & Community Reviewer App (Offline CPU, Zero Dependencies)

Run a local browser interface (`http://127.0.0.1:8765`) for offline Level 0–1 cited dictionary search, grounded 1-hop/2-hop Riggs (1890) inference with honest abstention, executable morphology checking, non-consensus community review, withdrawal tombstones, checkpoint quarantine, and checksummed bundle export (see [`docs/operator-guide.md`](docs/operator-guide.md)):

```bash
# Offline Level 1 Riggs (1890) grounded baseline + reviewer UI (no accounts or GPU)
python -m reviewer --graph-dir data/lexicon_graph --state-dir lexgym_runs/review_state --port 8765

# Optional: compare a live fine-tuned Tinker or local OpenAI-compatible model side-by-side
python -m reviewer \
  --graph-dir data/lexicon_graph \
  --endpoint-url https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1 \
  --model-id tinker://551aa04a-f385-5fdc-825c-7f47cf3a769d:train:0/sampler_weights/final \
  --port 8765
```

### 2. Install as a standalone `verifiers` environment (no repo checkout needed)

```bash
prime env install harleycooper/riggs1890-lexgym
# or for the companion Cree 1865 environment:
prime env install harleycooper/cree1865-dictionary-qa
```

```python
import verifiers as vf

env = vf.load_environment("riggs1890-lexgym", tasks=["lookup_gloss", "lookup_root_gloss"])
```

### 3. Launch mixed SFT + checkpoint recall curve or Wave 1 GRPO arms on Tinker

```bash
# Stage 1: 3-pass mixed SFT + base & per-pass evaluation + HF trace export (~$35 total)
python cookbook/launch_sft_curve_job.py --model-name thinkingmachines/Inkling-2-Small

# Stage 2: Post-SFT GRPO with explicit arm selection (--rl-arm {baseline,a1,a2,c1})
python -m lexgym.train_rl --model-name Qwen/Qwen3.5-4B \
  --load-checkpoint-path tinker://<stage1-checkpoint> --rl-arm a2 --sigma-min 0.25

# Or chain the full 68,911-task pass / 300-step Wave 1 arms across resumable HF Jobs
python cookbook/launch_full_rl_pass.py --rl-arm a1 --max-steps 300
```

### 4. Regenerate all architecture and ablation figures

```bash
python scripts/build_overview_assets.py
```

---

## Repository map

| Path | Role |
|---|---|
| [`lexgym/`](lexgym/) | Active compiler & training core: `source_manifest.py`, `contracts.py`, `policy.py`, `lineage.py`, `packs/{riggs1890,watkins1865,comparative_table}`, `orthography.py`, `build_graph.py`, `tasks.py`, `scoring.py`, `advantages.py`, `rules.py`, `tinker_env.py`, `train_sft.py`, `train_rl.py`, `evaluate.py` |
| [`lexgym/synthetic/`](lexgym/synthetic/) | Book-only curriculum builder, teacher replies, Prime gym adapters, replay checks and pilot reports |
| [`reviewer/`](reviewer/) | Pure-stdlib local 1890s baseline inference & community reviewer web app (`store.py`, `inference.py`, `server.py`, `static/index.html`) |
| [`tools/reproduce/`](tools/reproduce/) | Explicit `fixture` / `replay` / `rebuild` CPU driver, deterministic double-build release gate, and Level 0–4 bundle packager/restorer |
| [`experiments/community_compiler/`](experiments/community_compiler/) | Frozen protocol, manifests (`exp1`–`exp5`), CPU scarcity/cross-pack runners, paired family-cluster bootstrap, and budget-gated Experiment 1 launcher |
| [`cookbook/`](cookbook/) | End-to-end Colab notebook ([`dakota1890_chain_walkthrough.ipynb`](cookbook/dakota1890_chain_walkthrough.ipynb)), mixed-turn SFT builder (`build_mixed_sft.py`), chunked HF Jobs RL launcher (`launch_full_rl_pass.py`), charts, and live HF Space |
| [`environments/dakota1890_full_pipeline/`](environments/dakota1890_full_pipeline/) | Native `verifiers.v1` environment (`harleycooper/dakota1890-full-pipeline@0.1.3`) with `Dakota1890FullTaskset`, MCP `RiggsLookupToolset`, in-process `DakotaInProcessHarness`, and zero-I/O `DakotaInProcessBackend` |
| [`experiments/prime_full_pipeline/`](experiments/prime_full_pipeline/) | Leak-free `Qwen/Qwen3.6-35B-A3B` SFT parquet compiler, Stage 1 Muon SFT (`8x H100`) & Stage 2 GRPO RL (`16x H100`) configs, postmortem, launcher, and run ledger |
| [`environments/riggs1890_lexgym/`](environments/riggs1890_lexgym/) | Self-contained `verifiers` wheel published on Prime Intellect Hub (68,911 train + 5,884 eval tasks + lookup index) |
| [`tools/verifier_loop/`](tools/verifier_loop/) | CPU morphological insertion probe and gold-cleaning audit scripts |
| [`docs/`](docs/) | [`reproduction.md`](docs/reproduction.md), [`compiler-contract.md`](docs/compiler-contract.md), [`operator-guide.md`](docs/operator-guide.md), [`maintainer-guide.md`](docs/maintainer-guide.md), [`reproducibility-report.md`](docs/reproducibility-report.md), [`paper-outline.md`](docs/paper-outline.md), plus [`cree1865_source_dossier/`](docs/cree1865_source_dossier/), [`showcase/`](docs/showcase/), and [`presentation/`](docs/presentation/) |
| [`docs/EARLIER_GRAMMAR_RUNS_2025_2026.md`](docs/EARLIER_GRAMMAR_RUNS_2025_2026.md) | Archive of the 2025–mid-2026 grammar-only GRPO runs (`0.6B` → `35B`) and legacy rubric audit |

---

## Limits, provenance, and community governance

- **Agreement with an archival book is not living fluency.** Riggs (1890), Watkins (1865), and Tolmie & Dawson (1884) are 19th-century missionary and government survey documents. They record specific historical varieties through outsiders' orthographies and biases. Contemporary **Dakota**, **Cree (nēhiyawēwin)**, and **Ktunaxa** speakers are the sole authorities on their languages.
- **Why start with public-domain scans.** Using bounded public-domain volumes avoids scraping contemporary Indigenous speech without consent and keeps provenance auditable down to the printed scan page.
- **Community-held second stage.** An honest, non-reward-hacked archival adapter is only Stage 1. The intended handoff pairs open LoRA weights with `(prompt, model attempt, speaker narrative correction)` triplets governed under Indigenous data sovereignty frameworks (**OCAP®** and **CARE**), following the pattern piloted with Stoney Nakoda speakers in companion work.
- **Statistical scope.** Current `lexgym` pilot and `Inkling-2-Small` curves are single-seed runs (`1,500` frozen tasks for Inkling; `320` for the 4B RL pilot), with every rollout trace and configuration published openly so external researchers can inspect or re-score every claim.

## License

Code: **Apache-2.0** ([`LICENSE`](LICENSE)). Historical source texts (Riggs 1890; Watkins 1865; Tolmie & Dawson 1884): **public domain**. Independent research by Christian H. Cooper.
