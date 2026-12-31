---
license: apache-2.0
base_model: Qwen/Qwen3.6-35B-A3B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
- dak
- en
datasets:
- HarleyCooper/riggs1890-lexicon-graph
- HarleyCooper/Dakota-Grammar-RL
tags:
- dakota
- dakota1890
- indigenous-languages
- low-resource-language
- historical-linguistics
- reinforcement-learning
- grpo
- verifiers
- mcp
- tool-use
- qwen3_5_moe
- safetensors
widget:
  - text: "Which listed form of “kasaka” is obtained by inserting “wa” once?"
---

# Dakota1890 · Qwen3.6-35B-A3B Model Card (Full-Weight SFT -> Verifier GRPO & LoRA)

This document is the repository model card for [`HarleyCoops/Dakota1890`](https://github.com/HarleyCoops/Dakota1890) checkpoints trained on `Qwen/Qwen3.6-35B-A3B` (`35B` total / `3B` active 256-expert MoE + Gated DeltaNet hybrid) from Stephen Return Riggs's public-domain Dakota grammar and dictionary sources (*Grammar and Dictionary of the Dakota Language*, 1852; *A Dakota-English Dictionary*, 1890; *Dakota Grammar, Texts, and Ethnography*, 1890).

- **Full-Weight BF16 Releases (December 2026 — Prime Intellect Hosted Training):**
  - Stage 2 Verifier GRPO weights (`step_40` BF16 safetensors): [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL)
  - Stage 1 Muon SFT weights (`step_240` BF16 safetensors): [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT)
  - Live on-demand ZeroGPU Space (`RL step_40` + multi-turn `lookup_entry` dictionary archive): [`HarleyCooper/Dakota1890-Qwen`](https://huggingface.co/spaces/HarleyCooper/Dakota1890-Qwen)
  - Native `verifiers.v1` RL & evaluation environment: [`harleycooper/dakota1890-full-pipeline@0.1.3`](https://app.primeintellect.ai/dashboard/environments/harleycooper/dakota1890-full-pipeline) ([`environments/dakota1890_full_pipeline/`](environments/dakota1890_full_pipeline/))
  - Pipeline configs, dataset compiler, and run ledger: [`experiments/prime_full_pipeline/`](experiments/prime_full_pipeline/)
- **Earlier PEFT LoRA Grammar-RL Adapter (May 2026 — Thinking Machines Tinker):**
  - Hugging Face PEFT adapter: [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-GRPO`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-GRPO) (documented in Section 5 below)

## 1. Scope and Governance

These checkpoints are experimental historical-linguistics research artifacts, not authoritative Dakota language assistants. They can produce plausible but incorrect spellings, glosses, grammatical analyses, and page citations. Verify every output against the printed archival page. Contemporary Dakota speakers and their communities are the sole authorities on living Dakota usage; these archival models carry no community endorsement and include no speaker feedback loop in their weights.

---

## 2. Full-Weight Two-Stage Pipeline (December 2026 · Prime Intellect `H100_80GB`)

### 2.1 Leak-Free Dataset Contract (`build_dakota_sft_parquet.py`)

To eliminate benchmark contamination and single-turn lookup shortcuts, [`experiments/prime_full_pipeline/build_dakota_sft_parquet.py`](experiments/prime_full_pipeline/build_dakota_sft_parquet.py) partitions all `12,135` connected Riggs word families into three strictly disjoint splits (`0` family overlaps; `0` leaked exclusive held-out Dakota surface forms across dictionary cards, grammar rules, and interlinear texts):

| Split / Measure | Count | Notes |
|---|---:|---|
| Word-family partition (`train` / `val` / `test`) | `9,850` / `1,090` / `1,195` | `0` cross-split family overlaps verified in [`corpus_summary.json`](experiments/prime_full_pipeline/corpus_summary.json) |
| Deduplicated Stage 1 SFT `train.parquet` rows | `175,987` (`15,269,071` tokens) | Rendered with `qwen3.6` chat template (`enable_thinking = false`) |
| – Multi-turn MCP `lookup_entry` trajectories | `19,847` | Byte-exact `MCPServer` tool schema (`1`-hop `lookup_gloss` + `2`-hop `lookup_root_gloss`) |
| – Riggs Grammar §§48/55 `place` items | `14,115` | Attested `wa`, `ya`, `ma`, `ni` pronoun marker insertions |
| – Unseen-family `validation.parquet` rows | `7,478` (`629,196` tokens) | Drawn strictly from the `1,090` held-out `val` word families |

### 2.2 Stage 1 — Full-Weight Mixed-Turn Muon SFT (`yzzztjlszvoefxxh1opjcypz`)

| Setting | Value |
|---|---|
| Base model & revision | `Qwen/Qwen3.6-35B-A3B` (`345d467b117d1fd5eda9b879a5988de9ae5f47a7`) |
| Compute & parallelism | `8x H100_80GB` (`1` node, `EP = 8`, `bfloat16` weights / `float32` reductions) |
| Optimizer & schedule | Muon, peak `lr = 1e-5`, `240` steps (`15,220,424` trained tokens, `0` NaNs) |
| Packed context & batch | `seq_len = 4096`, global batch `16` |
| Unseen-family `val/loss` | Step `1`: `1.3842` (`ppl 3.9915`) -> Step `50`: `0.7486` -> Step `125`: **`0.5252`** (`ppl 1.6907`) -> Step `225`: **`0.4975`** (`ppl 1.6446`) |
| Persisted SFT checkpoints | `yzzztjlszvoefxxh1opjcypz-step_120` (pre-sharpening elbow) & `yzzztjlszvoefxxh1opjcypz-step_240` (exported to [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT)) |

### 2.3 Stage 2 — Full-Weight Verifier-Backed GRPO RL (`pgnd3yfbmwxm5i3gh05x1a64`)

Because `96.9%` of unseen-family `val/loss` reduction occurred by Step `125` (`1.3842 -> 0.5252`) while tail steps (`125 -> 240`) sharpened token probabilities with minimal validation gain (`-0.0277` nats), Stage 2 GRPO initialized from **`--init-step 120`** to preserve within-group sampling variance (`pass@8 - pass@1`).

Stage 2 ran against [`harleycooper/dakota1890-full-pipeline@0.1.3`](https://app.primeintellect.ai/dashboard/environments/harleycooper/dakota1890-full-pipeline) (`80%` closed-book morphological/grammar tasks + `20%` multi-turn MCP `lookup_entry` tasks with a strict train-only lookup index and mandatory target-entry read gate) on **`16x H100_80GB`** (`8x` Muon EP8 trainer at `lr = 2e-6` + `8x` DEP8 vLLM inference, `batch_size = 128`, `group_size = 8`, `80` steps). Using the package's in-process async HTTP/MCP [`DakotaInProcessHarness`](environments/dakota1890_full_pipeline/dakota1890_full_pipeline/harness.py) and zero-I/O [`DakotaInProcessBackend`](environments/dakota1890_full_pipeline/dakota1890_full_pipeline/runtime.py), `450`-rollout evaluation epochs completed in `4.7–9.0s` (`0.0%` truncation) and all `80` GRPO steps completed in `12m 1s` step-loop wall time (`0` restarts).

| Online Held-Out `test` Eval (`450` frozen tasks/epoch) | `heldout_closed_book` `avg@1` (`gated`) | `exact_syllabify` | `exact_place` (§§48/55) | `exact_pos` | `exact_root` | `exact_inflect` | `heldout_tool_lookup` `avg@1` (`1-hop` / `2-hop`) | `recall_volume` `avg@1` (`baseline`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 0** (`SFT step_120`) | `0.4779` (`0.4679`) | `0.5769` | `0.4167` | `0.3472` | `0.1765` | `0.0000` | **`1.0000`** (`1.0000` / `1.0000`) | `0.0246` (`0.0350`) |
| **Step 20** | `0.4469` (`0.4399`) | `0.5769` | `0.4167` | `0.3056` | `0.0588` | `0.0000` | **`1.0000`** (`1.0000` / `1.0000`) | `0.0255` (`0.0362`) |
| **Step 40** (`step_40`) | `0.4639` (`0.4579`) | `0.5641` | **`0.5000`** | `0.3194` | **`0.1765`** | `0.0000` | `0.9800` (`0.9747` / `1.0000`) | `0.0209` (`0.0316`) |
| **Step 60** (`step_60`) | `0.4319` (`0.4229`) | `0.5641` | `0.4167` | `0.2500` | `0.0588` | **`0.0476`** | **`1.0000`** (`1.0000` / `1.0000`) | `0.0211` (`0.0294`) |
| **Step 80** (`step_80`) | `0.4279` (`0.4209`) | **`0.5769`** | `0.4167` | `0.2361` | `0.1176` | **`0.0476`** | **`1.0000`** (`1.0000` / `1.0000`) | `0.0202` (`0.0299`) |

**Diagnostic Findings & Checkpoint Selection (`131.9 GB` Prime checkpoints `READY`):**
- **Grounded MCP dictionary lookup (`100.0%`) vs. closed-book lexical guessing (`2.0–2.5%`):** Without dictionary access, closed-book definitions on single-exposure rare vocabulary (`recall_volume`, `n = 150`) score `0.0202–0.0255` (`0%` exact), and ungrounded complete-entry prompts hallucinate definitions. With MCP `lookup_entry` (`heldout_tool_lookup`, `n = 100` unseen `test` families), accuracy jumps to **`100/100` (`1.0000`)** across both 1-hop `lookup_gloss` and 2-hop `lookup_root_gloss` (`0.0%` ungrounded guesses, `1.21` mean lookups).
- **`pgnd3yfbmwxm5i3gh05x1a64-step_40` (balanced grammar + root checkpoint, exported to [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL)):** Lifts unseen Riggs Grammar §§48/55 marker placement (`exact_place`) from `41.7%` to **`50.0%`** while retaining `17.6%` `exact_root` and `98.0%` MCP lookup (`100.0%` 2-hop), verified on `1x H200` (`35,107,181,936` BF16 parameters, `0` missing/unexpected keys) and served live in [`HarleyCooper/Dakota1890-Qwen`](https://huggingface.co/spaces/HarleyCooper/Dakota1890-Qwen).
- **`pgnd3yfbmwxm5i3gh05x1a64-step_80` (full 80-step GRPO checkpoint):** Unlocks unseen-family morphological inflection (`exact_inflect`) from `0.0%` to **`4.8%`** with **`100.0%`** 1-hop and 2-hop MCP lookup and `57.7%` `exact_syllabify`, while illustrating why unanchored `zero_advantage` RL (`kl_coef = 0`) drifts discrete `pos` classification (`34.7% -> 23.6%`). Policy entropy (`0.300 -> 0.476`), trainer-engine mismatch KL (`0.0042` nats), and MoE cold-expert fraction (`0.457`) stayed stable throughout.

---

## 3. Public `step_240` Standalone H200 Checks (`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT`)

On `1x NVIDIA H200` (`transformers==5.22.2`, greedy decoding, `enable_thinking=False`, `max_new_tokens=64`), the exported `step_240` BF16 checkpoint matched **`100 / 250`** equal-weighted short-answer synthetic validation references (`36/50` syllable division & accent, `25/50` marker insertion, `23/50` source headword, `11/50` part of speech, `5/50` inflection lists; `9/20` on the initial 20-item check). On `50` ungrounded complete-entry prompts without dictionary retrieval, `0/50` matched verbatim and repeated invented glosses appeared, reinforcing that lexical definitions must always run through the MCP `lookup_entry` tool rather than closed-book generation.

---

## 4. Usage (`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL` & `-SFT`)

### 4.1 Closed-book short morphological query (`enable_thinking=False`)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

repo = "HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL"  # or "HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForImageTextToText.from_pretrained(
    repo, dtype=torch.bfloat16, device_map="auto"
).eval()

messages = [
    {
        "role": "system",
        "content": (
            "You answer from Stephen R. Riggs, A Dakota-English Dictionary (1890) and Dakota Grammar (1890). "
            "Use the exact spelling of that book. Give only the answer on one line, starting with 'ANSWER:'."
        ),
    },
    {
        "role": "user",
        "content": "Which listed form of “kasaka” is obtained by inserting “wa” once?",
    },
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=False,
    return_dict=True,
    return_tensors="pt",
).to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, do_sample=False, max_new_tokens=64)
print(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

### 4.2 Grounded multi-turn dictionary lookup (`lookup_entry` tool schema)

```python
LOOKUP_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_entry",
            "description": "Look up a plain (unaccented, unhyphenated) Dakota headword in Stephen R. Riggs, A Dakota-English Dictionary (1890).",
            "parameters": {
                "type": "object",
                "properties": {"word": {"type": "string"}},
                "required": ["word"],
            },
        },
    }
]

tool_messages = [
    {
        "role": "system",
        "content": (
            "You answer from Stephen R. Riggs, A Dakota-English Dictionary (1890). "
            "Always call the lookup_entry tool to read the dictionary entry before answering "
            "(and for derived words, also call lookup_entry on the root word listed in 'derived from'). "
            "You have up to 3 lookups. Once you have read the target entry, reply with one line starting with 'ANSWER:'."
        ),
    },
    {"role": "user", "content": "Using the Riggs 1890 dictionary tool, give the English meaning of 'ćaġa'."},
]
# Pass `tools=LOOKUP_TOOLS, enable_thinking=False` to `tokenizer.apply_chat_template(...)`,
# execute `lookup_entry(word)` against `data/lexgym_tasks/lookup_index.json`, append the
# `role="tool"` observation, and generate the final grounded `ANSWER:` line.
```

---

## 5. Earlier PEFT LoRA Grammar-RL Adapter (May 2026 · Thinking Machines Tinker)

The earlier LoRA rank-32 grammar-only RL adapter remains available separately at [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-GRPO`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-GRPO):

- **Training platform & run:** Thinking Machines Tinker, W&B run [`owf98569`](https://wandb.ai/christian-cooper-us/dakota-rl-grammar/runs/owf98569) (`199` logged metric rows over `10,576` grammar RL tasks; composite reward `0.1664 -> 0.2297`, character-overlap `0.1424 -> 0.4027`, `identify_pattern` `0.90625`, `composite_diff = 0.0`).
- **Tinker paths:** `tinker://1f23df9c-5d88-59d9-a7e8-dd4e169ea7d0:train:0/sampler_weights/final` (`weights/final`).
- **PEFT loading:** Load `Qwen/Qwen3.6-35B-A3B` with `PeftModel.from_pretrained(model, "HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-GRPO")`.

## 6. Citation

> Riggs, Stephen Return. 1852. *Grammar and Dictionary of the Dakota Language*. Smithsonian Contributions to Knowledge, Volume IV. Washington: Smithsonian Institution.
>
> Riggs, Stephen Return. 1890. *A Dakota-English Dictionary* (ed. James Owen Dorsey). Contributions to North American Ethnology, Volume VII. Washington: Government Printing Office.
