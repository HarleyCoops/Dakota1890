# Dakota 1890 Full-Pipeline Training on Prime Intellect (`Qwen/Qwen3.6-35B-A3B`)

This directory contains the root-cause analysis of the failed Dec 27-28 `intellect4-dakota1890-omni-sft-2ep` runs on Prime Intellect Hosted Training, together with the patched leak-free dataset compiler, native `verifiers.v1` RL environment (`dakota1890-full-pipeline@0.1.3`), and full-weight two-stage (`SFT -> Verifier GRPO RL`) `Qwen/Qwen3.6-35B-A3B` H100 configurations.

## 1. Forensic Postmortem of the 8 Failed Dec 27-28 Runs

| Run IDs | Hardware & Model Config | Failure Stage | Root Cause |
|---|---|---|---|
| `q7yamr191y2hr3b3iingymd1`, `bygefxpdxzcrm1p01a62vkg2`, `ducdeyyqqbqi2e2evrzhlo9j` | `8x RTX_PRO_6000B_96GB` (`INTELLECT-4-bf16`) | Step 0 / Weight Init | Host DRAM / VRAM exhaustion (`132.30 GiB/rank` FP32 CPU master shards across 8 local ranks on 1 node) plus `SM120` kernel incompatibility. |
| `b9iw8tl89zxwmf80fiabkf6m`, `ced78oxr95bxxh9wqbnlz219` | `16x RTX_PRO_6000B_96GB` (`INTELLECT-4-bf16`) | Step 1 Forward Pass | Hardware ISA limit: `RTX_PRO_6000B_96GB` (`SM120` Blackwell workstation) physically caps per-SM dynamic shared memory at `99 KB`, whereas `DeepseekV4ForCausalLM` sparse attention requires either `cudnn_flashmla` (`SM90`/`SM100`/`SM103` datacenter only) or `tilelang` `dsv4_sparse_attn_fwd` (`206,848` bytes = `202 KB`). |
| `kojsuy2ol7kf10rsfj7zva1r`, `iqjleppx4ptjlbmb0ergr7br` | `16x H100_80GB` (`model.name = "PrimeIntellect/INTELLECT-4-bf16"`) | `model-download` Init Container | Init container enforces a hard ~5-minute timeout per attempt; pulling `529.71 GiB` (44 safetensors shards) timed out 3 consecutive times before `train` started. |
| `ndsnwnc7dkay0ag5p72kdu0f` (verified via probe `zn1y9md5za5gsxzio0bs9kaf`) | `16x H100_80GB` (`model.name = "/volume/models/INTELLECT-4-bf16"`) | `torchrun` CLI Startup | Prime Kubernetes operator bug (reported upstream via `prime feedback`): whenever `model.name` is a `/volume/...` path, the operator injects `--model.conversion-dir /data/.cache/prime-conversion`, which `prime-rl:v0.13.1.dev23` removed in PR `#5309` (`3baa80bc04`), crashing `SFTTrainerConfig` with `Extra inputs are not permitted`. When `model.name` is a Hugging Face Hub ID (verified via probe `kz0zfs3fpfx46ejq2d2f03tg`), the operator omits `--model.conversion-dir` and mounts `--volume` datasets cleanly. |

## 2. Four Experiment & Pipeline Bugs Fixed

1. **Corrupted Tool-Use Supervision Fixed**: `dakota_prime/build_omnicorpus.py` flattened `17,615` multi-turn `lookup_gloss` and `lookup_root_gloss` tasks into single-turn `user -> "ANSWER: <gloss>"` rows, teaching the model to skip dictionary lookups (which scores `0.0` under the lookup read gate). `build_dakota_sft_parquet.py` replays genuine multi-turn MCP `lookup_entry` trajectories (`role: "tool"` + OpenAI `tool_calls`) verified to score `1.0` with `target_seen == True`.
2. **Zero-Holdout Benchmark Leakage Eliminated**: `dakota_prime/build_omnicorpus.py` merged `eval_heldout_rule.jsonl` (`5,284` unseen-family tasks) and `eval_recall.jsonl` (`600` recall tasks) directly into `train.parquet`. `build_dakota_sft_parquet.py` enforces a strict 3-way word-family partition (`train` / `val` / `test`) and scans all dictionary cards, English-to-Dakota cards, grammar rules, and interlinear texts against held-out surface forms (`0` family overlaps, `0` leaked held-out lexemes).
3. **Book-Grounded Grammar 48/55 Curriculum Added**: Materializes `lexgym.synthetic.build` (`14,122` `wa/ya/ma/ni` pronoun marker-placement training items, `179` validation, `190` test, plus teacher/induced varied prompt frames).
4. **Native `verifiers.v1` Stage 2 GRPO RL + Zero-Subprocess In-Process Harness Added**: `prime-rl:v0.13.1` executes `import verifiers.v1 as vf; vf.load_taskset(...)`, incompatible with legacy `verifiers v0` packages (`riggs1890-lexgym@0.1.0`, `dakota1890@0.1.17`). We package and push `environments/dakota1890_full_pipeline` (`harleycooper/dakota1890-full-pipeline@0.1.3`) exporting `Dakota1890FullTaskset`, an in-process async HTTP/MCP `DakotaInProcessHarness`, and a zero-I/O `DakotaInProcessBackend` so thousands of concurrent rollouts saturate 8x H100 vLLM inference without spawning per-rollout Python subprocesses.

## 3. End-to-End Full-Pipeline Architecture

```mermaid
flowchart TD
    A["Riggs 1890 Lexicon Graph + Grammar Rules + Synthetic Pack"] --> B["build_data.py & build_dakota_sft_parquet.py"]
    B --> C["dakota-full-pipeline Volume (50Gi): train.parquet + validation.parquet"]
    B --> D["Prime Env Hub: harleycooper/dakota1890-full-pipeline@0.1.3 (verifiers.v1)"]
    C --> E["Stage 1: Full-Weight Muon SFT (Qwen/Qwen3.6-35B-A3B, 8x H100_80GB, EP=8, thinking=false)"]
    E -->|"--init-from <sft_run_id> --init-step 120"| F["Stage 2: Full-Weight Verifier GRPO RL (16x H100_80GB: 8x Trainer + 8x DEP8 vLLM)"]
    D --> F
    F --> G["Online Eval Every 20 Steps: heldout_closed_book + heldout_tool_lookup + recall_volume"]
```

## 4. Reproduction Commands

```powershell
# 1. Build synthetic curriculum pack, environment archives, and leak-free SFT parquets
C:\Python312\python.exe -X utf8 -m lexgym.synthetic.build --out data/full_pipeline_pack --rules data/rl_training_rules/all_rl_rules.json
.venv_vf1\Scripts\python.exe -X utf8 environments/dakota1890_full_pipeline/build_data.py
.venv_vf1\Scripts\python.exe -X utf8 experiments/prime_full_pipeline/build_dakota_sft_parquet.py

# 2. Run offline leak, renderer, and verifiers.v1 unit tests
.venv_vf1\Scripts\python.exe -m pytest tests/test_lexgym.py tests/test_prime_full_pipeline.py -q

# 3. Push verifiers.v1 environment and upload SFT/validation parquets to Prime Volume
prime --plain env push --path environments/dakota1890_full_pipeline
prime --plain volumes create dakota-full-pipeline --size 50Gi
prime --plain volumes put dakota-full-pipeline data/prime_full_pipeline/train.parquet datasets/dakota1890-full-pipeline/train.parquet
prime --plain volumes put dakota-full-pipeline data/prime_full_pipeline/validation.parquet datasets/dakota1890-full-pipeline/validation.parquet

# 4. Validate and launch full Stage 1 SFT -> Stage 2 GRPO RL pipeline
.venv_vf1\Scripts\python.exe experiments/prime_full_pipeline/run_pipeline.py --validate-only
.venv_vf1\Scripts\python.exe experiments/prime_full_pipeline/run_pipeline.py --stage rl --init-from yzzztjlszvoefxxh1opjcypz --init-step 120
```

## 5. Completed Stage 1 SFT & Stage 2 Verifier GRPO RL Results

- **Stage 1 Full-Weight Muon SFT (`yzzztjlszvoefxxh1opjcypz`)**: `COMPLETED` (`240/240` steps, `15,220,424` tokens on `8x H100_80GB`, `EP=8`, `0` NaNs). Unseen-family `val/loss` dropped from `1.3842` (`ppl 3.9915`) at Step `1` to `0.5252` (`ppl 1.6907`) at Step `125` and `0.4975` (`ppl 1.6446`) at Step `225`. Ready checkpoints (`131.9 GB` each): `yzzztjlszvoefxxh1opjcypz-step_120` (pre-sharpening elbow) and `yzzztjlszvoefxxh1opjcypz-step_240` (exported as BF16 safetensors to [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-SFT)).
- **Stage 2 Full-Weight Verifier GRPO RL (`pgnd3yfbmwxm5i3gh05x1a64`)**: `COMPLETED` (`80/80` steps, `batch_size = 128`, `group_size = 8`, initialized from `--init-from yzzztjlszvoefxxh1opjcypz --init-step 120` on `16x H100_80GB` = `8x` Muon EP8 trainer + `8x` DEP8 vLLM engine, running `harleycooper/dakota1890-full-pipeline@0.1.3` with zero-subprocess `DakotaInProcessHarness` + `DakotaInProcessBackend` in `12m 1s` step-loop wall time, `0` restarts, `0.0%` errors, `0.0%` truncation). Balanced checkpoint `pgnd3yfbmwxm5i3gh05x1a64-step_40` is exported as BF16 safetensors to [`HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-RL) (`0fd14b0a`, verified on `1x H200`) and deployed live with multi-turn `lookup_entry` dictionary grounding on [`HarleyCooper/Dakota1890-Qwen`](https://huggingface.co/spaces/HarleyCooper/Dakota1890-Qwen).

| Eval Step | `heldout_closed_book` `avg@1` (`gated`) | `exact_syllabify` | `exact_place` (§§48/55) | `exact_pos` | `exact_root` | `exact_inflect` | `heldout_tool_lookup` `avg@1` (`1-hop` / `2-hop`) | `recall_volume` `avg@1` (`baseline`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 0** (`SFT step_120`) | `0.4779` (`0.4679`) | `0.5769` | `0.4167` | `0.3472` | `0.1765` | `0.0000` | **`1.0000`** (`1.0000` / `1.0000`) | `0.0246` (`0.0350`) |
| **Step 20** | `0.4469` (`0.4399`) | `0.5769` | `0.4167` | `0.3056` | `0.0588` | `0.0000` | **`1.0000`** (`1.0000` / `1.0000`) | `0.0255` (`0.0362`) |
| **Step 40** (`step_40`) | `0.4639` (`0.4579`) | `0.5641` | **`0.5000`** | `0.3194` | **`0.1765`** | `0.0000` | `0.9800` (`0.9747` / `1.0000`) | `0.0209` (`0.0316`) |
| **Step 60** (`step_60`) | `0.4319` (`0.4229`) | `0.5641` | `0.4167` | `0.2500` | `0.0588` | **`0.0476`** | **`1.0000`** (`1.0000` / `1.0000`) | `0.0211` (`0.0294`) |
| **Step 80** (`step_80`) | `0.4279` (`0.4209`) | **`0.5769`** | `0.4167` | `0.2361` | `0.1176` | **`0.0476`** | **`1.0000`** (`1.0000` / `1.0000`) | `0.0202` (`0.0299`) |
