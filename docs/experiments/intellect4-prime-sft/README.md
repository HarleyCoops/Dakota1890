# INTELLECT-4 full fine-tuning on Prime · 29 December 2026

**Four runs reached the training loop. None completed an optimizer step or produced a checkpoint.** The last run exhausted GPU memory during gradient reduction. These trials tell us about training infrastructure. The [Layer 42 edit on the Raspberry Pi](../dakota-weight-editing-pi5/README.md) is a separate experiment.

We used 16 H100 80 GB GPUs on two nodes, the Muon optimizer with full CPU offload, and `PrimeIntellect/INTELLECT-4-BF16`. The four attempts cost **$38.82** in total. Each run targeted 200 updates and retained up to two checkpoints at 100-step intervals.

| Prime run ID | Change | Last observation | USD |
|---|---|---|---:|
| `dy1swvf8fmf8ah5unrq3dkyn` | Load the base weights by their Hugging Face ID and read the corpus from the volume | Workers initialized the model and data. Rank 1 exited without an exposed traceback. | 8.0563 |
| `cd7sl1p1tkah5u3wtgqwzla6` | Set both sequence lengths to 4,096 and pad packed batches | The loader counted 1,105,648 rows. Rank 1 exited. | 4.3421 |
| `snci7icr9zu4lywnpbvu8cmv` | Separate the input directory from the generated cache | The loader counted 138,206 rows. Rank 15 exited after backward kernel compilation. | 9.5083 |
| `rlf5z9wbqma1sm98aph9n8jg` | Halve the context and double the batch size, reduce the activation and output buffers | FSDP requested 1.50 GiB on GPU 0 with 1.04 GiB free. | 16.9100 |

## Why the corpus grew

The [Omnicorpus builder](https://github.com/HarleyCoops/Substrate/blob/5ca83e3d4f32eff3e4a81f14cd3a21f9fa77fa33/09-looped-wsp-pi5/dakota_prime/build_omnicorpus.py) combines dictionary, grammar and synthetic examples, including earlier evaluation rows. Testing generalization requires fresh evaluation material. The staged `train.parquet` had 138,206 rows and SHA-256 `5cc624d2fcc21518c76ec37280003ca9e8d289488ec1020f1b21c02f21981c6d`.

With `/volume/datasets` as the cache root, placing the source directly under that directory let the loader discover its own generated Arrow files. In a local reproduction, four loads returned 138,206, 138,206, 276,412 and 552,824 examples. The hosted retry reported eight times the intended count. We cannot attribute the worker exits to duplication alone.

The new layout keeps the source in `/volume/datasets/riggs-input/i4-omni-v1/train.parquet` and the cache under `/volume/datasets/i4-omni-v1/`. Three local loads and both subsequent hosted runs returned the expected count.

Run the offline regression check from the repository root with Python 3.11 or later, `datasets==5.2.0` and PyArrow installed. It uses eight synthetic rows, checks their order across four loads and verifies that the cache stays outside the source directory.

```sh
HF_HUB_OFFLINE=1 python3 docs/experiments/intellect4-prime-sft/check_cache.py
```

## What the next trial would test

The [last submitted configuration](attempt-2048.toml) uses 2,048 tokens per packed sequence and 64 sequences per update, or 131,072 token slots per step. Local rendering with the [pinned renderer](https://github.com/PrimeIntellect-ai/renderers/tree/817377dbbb695efe93e46a88851d83b71f8d7690) counted 15,607,327 next-token positions before truncation, of which 3,738,011 had loss enabled. Three examples exceeded 2,048 tokens. The 200-step budget fits at most 26,214,400 positions including padding, less than two complete passes.

The [unrun candidate](candidate-bf16.toml) changes gradient reduction from FP32 to BF16. The smaller buffers may relieve GPU memory pressure at the cost of numerical precision. Prime validated the model and GPU settings with a placeholder dataset path. The full candidate still needs a mounted-volume test. Check the volume name, source digest and billing before submitting a paid run. The first milestone is a completed optimizer step with finite loss and gradient norm. A usable checkpoint also needs a successful save, reload and inference test.
