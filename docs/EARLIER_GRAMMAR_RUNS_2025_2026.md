# Earlier Grammar-Only RL Runs (2025 – Mid-2026 Record)

This document preserves the historical record, visuals, and reward formulation of the 2025 to mid-2026 grammar-only GRPO experiments prior to the November 2026 `lexgym` rebuild and reward-hacking audit. For the active `Dictionary → Extraction → Dataset → SFT → RL + Verifier` pipeline, see the root [`README.md`](../README.md) and [`docs/experiments/TINKER_GRANT_CLEAN_RERUN.md`](experiments/TINKER_GRANT_CLEAN_RERUN.md).

---

## Model progression (2025 – May 2026)

![Title page: Grammar of the Dakota Language](collages/model_progression_title_page.jpg)

Each checkpoint from the initial grammar-rule phase was published to Hugging Face, scaling from a 0.6B local proof of concept on Prime Intellect to 30B/35B distributed GRPO runs on Thinking Machines Tinker.

| Model | Params | Method | Infra | Notes |
|---|---|---|---|---|
| [`Qwen3-0.6B-Dakota-Grammar-RL`](https://huggingface.co/HarleyCooper) | 0.6B | GRPO | PrimeIntellect | First proof: extracted grammar rules as a reward signal |
| [`Qwen3-0.6B-Dakota-Grammar-RL-400`](https://huggingface.co/HarleyCooper) | 0.6B | GRPO | PrimeIntellect | 400-step run; character overlap 0.04 → 0.54 |
| [`Qwen3-30B-ThinkingMachines-Dakota1890`](https://huggingface.co/HarleyCooper/Qwen3-30B-ThinkingMachines-Dakota1890) | 30B-A3B | GRPO | Tinker | 199 steps; composite 0.105 → 0.317 (peak 0.442); frozen grant baseline |
| [`Qwen3.6-35B-A3B-Dakota1890-GRPO`](https://huggingface.co/HarleyCooper/Qwen3.6-35B-A3B-Dakota1890-GRPO) | 35B-A3B | GRPO | Tinker | Restored pattern reward channel and zero `composite_diff` ledger audit |

---

## Initial grammar-only pipeline

![Close-up of Dakota-English dictionary entries](collages/pipeline_dictionary_strip.jpg)

The first generation of the repository extracted 1,497 rules from the grammar section (pages 31–92) of Riggs (1890) into 10,576 RL tasks (`dakota_rl_training/datasets/`):

1. **VLM extraction** — Claude read scanned pages while preserving `ŋ`, `š`, `ć`, `ḣ`, and acute stress marks.
2. **Grammar rule schemas** — 1,497 rules across morphology, syntax, phonology, conjugation, and particles.
3. **RL task generation** — 10,576 tasks across morphology, forward/reverse translation, syntax analysis, and pattern ID.
4. **GRPO training** — Prime Intellect (`prime-rl`) locally and Thinking Machines Tinker remotely.

---

## Earlier compositional reward and why it was replaced

![Close-up of the grammar section on prepositions](collages/reward_prepositions.jpg)

The local Prime Intellect prototype used a three-part weighted sum (`dakota_rl_training/verifiers/rubrics.py`):

```python
reward = (
    0.4 * character_preservation +
    0.4 * affix_accuracy +
    0.2 * semantic_correctness
) * difficulty_multiplier
```

The live Tinker path (`dakota_grammar_translation.environment.DakotaGrammarRubric`) used `0.40 * exact_match + 0.20 * char_overlap + 0.15 * pattern + 0.10 * affix`, multiplied by `length` and `difficulty_multiplier`.

### What the audit uncovered

Auditing these runs (`docs/experiments/TINKER_GRANT_CLEAN_RERUN.md`) revealed why composite scalar curves looked healthier than held-out lexical generation:

- Empty `required_affixes` defaulted to `1.0` on 10,062 of 10,576 rows.
- 520 prompts leaked gold pattern/example substrings when hints were enabled.
- `difficulty_multiplier` inflated the scalar without improving exact match.
- Once those leaks were closed (`tinker_qwen30b_grant_clean`), held-out English→Dakota exact match remained at `0.00 → 0.03` because policy-gradient RL cannot sample unfamiliar Dakota words from a base model with zero lexical support.

Those findings directly motivated `lexgym/`: rebuilding from the 24,224 structured dictionary entries, enforcing two-witness gold and zero-overlap word-family splits, introducing mixed-trajectory SFT before RL, and compiling grammar into an executable morphology verifier (`lexgym/rules.py`).

---

## Visual archive from the 35B grammar run

![Qwen3.6-35B full run dashboard](../wandb_analysis/qwen36_35b_full_rerun_20260527/qwen36_dakota_full_run_dashboard.png)

| Composite reward progression | Reward components |
|---|---|
| ![Composite reward progression](../wandb_analysis/qwen36_35b_full_rerun_20260527/qwen36_reward_progression.png) | ![Reward components](../wandb_analysis/qwen36_35b_full_rerun_20260527/qwen36_reward_components.png) |

![Pattern reward channel](../wandb_analysis/qwen36_35b_full_rerun_20260527/qwen36_pattern_channel.png)

![Reward ledger reconciliation](../wandb_analysis/reward_ledger.png)
