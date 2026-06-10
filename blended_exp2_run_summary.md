# Training Run Summary: `blended_xlam_toolace_exp2`

**Date Run Started:** May 29, 2026 (Approx 00:50 UTC)
**Status:** In-Progress (Checkpoint 1000 reached)

## Objective
Achieve generalized, production-ready function calling by training on an intelligent blend of **xLAM** (providing base competence) and **ToolACE** (providing complex, multi-turn, multi-tool stress data).

---

## Dataset Specifications

### Mixture Strategy (`configs/blend_recipe.yaml`)
- **xLAM Function Calling 60k** (`Salesforce/xlam-function-calling-60k`): 
  - Weight: **60%** (Provides majority baseline structure)
- **ToolACE** (`Team-ACE/ToolACE`): 
  - Weight: **40%** 
  - Strategy: **Diversity** (Intelligent sampling)
- **Resulting File:** `data/train/processed/blended.jsonl`
- **Total Training Examples Loaded:** 38,434
- **Validation Examples:** 2,023 (5% validation fraction)

### Processing & Truncation
- **Max Sequence Length:** 2048 tokens
- **Padding:** Right-padding for training, `<|endoftext|>` token used.
- **Masking:** Supervised fine-tuning applies loss to the **response only**.
- **Schema Dropout Prob:** **15%**
  *(Architectural optimization added to force semantic generalization and prevent over-conditioning/memorization of ToolACE descriptions).*
- **Turn-Aware Truncation:** Enabled. The pre-tokenization phase explicitly drops oversized sequences (e.g., 2079, 2182, 3138, 4086 tokens) from the blend to prevent Out-Of-Memory (OOM) errors during training.

---

## Model & Architecture

- **Base Model:** `Qwen3-8B` (Local: `/home/team-a/Desktop/qwen3`)
- **Compute:** `bfloat16` enabled natively with `sdpa` (Scaled Dot Product Attention).
- **LoRA Configuration:**
  - **Rank (r):** 16
  - **Alpha:** 32
  - **Dropout:** 0.05
  - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`

---

## Training Hyperparameters (`configs/train_blended_exp2.yaml`)

- **Epochs:** 1 (Full epoch training to ensure the model sees the full distribution of the blended dataset).
- **Batch Size:** 2 per device
- **Gradient Accumulation Steps:** 8
- **Learning Rate:** `2.0e-4`
- **LR Scheduler:** Cosine
- **Warmup Ratio:** 0.03 (3%)
- **Optimizer:** `adamw_torch`
- **Gradient Checkpointing:** Enabled
- **Max Gradient Norm:** 1.0
- **Weight Decay:** 0.0

---

## Evaluation & Checkpointing

- **Strategy:** Aligned to every **500 steps**.
- **Best Model Metric:** `eval_loss`
- **Tracking:** Run locally, wandb disabled.
- **Current Best Metric:**
  - **Step 500 Checkpoint:** `eval_loss` = ~0.0537, `eval_mean_token_accuracy` = ~98.48%

---

## Logs & Insights
The training loop runs continuously under `outputs/logs/train_blended_exp2.log`.
The log indicates standard processing speeds of `~1.0 to ~1.4 iterations/sec`. The most noteworthy insight from the logs is the volume of oversized sequence dropping early in the run due to ToolACE's lengthy trajectories. It is recommended to evaluate whether important multi-turn complexity is being lost by the strict `2048` max token boundary.