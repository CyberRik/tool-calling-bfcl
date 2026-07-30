# Training Run Summary: `xlam_exp1`

**Date Run Started:** May 27, 2026 (Approx 14:48 UTC)
**Status:** Completed (Reached `max_steps`: 800)

## Objective
Obtain the first behavioral signal from canonical function-calling (FC) supervision on xLAM, without ToolACE or synthetic stress data. This was designed as a methodologically clean, controlled baseline experiment.

---

## Dataset Specifications

### Mixture Strategy (`configs/train_xlam_exp1.yaml`)
- **xLAM Function Calling 60k** (`Salesforce/xlam-function-calling-60k`): 
  - Weight: **100%** (Controlled baseline without synthetic blend)
- **ToolACE** (`Team-ACE/ToolACE`): 
  - Enabled: **False**
- **Total Training Examples Loaded:** 60,000 processed examples
- **Validation Split:** 3,000 examples (5% validation fraction), leaving 57,000 for training.

### Processing & Truncation
- **Max Sequence Length:** 4096 tokens
- **Padding:** Right-padding for training. Instead of reusing the EOS token, a dedicated `<|ft_pad|>` token was added (id=151669) to preserve standard padding logic.
- **Masking:** Supervised fine-tuning applied loss to the **response only** (user instructions and tool schemas were masked out).
- **Packing:** Explicit pretokenized labels were used (sequence packing was disabled).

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

## Training Hyperparameters (`configs/train_xlam_exp1.yaml`)

- **Epochs:** 1
- **Max Steps:** 800 (Capped at approx ~22% of one epoch at an effective batch size of 16, providing enough steps for observable loss drop without exhaustive 3-epoch training).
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

- **Strategy:** Aligned to every **200 steps**.
- **Best Model Metric:** `eval_loss`
- **Tracking:** Run locally, wandb disabled.
- **Current Best Metric:**
  - **Step 800 Checkpoint:** `eval_loss` = ~0.02227

---

## BFCL Evaluation Results

Post-training evaluation was performed using the Berkeley Function Calling Leaderboard (BFCL). The results show strong base competency but a severe failure to generalize to multi-turn dialogue, representing catastrophic forgetting compared to the baseline.

### Single-Turn & Parallel (Avg Accuracy: 86.0% vs Baseline: 0.0%)
*Baseline (Qwen3-8B without finetuning) completely failed (0%) strict function-calling format requirements.*
- **simple_python:** 93.75%
- **live_relevance:** 93.75%
- **multiple:** 91.00%
- **irrelevance:** 85.83%
- **parallel:** 85.00%
- **parallel_multiple:** 81.50%
- **live_simple:** 81.40%
- **live_multiple:** 75.40%

### Multi-Turn (Avg Accuracy: ~0.3% vs Baseline: ~24.0%)
*Baseline (Qwen3-8B) retained conversational ability, scoring ~24% to 38% across these categories before finetuning.*
- **multi_turn_base:** 0.50% (Baseline: 34.00%)
- **multi_turn_long_context:** 0.50% (Baseline: 25.00%)
- **multi_turn_miss_func:** 0.00% (Baseline: 38.00%)
- **multi_turn_miss_param:** 0.00% (Baseline: 24.00%)

*Insight:* The single-turn numbers indicate the model learned the FC mapping very well from the xLAM data. However, the catastrophic failure on all `multi_turn_*` tasks explicitly highlights the exact gap `exp2` is attempting to bridge. While the base model retained enough conversational flexibility to get ~24% on multi-turn tests, the xLAM-only fine-tuning caused it to completely forget how to handle multi-turn dialogue. Introducing the ToolACE stress data aims to fix this.

---

## Logs & Insights
The run completed exactly as specified at 800 steps. The token distribution audit prior to training confirmed low-density examples were minimal. Loss metrics showed a very strong baseline token accuracy (`>99%`) and extremely low eval loss `0.022` early in the run, suggesting xLAM's straightforward structural patterns map exceptionally well to Qwen3's base capabilities, likely prompting the shift to adding the `ToolACE` stress-data in `exp2`.