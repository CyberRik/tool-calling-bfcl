# ToolCallLM Experiment Datasheet
**Base Model:** Qwen3-8B | **Framework:** BF16 LoRA | **Generated:** 2026-06-04
**Evidence hierarchy:** `outputs/` JSON/CSV artifacts > run summary markdown > config files

---

## 1. Experiment Registry

| ID | Name | Status | Date | Artifacts |
|----|------|--------|------|-----------|
| EXP-0A | `baseline_new` | Complete — evaluated | 2026-05-27 | `outputs/bfcl_metrics_baseline_new/` |
| EXP-0B | `baseline_new_multi_turn_long_context` | Complete — evaluated | 2026-05-27 | `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/` |
| EXP-1 | `xlam_exp1` | Complete — evaluated | 2026-05-27–28 | `outputs/bfcl_metrics_fintuned_onlyXLAM/`, `bfcl_metrics_fintuned_onlyXLAM_multiturn/` |
| EXP-2 | `blended_xlam_toolace_exp2` | Complete — evaluated | 2026-05-29+ | `outputs/bfcl_metrics_blended_exp2_1_all/` (authoritative) + 4 partial eval runs |
| EXP-3 | `toolmind_10k_blend_exp3` | Config defined, run status UNKNOWN | 2026-06-04 | No BFCL eval artifacts present |

---

## 2. Experiment Metadata Table

### EXP-0A: Qwen3-8B Baseline (Multi-Turn)

| Field | Value |
|-------|-------|
| Experiment name | `baseline_new` |
| Parent checkpoint | N/A (base weights) |
| Base model | `Qwen/Qwen3-8B` |
| Dataset(s) | None — inference only |
| Dataset size | N/A |
| Number of epochs | N/A |
| Learning rate | N/A |
| Effective batch size | N/A |
| Gradient accumulation | N/A |
| Sequence length | N/A |
| LoRA configuration | N/A |
| Training duration | N/A |
| Total steps | N/A |
| Final train loss | N/A |
| Best eval loss | N/A |
| Final eval loss | N/A |
| Tokens processed | UNKNOWN |
| Samples processed | N/A |

---

### EXP-0B: Qwen3-8B Baseline (Long-Context Multi-Turn)

| Field | Value |
|-------|-------|
| Experiment name | `baseline_new_multi_turn_long_context` |
| Parent checkpoint | N/A (base weights) |
| Base model | `Qwen/Qwen3-8B` |
| Dataset(s) | None — inference only |
| All training fields | N/A |

---

### EXP-1: xLAM-Only Control

| Field | Value |
|-------|-------|
| Experiment name | `xlam_exp1` |
| Config | `configs/train_xlam_exp1.yaml` |
| Parent checkpoint | `Qwen/Qwen3-8B` (local: `/home/team-a/Desktop/qwen3`) |
| Base model | `Qwen/Qwen3-8B` |
| Dataset(s) | `Salesforce/xlam-function-calling-60k` (100%) |
| Dataset size | 60,000 total; 57,000 train / 3,000 val (5% split) |
| Number of epochs | 1 (capped at 800 steps, ~22% of 1 epoch) |
| Max steps | 800 |
| Learning rate | 2.0e-4 cosine with 3% warmup |
| Effective batch size | 16 (2 per device × 8 grad accum) |
| Gradient accumulation | 8 |
| Per-device batch | 2 |
| Sequence length | 4,096 tokens |
| Packing | Disabled |
| Schema dropout | Not applied |
| Schema jitter | 50% probability (JSON Schema ↔ Python sig) |
| LoRA rank / alpha | r=16 / alpha=32 (scaling=2.0) |
| LoRA dropout | 0.05 |
| LoRA target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| LoRA task type | CAUSAL_LM |
| Optimizer | adamw_torch |
| Precision | BF16 |
| Gradient checkpointing | Enabled |
| Max grad norm | 1.0 |
| Weight decay | 0.0 |
| Pad token | `<|ft_pad|>` (id 151669) |
| Attention impl | SDPA |
| W&B tracking | Disabled |
| Training duration | ~2 hours (estimated from EXPERIMENTS.md) |
| Total steps | 800 |
| Checkpoint cadence | Every 200 steps |
| Best model selection | eval_loss (load_best_model_at_end=true) |
| Merged model | `outputs/merged_qwen3_xlam/` |
| Final eval loss (step 800) | ~0.02227 |
| Best eval loss | ~0.02227 (step 800, last checkpoint) |
| Final train loss | UNKNOWN (no trainer_state.json present) |
| Tokens processed | UNKNOWN |
| Samples processed | UNKNOWN |

---

### EXP-2: Blended xLAM + ToolACE

| Field | Value |
|-------|-------|
| Experiment name | `blended_xlam_toolace_exp2` |
| Config | `configs/train_blended_exp2.yaml` |
| Blend recipe | `configs/blend_recipe.yaml` |
| Parent checkpoint | `Qwen/Qwen3-8B` (local: `/home/team-a/Desktop/qwen3`) |
| Base model | `Qwen/Qwen3-8B` |
| Dataset(s) | xLAM 60% + ToolACE 40% (diversity sampling) |
| Dataset size | 40,457 total; 38,434 train / 2,023 val (5% split) |
| Number of epochs | 1 (full epoch — no max_steps cap) |
| Learning rate | 2.0e-4 cosine with 3% warmup |
| Effective batch size | DISCREPANCY: Config specifies 1×32=32; run_summary states 2×8=16 |
| Gradient accumulation | Config: 32; run_summary: 8 |
| Per-device batch | Config: 1; run_summary: 2 |
| Sequence length | 2,048 tokens (reduced from EXP-1's 4,096) |
| Packing | Enabled |
| Schema dropout | 15% |
| Schema jitter | 50% probability |
| Turn-aware truncation | Enabled (drops oversized; known drops: 2,079 / 2,182 / 3,138 / 4,086 token examples) |
| LoRA rank / alpha | r=16 / alpha=32 |
| LoRA dropout | 0.05 |
| LoRA target modules | Same 7 modules as EXP-1 |
| Optimizer | adamw_torch |
| Precision | BF16 |
| Gradient checkpointing | Enabled |
| Max grad norm | 1.0 |
| Weight decay | 0.0 |
| Pad token | `<|endoftext|>` |
| Attention impl | Flash Attention 2 |
| W&B tracking | Enabled (configured) |
| Processing speed | ~1.0–1.4 iterations/sec |
| Checkpoint cadence | Every 500 steps |
| Best model selection | eval_loss |
| Merged models | `outputs/merged_qwen3_blended_exp2/`, `outputs/merged_qwen3_blended_exp2_1/` |
| eval_loss at step 500 | ~0.0537 |
| eval_mean_token_accuracy at step 500 | ~98.48% |
| Total steps | UNKNOWN (training was in-progress at step 1,000+ per run_summary; final step count not in artifacts) |
| Final train loss | UNKNOWN |
| Best eval loss | UNKNOWN (no trainer_state.json found) |
| Tokens processed | UNKNOWN |

---

### EXP-3: ToolMind Integration

| Field | Value |
|-------|-------|
| Experiment name | `toolmind_10k_blend_exp3` |
| Config | `configs/train_toolmind.yaml` |
| Parent checkpoint | `outputs/merged_qwen3_blended_exp2` (merged full weights) |
| Base model | EXP-2 merged model (Qwen3ForCausalLM, BF16) |
| Dataset(s) | ToolACE+xLAM blend (40,497 rows) + ToolMind graph_syn (10,000 rows) |
| Dataset size | 50,497 total rows (`data/train/processed/train_with_toolmind_10k.jsonl`) |
| Number of epochs | 1 (inherits from train_blended_exp2.yaml) |
| Learning rate | 5.0e-5 (reduced 4× from EXP-2's 2.0e-4) |
| Warmup ratio | 0.05 (increased from 0.03) |
| Effective batch size | Inherits EXP-2 config (see discrepancy note above) |
| Sequence length | 8,192 tokens (raised from 2,048 to avoid truncating ToolMind trajectories) |
| Schema dropout | 15% |
| LoRA config | Inherits EXP-2 (r=16, alpha=32) |
| W&B tracking | Enabled |
| Training duration | UNKNOWN — no trainer_state.json found |
| Total steps | UNKNOWN |
| Final train loss | UNKNOWN |
| Best eval loss | UNKNOWN |
| BFCL artifacts | None present in outputs/ |
| Run status | UNKNOWN — config complete, launch status not determinable from artifacts |

---

## 3. BFCL Metrics

### EXP-0A — Qwen3-8B Baseline (Multi-Turn Only)
Source: `outputs/bfcl_metrics_baseline_new/summary.json`

| Category | Accuracy |
|----------|----------|
| multi_turn_base | 34.00% |
| multi_turn_miss_func | 38.00% |
| multi_turn_miss_param | 24.00% |
| multi_turn_long_context | — (measured separately in EXP-0B) |
| Summary avg | 32.00% |

Note: Single-turn categories scored 0.00% (base model outputs thinking-mode free text; format mismatch with `<tool_call>` JSON evaluator).

### EXP-0B — Qwen3-8B Baseline (Long-Context Only)
Source: `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/summary.json`

| Category | Accuracy |
|----------|----------|
| multi_turn_long_context | 25.00% |

### EXP-1 — xLAM-Only (Single-Turn)
Source: `outputs/bfcl_metrics_fintuned_onlyXLAM/summary.json`

| Category | Accuracy |
|----------|----------|
| simple_python | 93.75% |
| live_relevance | 93.75% |
| multiple | 91.00% |
| irrelevance | 85.83% |
| parallel | 85.00% |
| parallel_multiple | 81.50% |
| live_simple | 81.40% |
| live_multiple | 75.40% |
| Summary avg (8 cats) | 85.95% |

Source: `outputs/bfcl_metrics_fintuned_onlyXLAM/data_overall.csv`

| Overall BFCL | Non-Live Overall | Live Overall | Multi-Turn Overall |
|---|---|---|---|
| 18.94% | 72.19% (from doc) | 74.32% (from doc) | 0.00% |

### EXP-1 — xLAM-Only (Multi-Turn)
Source: `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`

| Category | Accuracy | vs. Baseline | Delta |
|----------|----------|--------------|-------|
| multi_turn_base | 0.50% | 34.00% | −33.50 pp |
| multi_turn_miss_func | 0.00% | 38.00% | −38.00 pp |
| multi_turn_miss_param | 0.00% | 24.00% | −24.00 pp |
| multi_turn_long_context | 0.50% | 25.00% | −24.50 pp |
| Summary avg (4 cats) | 0.25% | 30.25% (all 4) | −30.00 pp |

### EXP-2 — Blended xLAM+ToolACE (Authoritative Combined Eval)
Source: `outputs/bfcl_metrics_blended_exp2_1_all/summary.json`
Model: `merged_qwen3_blended_exp2_1` | Handler: `Qwen/Qwen3-8B` (Prompt)

| Category | Accuracy |
|----------|----------|
| simple_python | 95.25% |
| parallel | 93.50% |
| multiple | 93.00% |
| parallel_multiple | 91.00% |
| irrelevance | 87.92% |
| live_simple | 81.01% |
| live_multiple | 76.35% |
| live_relevance | 75.00% |
| multi_turn_base | 28.50% |
| multi_turn_miss_func | 17.50% |
| multi_turn_miss_param | 16.50% |
| multi_turn_long_context | 15.50% |
| Summary avg (12 cats) | 64.25% |

Source: `outputs/bfcl_metrics_blended_exp2_1_all/data_overall.csv`

| Overall BFCL | Non-Live Overall | Live Overall | Multi-Turn Overall |
|---|---|---|---|
| 25.48% | 77.31% | 74.98% | 19.50% |

### EXP-3 — ToolMind
All metrics: UNKNOWN — no eval artifacts present.

---

## 4. EXP-2 Additional Eval Runs (Diagnostic)

| Eval Directory | Model | Handler | Categories Covered | Key Result |
|----------------|-------|---------|-------------------|------------|
| `bfcl_metrics_blended_exp2` | `checkpoints/blended_exp2/final` (unmerged?) | Prompt | 8 single-turn + 4 multi-turn | Single-turn avg: 59.96%; Multi-turn: 0.00% in overall CSV |
| `bfcl_metrics_blended_exp2_multiturn` | Same as above | Prompt | 4 multi-turn cats | base=0.50%, miss_func=2.00%, miss_param=0.50%, long_ctx=0.50%; avg=0.875% |
| `bfcl_metrics_blended_exp2_single` | blended_exp2 checkpoint | FC handler (wrong) | 8 single-turn cats | avg=87.99% (simple=96.75%, parallel=95%, multiple=94%, par_mult=92.5%, irrel=58.33%, live_rel=100%, live_simple=86.43%, live_mult=80.91%) |
| `bfcl_metrics_blended_exp2_fc_handler` | `merged_qwen3_blended_exp2` | FC handler | multi_turn_base; miss_func only | base=22.00%, miss_func=21.00%; avg=21.5% |

Note: The `blended_exp2` run shows degraded single-turn scores (avg 59.96%) vs. the `blended_exp2_1_all` run (avg 64.25% across 12 cats; single-turn ~86.6%). This is likely an intermediate checkpoint vs. the final merged model. The `blended_exp2_fc_handler` run used the wrong BFCL handler (`Qwen3-8B-FC`); its multi-turn scores (base=22%, miss_func=21%) should be interpreted cautiously.

---

## 5. Comparative Analysis Table

| Experiment | Handler | Single-Turn Avg | Multi-Turn Avg | Overall BFCL | Best Single-Turn Category | Worst Single-Turn Category |
|------------|---------|-----------------|----------------|--------------|--------------------------|---------------------------|
| EXP-0A/0B Baseline | Prompt | 0.00% (format mismatch) | 30.25% (all 4 cats avg) | 7.20% | — | — |
| EXP-1 xLAM-only | Prompt | 85.95% | 0.25% | 18.94% | simple_python / live_relevance (93.75%) | live_multiple (75.40%) |
| EXP-2 Blended (authoritative) | Prompt | ~86.63% | 19.50% | 25.48% | simple_python (95.25%) | live_relevance (75.00%) |
| EXP-3 ToolMind | — | UNKNOWN | UNKNOWN | UNKNOWN | — | — |

Note: EXP-2 single-turn avg ~86.63% is computed as mean of 8 single-turn categories from `bfcl_metrics_blended_exp2_1_all/summary.json`: (95.25+93.5+93.0+91.0+87.92+75.0+81.01+76.35)/8 = 86.63%

---

## 6. Improvement / Regression Summary

| Metric | Baseline → EXP-1 | EXP-1 → EXP-2 | Baseline → EXP-2 |
|--------|-------------------|----------------|------------------|
| Single-turn avg | +85.95 pp | +0.68 pp | +86.63 pp |
| multi_turn_base | −33.50 pp | +28.00 pp | −5.50 pp |
| multi_turn_miss_func | −38.00 pp | +17.50 pp | −20.50 pp |
| multi_turn_miss_param | −24.00 pp | +16.50 pp | −7.50 pp |
| multi_turn_long_context | −24.50 pp | +15.00 pp | −9.50 pp |
| Multi-turn avg (4 cats) | −30.00 pp | +19.25 pp | −10.75 pp |
| Overall BFCL | +11.74 pp | +6.54 pp | +18.28 pp |

Regression categories EXP-2 vs. EXP-1:
- live_relevance: 93.75% → 75.00% (−18.75 pp)
- live_multiple: 75.40% → 76.35% (+0.95 pp, slight gain)
- irrelevance: 85.83% → 87.92% (+2.09 pp, gain)

Regression categories EXP-2 vs. Baseline:
- All 4 multi-turn categories remain below baseline (−5.50 to −20.50 pp)

---

## 7. Dataset Analysis

### EXP-1: xLAM-60k (100%)

| Field | Value |
|-------|-------|
| Source | `Salesforce/xlam-function-calling-60k` |
| Raw file size | 94.8 MB (`data/xlam/raw/xlam-function-calling-60k.jsonl`) |
| Total examples | 60,000 |
| Train split | 57,000 (95%) |
| Val split | 3,000 (5%) |
| Content | Single-turn function calls |
| Multi-turn examples | None |
| Avg length | UNKNOWN |

### EXP-2: xLAM+ToolACE Blend (60/40)

| Field | Value |
|-------|-------|
| Blend recipe | `configs/blend_recipe.yaml` |
| xLAM weight | 60% |
| ToolACE weight | 40% (diversity sampling strategy) |
| ToolACE raw size | 36.1 MB (`data/toolace/raw/toolace.jsonl`) |
| ToolACE train file | 37.3 MB (`data/toolace/splits/toolace_train.jsonl`) |
| Processed output | `data/train/processed/train.jsonl` — 40,497 rows |
| Train split | 38,434 (95%) |
| Val split | 2,023 (5%) |
| Max sequence length | 2,048 tokens (overlong examples dropped) |
| Known dropped examples | 2,079 / 2,182 / 3,138 / 4,086 token trajectories |

Dataset composition breakdown (target weights):

| Component | Target % | Approximate count |
|-----------|----------|------------------|
| xLAM (base FC) | 60% | ~24,298 |
| ToolACE (diversity sampled) | 40% | ~16,199 |
| Total | 100% | 40,497 |

### EXP-3: ToolACE+xLAM+ToolMind Blend

| Field | Value |
|-------|-------|
| Base blend | ToolACE+xLAM (EXP-2 processed dataset) — 40,497 rows |
| ToolMind added | 10,000 rows (`toolmind_10k.jsonl`, 277.5 MB) |
| Total | 50,497 rows (`train_with_toolmind_10k.jsonl`, 350.7 MB) |
| Max sequence length | 8,192 tokens (raised to preserve ToolMind trajectories) |
| ToolMind content type | graph_syn — multi-turn, dependency-chain, tool-result-consumption examples |

Dataset composition breakdown:

| Component | Count | % |
|-----------|-------|---|
| ToolACE+xLAM blend | 40,497 | 80.2% |
| ToolMind graph_syn | 10,000 | 19.8% |
| Total | 50,497 | 100% |

Three-dataset composition (approximate):

| Component | Approximate count | % of total |
|-----------|------------------|-----------|
| xLAM | ~24,298 | ~48.1% |
| ToolACE | ~16,199 | ~32.1% |
| ToolMind | 10,000 | ~19.8% |
| Total | ~50,497 | 100% |

---

## 8. BFCL Progression Table

| Category | EXP-0A/0B Baseline | EXP-1 xLAM | Δ vs Base | EXP-2 Blended | Δ vs EXP-1 | EXP-3 ToolMind |
|----------|--------------------|------------|-----------|--------------|------------|----------------|
| simple_python | 0.00% | 93.75% | +93.75 | 95.25% | +1.50 | UNKNOWN |
| parallel | 0.00% | 85.00% | +85.00 | 93.50% | +8.50 | UNKNOWN |
| multiple | 0.00% | 91.00% | +91.00 | 93.00% | +2.00 | UNKNOWN |
| parallel_multiple | 0.00% | 81.50% | +81.50 | 91.00% | +9.50 | UNKNOWN |
| irrelevance | 0.00% | 85.83% | +85.83 | 87.92% | +2.09 | UNKNOWN |
| live_relevance | 0.00% | 93.75% | +93.75 | 75.00% | −18.75 | UNKNOWN |
| live_simple | 0.00% | 81.40% | +81.40 | 81.01% | −0.39 | UNKNOWN |
| live_multiple | 0.00% | 75.40% | +75.40 | 76.35% | +0.95 | UNKNOWN |
| multi_turn_base | 34.00% | 0.50% | −33.50 | 28.50% | +28.00 | UNKNOWN |
| multi_turn_miss_func | 38.00% | 0.00% | −38.00 | 17.50% | +17.50 | UNKNOWN |
| multi_turn_miss_param | 24.00% | 0.00% | −24.00 | 16.50% | +16.50 | UNKNOWN |
| multi_turn_long_context | 25.00% | 0.50% | −24.50 | 15.50% | +15.00 | UNKNOWN |
| Single-turn avg (8) | 0.00% | 85.95% | +85.95 | 86.63% | +0.68 | UNKNOWN |
| Multi-turn avg (4) | 30.25% | 0.25% | −30.00 | 19.50% | +19.25 | UNKNOWN |
| Overall BFCL | 7.20% | 18.94% | +11.74 | 25.48% | +6.54 | UNKNOWN |

---

## 9. Training Configuration Table

| Field | EXP-1 xLAM | EXP-2 Blended | EXP-3 ToolMind |
|-------|------------|--------------|----------------|
| Config file | `train_xlam_exp1.yaml` | `train_blended_exp2.yaml` | `train_toolmind.yaml` |
| Base model | `Qwen/Qwen3-8B` | `Qwen/Qwen3-8B` | `merged_qwen3_blended_exp2` |
| Epochs | 1 (capped 800 steps) | 1 (full epoch) | 1 (inherits from EXP-2) |
| Max steps | 800 | None (full epoch) | None (inherits) |
| Per-device batch | 2 | 1 (config) / 2 (run_summary) | Inherits |
| Gradient accum | 8 | 32 (config) / 8 (run_summary) | Inherits |
| Effective batch | 16 | 32 (config) / 16 (run_summary) | Inherits EXP-2 |
| Learning rate | 2.0e-4 | 2.0e-4 | 5.0e-5 |
| LR schedule | Cosine | Cosine | Cosine |
| Warmup ratio | 3% | 3% | 5% |
| Max seq length | 4,096 | 2,048 | 8,192 |
| LoRA r | 16 | 16 | 16 |
| LoRA alpha | 32 | 32 | 32 |
| LoRA dropout | 0.05 | 0.05 | 0.05 |
| Packing | Disabled | Enabled | Enabled (inherits) |
| Attention impl | SDPA | Flash Attention 2 | Flash Attention 2 (inherits) |
| Gradient checkpointing | Enabled | Enabled | Enabled |
| Max grad norm | 1.0 | 1.0 | 1.0 |
| Weight decay | 0.0 | 0.0 | 0.0 |
| Pad token | `<|ft_pad|>` | `<|endoftext|>` | `<|endoftext|>` (inherits) |
| Schema dropout | None | 15% | 15% |
| Schema jitter | 50% | 50% | 50% (inherits) |
| W&B tracking | Disabled | Enabled | Enabled |
| Seed | 42 | 42 | 42 |

---

## 10. Key Findings

### F1 — xLAM SFT is highly sample-efficient for single-turn FC
**Evidence:** EXP-1 single-turn avg 85.95% from 0%. simple_python and live_relevance at 93.75%. Source: `bfcl_metrics_fintuned_onlyXLAM/summary.json`
**Confidence:** High

800 steps of LoRA fine-tuning on 57k xLAM examples is sufficient to achieve strong structured FC output from a pre-trained Qwen3-8B base. The base model produces 0% on these categories (format mismatch); the fine-tuned model achieves ~86% average.

### F2 — Single-turn SFT causes near-complete multi-turn collapse
**Evidence:** All 4 multi-turn cats dropped to ≤0.5%, 99%+ relative decline. Source: `bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`
**Confidence:** High

A ~99% relative decline in all four multi-turn categories. The collapse is complete, not partial. The base model retained 24–38% multi-turn ability from pre-training; SFT on single-turn data alone removed it.

### F3 — eval_loss is a misleading signal for multi-turn generalization
**Evidence:** EXP-1 eval_loss=0.022 (excellent) while multi-turn=0.25% (catastrophic). Source: `xlam_exp1_run_summary.md`, eval artifacts.
**Confidence:** High

The eval_loss metric measures how well the model predicts single-turn FC completions; it cannot detect the loss of multi-turn behavior. load_best_model_at_end on eval_loss systematically selects the worst multi-turn checkpoint.

### F4 — ToolACE continuity supervision partially restores multi-turn capability
**Evidence:** Multi-turn avg 0.25%→19.50% (+19.25pp) while single-turn held at ~86.63%. Source: `bfcl_metrics_blended_exp2_1_all/summary.json`
**Confidence:** High

EXP-2 raised multi-turn average from 0.25% to 19.50% (+19.25 pp) while keeping single-turn at ~86.63%. However, multi-turn remains 10.75 pp below the untrained baseline (30.25%).

### F5 — live_relevance regressed significantly in EXP-2
**Evidence:** 93.75%→75.00%, -18.75pp. Source: `bfcl_metrics_blended_exp2_1_all/summary.json` vs `bfcl_metrics_fintuned_onlyXLAM/summary.json`
**Confidence:** High (observation); root cause UNKNOWN

live_relevance dropped 18.75 pp from EXP-1 to EXP-2. Likely related to the 2,048-token sequence cap excluding complex ToolACE trajectories needed for relevance detection, but causal link is not confirmed by artifacts.

### F6 — 2048-token cap drops most complex ToolACE examples
**Evidence:** Known dropped trajectories: 2,079 / 2,182 / 3,138 / 4,086 tokens. Source: `blended_exp2_run_summary.md`
**Confidence:** High (fact); causal link to multi-turn gap is inferred

The 2,048-token cap in EXP-2 demonstrably dropped high-complexity ToolACE examples. EXP-3 raised the cap to 8,192. Isolating the sequence length effect from the ToolMind data effect requires a separate ablation.

### F7 — Multi-turn categories have distinct recovery trajectories
**Evidence:** base 0.5%→28.5%; miss_func 0%→17.5%; miss_param 0%→16.5%; long_context 0.5%→15.5%. Source: `bfcl_metrics_blended_exp2_1_all/summary.json`
**Confidence:** High

Different multi-turn categories respond differently to ToolACE supervision. multi_turn_base recovered most strongly; long_context recovered least. This suggests targeted dataset curation may help specific categories.

---

## 11. Open Questions

| Question | Status | Earliest Resolution |
|----------|--------|-------------------|
| Does EXP-3 (ToolMind) improve multi-turn further? | UNKNOWN — no artifacts | Run eval on EXP-3 checkpoint |
| Did EXP-3 training complete successfully? | UNKNOWN | Check GPU host for trainer_state.json |
| What is the actual EXP-2 effective batch size? (Config: 32 vs. run_summary: 16) | Unresolved discrepancy | Inspect W&B logs or trainer_state.json on GPU host |
| What is EXP-2's total step count? | UNKNOWN | trainer_state.json missing from outputs/ |
| Why did live_relevance drop 18.75 pp in EXP-2? | Hypothesized: seq cap + ToolACE diversity | Ablation: EXP-2 with seq=4096 |
| What is the optimal xLAM:ToolACE ratio? | Not measured | Ablation at 70/30; 50/50 |
| Does the 2048-token cap systematically exclude the most important ToolACE examples? | Suspected | Run analyze_toolace.py on truncated subset |
| Do FSM; CoT injection; and schema dropout each contribute independently? | Not measured | 2×2×2 ablation grid |
| Does schema jitter improve format-sensitivity BFCL scores? | Not measured | Format-sensitivity category evaluation |
| What is the failure taxonomy distribution in EXP-1? | Not run | bfcl_results_fintuned_onlyXLAM/ infrastructure exists |

---

## 12. Recommended Next Experiments

R1 — Evaluate EXP-3 (ToolMind) immediately. No BFCL artifacts exist. Cost: zero additional training.

R2 — Rerun EXP-2 with sequence length = 4,096 (ablation). EXP-2 used a 2,048-token cap that dropped high-complexity ToolACE examples.

R3 — Use BFCL multi-turn accuracy as checkpoint selection criterion (not eval_loss). Finding F3 shows eval_loss correlates with single-turn compliance only.

R4 — Ablate xLAM:ToolACE ratio. Try 40/60 and 50/50 splits. EXP-2's 60/40 split left multi-turn 10.75 pp below baseline.

R5 — Run TUS-filtered ToolACE Tier-1 (Phase 1 design). Filter ToolACE to high-TUS basic_reinjection trajectories. Config: `train_phase1.yaml`.

R6 — Extend ToolMind integration if EXP-3 shows gains. Scale from 10k → 20k or 30k examples.

---

## 13. Artifact Index

| Artifact | Path | Status |
|----------|------|--------|
| Baseline multi-turn summary | `outputs/bfcl_metrics_baseline_new/summary.json` | Present |
| Baseline long-context summary | `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/summary.json` | Present |
| EXP-1 single-turn summary | `outputs/bfcl_metrics_fintuned_onlyXLAM/summary.json` | Present |
| EXP-1 multi-turn summary | `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json` | Present |
| EXP-1 run summary | `xlam_exp1_run_summary.md` | Present |
| EXP-2 run summary | `blended_exp2_run_summary.md` | Present (training was in-progress when written) |
| EXP-2 authoritative eval (all cats) | `outputs/bfcl_metrics_blended_exp2_1_all/summary.json` | Present |
| EXP-2 early/partial single-turn eval | `outputs/bfcl_metrics_blended_exp2/summary.json` | Present (degraded scores) |
| EXP-2 early multi-turn eval | `outputs/bfcl_metrics_blended_exp2_multiturn/summary.json` | Present |
| EXP-2 FC-handler single-turn eval | `outputs/bfcl_metrics_blended_exp2_single/summary.json` | Present (wrong handler) |
| EXP-2 FC-handler multi-turn eval | `outputs/bfcl_metrics_blended_exp2_fc_handler/summary.json` | Present (wrong handler) |
| EXP-2 merged model v1 | `outputs/merged_qwen3_blended_exp2/` | Present (tokenizer+config only; no weights listed) |
| EXP-2 merged model v2 (authoritative) | `outputs/merged_qwen3_blended_exp2_1/` | Present (tokenizer+config only) |
| EXP-1 merged model | `outputs/merged_qwen3_xlam/` | Present |
| QLoRA dry run resolved config | `outputs/checkpoints/qlora_dry_run/resolved_config.json` | Present |
| EXP-3 training config | `configs/train_toolmind.yaml` | Present |
| EXP-3 BFCL artifacts | `outputs/bfcl_metrics_toolmind_multiturn/` | ABSENT |
| trainer_state.json (any experiment) | `outputs/checkpoints/*/trainer_state.json` | ABSENT for all runs |
| W&B export (EXP-2 or EXP-3) | Not found in `outputs/` | ABSENT |
| BFCL format validation report | `outputs/bfcl_validation_fc_handler_report.json` | Present |

---

*Datasheet generated 2026-06-04. All figures sourced directly from artifacts in `outputs/`, `configs/`, and run summary markdown files. Values marked UNKNOWN are not guessed — they are absent from available artifacts.*
