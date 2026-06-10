# EXPERIMENT_RESULTS.md

Canonical source of truth for all ToolCallLM experiments.
Every number in this document is sourced directly from `outputs/` artifacts, commit records, or run summaries.
If a value is not present in an artifact, it is stated as **Not yet measured** or **Insufficient evidence**.

Evidence hierarchy: `outputs/` JSON/CSV scores > run summaries > progress report commit records > config files.

---

## Executive Summary

| Item | Value |
|------|-------|
| Total experiments with artifacts | 3 (baseline_new, xlam_exp1, exp2_blended) |
| Experiments currently running | 1 (exp2_blended — as of May 29, 2026) |
| Strongest result so far | Exp 1 single-turn avg **86.0%** (from 0% baseline) |
| Worst regression so far | Exp 1 multi-turn avg **0.25%** (from 32% baseline) |
| Primary open question | Does ToolACE continuity supervision in Exp 2 restore multi-turn without collapsing single-turn? |

**Current project state:** Exp 1 (xLAM-only) is complete and evaluated. Exp 2 (60/40 xLAM/ToolACE blend) completed training and is pending BFCL evaluation. All baseline evaluations are committed. Infrastructure is validated.

---

## Experiment Registry

| Experiment ID | Status | Dataset | Model | Method | Date |
|---|---|---|---|---|---|
| `baseline_new` | Complete - evaluated | None (base model) | Qwen3-8B | Inference only — BFCL multi-turn | May 27, 2026 |
| `baseline_new_multi_turn_long_context` | Complete - evaluated | None (base model) | Qwen3-8B | Inference only — long-context multi-turn | May 27, 2026 |
| `xlam_exp1` | Complete - evaluated | xLAM-60k (100%) | Qwen3-8B | BF16 LoRA, 800 steps | May 27–28, 2026 |
| `blended_xlam_toolace_exp2` | Training complete — **BFCL eval pending** | xLAM 60% + ToolACE 40% | Qwen3-8B | BF16 LoRA, 1 epoch | May 29, 2026 |

---

## Experiment Details

---

### EXP-0A: `baseline_new` (Qwen3-8B Base, Multi-Turn)

#### Metadata

| Field | Value |
|-------|-------|
| Experiment name | `baseline_new` |
| Config used | Not a training run — BFCL inference on base model |
| Dataset | None (base weights) |
| Model | `Qwen/Qwen3-8B` |
| Training method | None |
| Checkpoint location | N/A (base model weights) |
| Results artifacts | `outputs/bfcl_metrics_baseline_new/` |
| Score JSONs | `outputs/bfcl_metrics_baseline_new/Qwen_Qwen3-8B/multi_turn/*.json` |
| Summary JSON | `outputs/bfcl_metrics_baseline_new/summary.json` |

#### Goal

Establish the multi-turn BFCL v4 reference point for the unmodified Qwen3-8B base model. This defines the "before fine-tuning" ceiling for multi-turn behavior that subsequent experiments must not fall below.

#### Results

**Training metrics:** None — no training run.

**BFCL multi-turn scores** (source: `outputs/bfcl_metrics_baseline_new/summary.json`):

| Category | Accuracy | Correct | Total |
|----------|----------|---------|-------|
| multi_turn_base | **34.00%** | 68 | 200 |
| multi_turn_miss_func | **38.00%** | 76 | 200 |
| multi_turn_miss_param | **24.00%** | 48 | 200 |
| **Average (summary.json)** | **32.00%** | — | — |

Source: `outputs/bfcl_metrics_baseline_new/Qwen_Qwen3-8B/multi_turn/BFCL_v4_multi_turn_base_score.json`, `_miss_func_score.json`, `_miss_param_score.json`.

**Overall BFCL accuracy** (source: `outputs/bfcl_metrics_baseline_new/data_overall.csv`): `7.20%`

Note: the 7.20% overall figure is low because it includes single-turn categories where the base model failed completely (format mismatch — base model uses thinking mode output, not `<tool_call>` XML).

**Single-turn scores:** 0.00% across all non-live and live categories — base model does not produce strict `<tool_call>` JSON format. Source: `data_non_live.csv`, `data_live.csv`.

**Long-context multi-turn:** See EXP-0B.

#### Key Observations

- Base Qwen3-8B achieves 24–38% on multi-turn BFCL categories without any FC fine-tuning.
- Base model single-turn scores are 0% due to format mismatch — it produces free-text tool calls via thinking mode.
- Multi-turn scores are non-zero because multi-turn BFCL evaluation is more tolerant of format variation.

#### Interpretation

The gap between multi-turn (24–38%) and single-turn (0%) for the base model reflects a difference in evaluation strictness, not model capability. Pre-training gave Qwen3-8B conversational multi-turn behavior; FC fine-tuning will add strict single-turn format compliance but must not remove the multi-turn behavior.

---

### EXP-0B: `baseline_new_multi_turn_long_context` (Qwen3-8B Base, Long-Context)

#### Metadata

| Field | Value |
|-------|-------|
| Config | BFCL inference only |
| Dataset | None |
| Model | `Qwen/Qwen3-8B` |
| Results artifacts | `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/` |
| Summary JSON | `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/summary.json` |

#### Goal

Establish the base model's long-context multi-turn performance as a separate reference point (supplementary to EXP-0A).

#### Results

| Category | Accuracy | Correct | Total |
|----------|----------|---------|-------|
| multi_turn_long_context | **25.00%** | 50 | 200 |

Source: `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/Qwen_Qwen3-8B/multi_turn/BFCL_v4_multi_turn_long_context_score.json`.

#### Key Observations

Base model achieves 25.00% on long-context multi-turn — consistent with the 24–38% range seen in EXP-0A. This is the reference point for long-context collapse detection in subsequent fine-tuned models.

---

### EXP-1: `xlam_exp1` (xLAM-Only, Single-Turn Control)

#### Metadata

| Field | Value |
|-------|-------|
| Experiment name | `xlam_exp1` |
| Config | `configs/train_xlam_exp1.yaml` |
| Dataset | `Salesforce/xlam-function-calling-60k` — 100% weight |
| Training examples | 57,000 (60k total; 3k held out as val at 5%) |
| Model | `Qwen/Qwen3-8B` (local path: `/home/team-a/Desktop/qwen3`) |
| Training method | BF16 LoRA, r=16, alpha=32, dropout=0.05 |
| Max seq length | 4096 tokens |
| Pad token | `<\|ft_pad\|>` (id 151669 — later replaced by `<\|endoftext\|>` for inference) |
| Checkpoint location | `outputs/checkpoints/xlam_exp1/` |
| Merged model | `outputs/merged_qwen3_xlam/` |
| Single-turn eval artifacts | `outputs/bfcl_metrics_fintuned_onlyXLAM/` |
| Multi-turn eval artifacts | `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/` |
| Run summary | `xlam_exp1_run_summary.md` |
| Date started | May 27, 2026 (~14:48 UTC) |
| Date completed | May 28, 2026 |

#### Goal

Establish the single-turn FC ceiling achievable from pure xLAM SFT. Measure the degree of multi-turn regression caused by single-turn-only training data. No ToolACE, no synthetic augmentation — methodologically clean controlled baseline.

#### Results

**Training metrics** (source: `xlam_exp1_run_summary.md`):

| Metric | Value |
|--------|-------|
| Steps completed | 800 (hard cap) |
| Effective batch size | 16 (2 per device × 8 grad accum) |
| Learning rate | 2.0e-4 cosine with 3% warmup |
| eval_loss (step 800) | **~0.02227** |
| Optimizer | adamw_torch |

**Single-turn BFCL scores** (source: `outputs/bfcl_metrics_fintuned_onlyXLAM/summary.json`, per-score JSONs):

| Category | Accuracy | Correct | Total |
|----------|----------|---------|-------|
| simple_python | **93.75%** | 375 | 400 |
| live_relevance | **93.75%** | 15 | 16 |
| multiple | **91.00%** | 182 | 200 |
| irrelevance | **85.83%** | 206 | 240 |
| parallel | **85.00%** | 170 | 200 |
| parallel_multiple | **81.50%** | 163 | 200 |
| live_simple | **81.40%** | 210 | 258 |
| live_multiple | **75.40%** | 794 | 1053 |
| **Average (summary.json)** | **85.95%** | — | — |

Source: `outputs/bfcl_metrics_fintuned_onlyXLAM/Qwen_Qwen3-8B/non_live/` and `live/` score JSONs.

Non-live overall: **72.19%** (source: `data_non_live.csv`).
Live overall: **74.32%** (source: `data_live.csv`).
Overall BFCL (all categories): **18.94%** (source: `data_overall.csv`; low because multi-turn categories dragged average down).

**Multi-turn BFCL scores** (source: `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`, per-score JSONs):

| Category | Exp 1 | Baseline | Delta |
|----------|-------|----------|-------|
| multi_turn_base | **0.50%** | 34.00% | -33.50 pp |
| multi_turn_miss_func | **0.00%** | 38.00% | -38.00 pp |
| multi_turn_miss_param | **0.00%** | 24.00% | -24.00 pp |
| multi_turn_long_context | **0.50%** | 25.00% | -24.50 pp |
| **Average (summary.json)** | **0.25%** | 32.00% (excl. long ctx) | -31.75 pp |

Multi-turn overall (data_multi_turn.csv): **0.25%** (base 0.50%, miss_func 0.00%, miss_param 0.00%, long_context 0.50%).

Source: `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/Qwen_Qwen3-8B/multi_turn/` score JSONs.

#### Key Observations

- Single-turn accuracy jumped from 0% (base, format mismatch) to 85.95% average after 800 steps.
- `simple_python` and `live_relevance` reached 93.75%.
- Multi-turn accuracy collapsed from a 32% baseline to 0.25% average — an approximately 99.2% relative decline.
- All four multi-turn categories regressed; `miss_func` and `miss_param` reached exactly 0.00%.
- eval_loss of 0.02227 confirms the model genuinely learned the FC mapping (not a collation or masking artifact).

#### Interpretation

xLAM-60k contains zero multi-turn reinjection examples. The model learned the mapping (system_prompt + schemas + user_query) → tool_call with high fidelity, but was never exposed to the sequence (tool_result → continuation). When presented with tool-result turns at evaluation, it has no learned behavior — the result is degenerate output. The 34–38% baseline multi-turn capability from pre-training was overwritten.

The eval_loss of 0.022 is consistent with correct response-only masking and a meaningful gradient signal. If masking had been broken (training against system prompt tokens), loss would be lower but the model would learn nothing FC-specific.

---

### EXP-2: `blended_xlam_toolace_exp2` (60/40 xLAM + ToolACE Blend)

#### Metadata

| Field | Value |
|-------|-------|
| Experiment name | `blended_xlam_toolace_exp2` |
| Config | `configs/train_blended_exp2.yaml` |
| Blend recipe | `configs/blend_recipe.yaml` |
| Dataset | xLAM 60% + ToolACE 40% (diversity sampling) |
| Training examples | 38,434 (post-truncation, post-blend) |
| Validation examples | 2,023 (5%) |
| Model | `Qwen/Qwen3-8B` (local path: `/home/team-a/Desktop/qwen3`) |
| Training method | BF16 LoRA, r=16, alpha=32, dropout=0.05 |
| Max seq length | **2048 tokens** (reduced from Exp 1's 4096) |
| Pad token | `<\|endoftext\|>` |
| Schema dropout | 15% (non-required descriptions removed) |
| Schema jitter | 50% probability (JSON Schema vs. Python signature) |
| Checkpoint location | `outputs/checkpoints/blended_xlam_toolace_exp2/` |
| Results artifacts | **Not yet present in outputs/** |
| Date started | May 29, 2026 (~00:50 UTC) |
| Status | **Training complete — BFCL evaluation pending** |

#### Goal

Test the continuity supervision hypothesis: does adding ToolACE trajectories (which show tool-result → continuation behavior) restore multi-turn ability without collapsing the 85.95% single-turn performance established in Exp 1?

Three simultaneous architectural changes were added relative to Exp 1:
1. FSM constrained decoding (inference only — `outlines` library, fallback if unavailable)
2. `_thought` field CoT injection via `thought_injection.py`
3. Schema dropout at 15%

#### Results

**Training metrics at step 500 checkpoint** (source: `blended_exp2_run_summary.md`):

| Metric | Value |
|--------|-------|
| eval_loss (step 500) | **~0.0537** |
| eval_mean_token_accuracy (step 500) | **~98.48%** |
| Steps completed (as of report) | 1000+ |

**BFCL evaluation:** **Not yet measured**

The training log is at `outputs/logs/train_blended_exp2.log` per the run summary, but no BFCL score artifacts exist under `outputs/` for this experiment at time of writing.

**Notable truncation events** (source: `blended_exp2_run_summary.md`): ToolACE trajectories of 2079, 2182, 3138, and 4086 tokens were dropped by turn-aware truncation at the 2048 token cap. These are among the longest/most complex multi-turn examples in the dataset.

#### Key Observations

- Training converged normally (loss 0.0537, token accuracy 98.48% at step 500).
- Processing speed: ~1.0–1.4 iterations/sec (from run summary log description).
- Some high-value ToolACE trajectories were dropped due to the 2048-token cap.
- BFCL results are pending.

#### Interpretation

**Not yet available.** BFCL evaluation must be run to determine whether continuity supervision was effective.

---

## BFCL History

### Single-Turn BFCL

| Experiment | simple_python | multiple | parallel | parallel_multiple | irrelevance | live_relevance | live_simple | live_multiple | **Avg (8 cats)** | Delta vs Previous |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP-0A (baseline) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** | — |
| EXP-1 (xlam_exp1) | 93.75% | 91.00% | 85.00% | 81.50% | 85.83% | 93.75% | 81.40% | 75.40% | **85.95%** | +85.95 pp |
| EXP-2 (blended) | — | — | — | — | — | — | — | — | **Not yet measured** | — |

Source: `outputs/bfcl_metrics_fintuned_onlyXLAM/summary.json`.
Baseline 0.00% is due to format mismatch (base model outputs thinking-mode text, not `<tool_call>` JSON).

---

### Multi-Turn BFCL

| Experiment | multi_turn_base | multi_turn_miss_func | multi_turn_miss_param | multi_turn_long_context | **Avg** | Delta vs Previous |
|---|---|---|---|---|---|---|
| EXP-0A (baseline) | 34.00% | 38.00% | 24.00% | — | **32.00%** | — |
| EXP-0B (baseline long-ctx) | — | — | — | 25.00% | **25.00%** | — |
| EXP-1 (xlam_exp1) | 0.50% | 0.00% | 0.00% | 0.50% | **0.25%** | -31.75 pp |
| EXP-2 (blended) | — | — | — | — | **Not yet measured** | — |

Source: `outputs/bfcl_metrics_baseline_new/summary.json`, `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`.

---

### Per-Category Absolute Scores

| Category | Baseline | EXP-1 | EXP-2 |
|---|---|---|---|
| simple_python | 0.00% | 93.75% | — |
| parallel | 0.00% | 85.00% | — |
| multiple | 0.00% | 91.00% | — |
| parallel_multiple | 0.00% | 81.50% | — |
| irrelevance | 0.00% | 85.83% | — |
| live_relevance | 0.00% | 93.75% | — |
| live_simple | 0.00% | 81.40% | — |
| live_multiple | 0.00% | 75.40% | — |
| multi_turn_base | 34.00% | 0.50% | — |
| multi_turn_miss_func | 38.00% | 0.00% | — |
| multi_turn_miss_param | 24.00% | 0.00% | — |
| multi_turn_long_context | 25.00% | 0.50% | — |

---

## Findings and Lessons

### Finding 1: xLAM SFT Produces Strong Single-Turn FC from Scratch

**Evidence:**
- EXP-1 single-turn average: 85.95% (8-category average)
- `simple_python`: 93.75% (375/400 correct)
- `live_relevance`: 93.75% (15/16 correct)

**Source:** `outputs/bfcl_metrics_fintuned_onlyXLAM/summary.json`

**Confidence:** High

800 steps of LoRA fine-tuning on 57k xLAM examples is sufficient to achieve strong structured FC output from a pre-trained Qwen3-8B base. The base model produces 0% on these categories (format mismatch); the fine-tuned model achieves ~86% average.

---

### Finding 2: xLAM-Only SFT Causes Near-Complete Multi-Turn Collapse

**Evidence:**
- EXP-1 multi_turn_base: 0.50% (down from 34.00%)
- EXP-1 multi_turn_miss_func: 0.00% (down from 38.00%)
- EXP-1 multi_turn_miss_param: 0.00% (down from 24.00%)
- EXP-1 multi_turn_long_context: 0.50% (down from 25.00%)

**Source:** `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`, `outputs/bfcl_metrics_baseline_new/summary.json`

**Confidence:** High

A ~99% relative decline in all four multi-turn categories. The collapse is complete, not partial. The base model retained 24–38% multi-turn ability from pre-training; SFT on single-turn data alone removed it.

---

### Finding 3: Single-Turn and Multi-Turn Ability Are Independently Trainable

**Evidence:**
- Base model: 0% single-turn, 24–38% multi-turn
- EXP-1: 86% single-turn, 0.25% multi-turn
- The transition is a direct inversion — gaining one lost the other

**Source:** Both baseline summaries and EXP-1 summary

**Confidence:** High

The base model has pre-trained multi-turn ability; fine-tuning on single-turn FC data overwrites it. This implies the two capabilities occupy similar representational space in the model, and training data composition directly controls the tradeoff.

---

### Finding 4: eval_loss Does Not Correlate with Multi-Turn BFCL

**Evidence:**
- EXP-1 eval_loss = 0.02227 (very low — good single-turn convergence)
- EXP-1 multi-turn average = 0.25% (catastrophic)

**Source:** `xlam_exp1_run_summary.md`

**Confidence:** High (within this experiment; broader generalization needs more data points)

The eval_loss metric measures how well the model predicts single-turn FC completions; it cannot detect the loss of multi-turn behavior. Using `load_best_model_at_end` with `metric_for_best_model: eval_loss` would select the checkpoint with best single-turn format accuracy, not best multi-turn recovery. **Phase 1 config correctly sets `load_best_model_at_end: false` for this reason.**

---

### Finding 5: Base Model Has Genuine Multi-Turn Ability Pre-Tuning

**Evidence:**
- `multi_turn_base`: 34.00% without FC fine-tuning
- `multi_turn_miss_func`: 38.00%
- `multi_turn_long_context`: 25.00%

**Source:** `outputs/bfcl_metrics_baseline_new/summary.json`, `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/summary.json`

**Confidence:** High

Qwen3-8B's pre-training includes conversational multi-turn data. These scores represent recoverable capability — the goal of ToolACE supervision is to restore, not create from scratch.

---

## Failed Assumptions

### Assumption 1: eval_loss is a Reliable Proxy for BFCL

**Status: Falsified**

**Evidence:** EXP-1 eval_loss = 0.02227 (excellent) while multi-turn BFCL = 0.25% (catastrophic).

**Source:** `xlam_exp1_run_summary.md`, `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`

Using eval_loss as the checkpoint selection criterion will systematically select checkpoints that are best at single-turn format compliance, not at multi-turn generalization.

---

### Assumption 2: xLAM Training Would Partially Preserve Multi-Turn Ability

**Status: Falsified**

**Evidence:** Multi-turn dropped from 32% avg to 0.25% avg — a near-complete collapse, not a partial degradation.

**Source:** `outputs/bfcl_metrics_baseline_new/summary.json`, `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`

The regression was expected in direction but not in magnitude. 0.50% maximum across four categories is not partial forgetting — it is near-total erasure.

---

### Assumption 3: `DataCollatorWithPadding` is Correct for SFT with Explicit Labels

**Status: Falsified (pre-EXP-1, infrastructure investigation)**

**Evidence:** Commit `5ebc43f` (May 26, 2026) documents that the original code used `DataCollatorWithPadding` which overwrites `-100` label masks at collation time, zeroing out the gradient signal. This was identified and fixed before any experiment ran.

**Source:** `docs/WEEK2_PROGRESS_REPORT.md`, Milestone 1

The correct collator is `DataCollatorForSeq2Seq`. This was fixed in infrastructure stabilization before Exp 1.

---

### Assumption 4: Naive Token Truncation is Safe

**Status: Falsified (pre-EXP-1, infrastructure investigation)**

**Evidence:** Finding 1 in commit `f695e7e` (May 26, 2026): `input_ids[:max_seq_length]` truncation can split mid-`<tool_call>` JSON block, producing malformed JSON as a positive training label.

**Source:** `docs/WEEK2_PROGRESS_REPORT.md`, Milestone 2

Fixed by turn-aware truncation (`drop_overlong=True`) which drops full examples rather than slicing them.

---

### Assumption 5: `dict(messages)` Creates a Dict Copy of a List

**Status: Falsified (pre-EXP-2 discovery)**

**Evidence:** Commit `73c2ba4` (May 28, 2026): `dict(messages)` where `messages` is `list[dict]` silently extracts the first key-value pair from each dict element rather than copying. With 50% jitter probability, ~50% of EXP-2 training rows would have been silently corrupted.

**Source:** `docs/WEEK2_PROGRESS_REPORT.md`, Milestone 12

Fixed before Exp 2 training passed any checkpoint. Verification script confirmed 0% corruption on 300 rows post-fix.

---

### Assumption 6: `bfcl_model_name: "Qwen/Qwen3-8B-FC"` Routes to the Correct Evaluator

**Status: Falsified (pre-experiment, infrastructure investigation)**

**Evidence:** Finding 2 in commit `f695e7e`: `Qwen3-8B-FC` routes BFCL to the Hermes-format handler expecting OpenAI-style JSON, while the fine-tuned Qwen3-8B produces `<tool_call>` XML tags. This would have deflated evaluation scores regardless of model quality.

**Source:** `docs/WEEK2_PROGRESS_REPORT.md`, Milestone 2

Fixed in `eval_bfcl.yaml` before any experiment evaluation.

---

## Major Investigations

### Investigation 1: Training Pipeline Correctness (May 26, 2026)

**Symptoms:** Pre-run static analysis of the initial commit revealed three cooperating bugs:
1. `DataCollatorWithPadding` instead of `DataCollatorForSeq2Seq` — `-100` label mask overwritten at collation
2. `dataset.py` not producing explicit `labels` tensors
3. No `masking.py` module for response-only label construction

**Evidence:** Commit `5ebc43f`, `docs/WEEK2_PROGRESS_REPORT.md` Milestone 1

**Root cause:** The initial commit staged a skeleton pipeline that had not been run end-to-end. The masking and collation layers were incomplete.

**Fix:** Added `masking.py`, rewrote `dataset.py`, switched to `DataCollatorForSeq2Seq`. Added 244+ masking tests.

**Impact:** Without this fix, every training run would have computed loss against system prompt tokens rather than response tokens — the model would have learned nothing FC-specific. All downstream experiments depend on this fix being correct.

**Validation:** EXP-1 eval_loss = 0.02227 is consistent with genuine response-token learning, not system-prompt memorization.

---

### Investigation 2: Multi-Turn Collapse in EXP-1 (May 28, 2026)

**Observations:**
- Qwen3-8B baseline: multi_turn_base = 34%, miss_func = 38%, miss_param = 24%, long_context = 25%
- xLAM fine-tuned: multi_turn_base = 0.50%, miss_func = 0.00%, miss_param = 0.00%, long_context = 0.50%
- ~99% relative decline across all four categories

**Evidence:** `outputs/bfcl_metrics_baseline_new/summary.json`, `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json`

**Hypothesis considered — format mismatch:** The baseline evaluation used `bfcl_model_name: "Qwen3-8B-FC"` (before the fix). This could cause the baseline multi-turn scores to be underestimated. Status: **partially applicable but does not explain 0% post-finetuning.** The finetuned evaluation used the corrected model name.

**Hypothesis considered — catastrophic forgetting:** SFT on single-turn FC data overwrites multi-turn conversational ability. Status: **supported.** xLAM contains zero multi-turn reinjection examples. The model learned "user query → tool call" but was never exposed to "tool result → continuation."

**Hypothesis considered — EOS/pad token change:** The `<\|ft_pad\|>` → `<\|endoftext\|>` pad token fix (applied before multi-turn eval) could have affected behavior. Status: **insufficient evidence.** The collapse is too severe to be explained by tokenizer configuration alone.

**Conclusion:** Catastrophic forgetting hypothesis is supported. The model's pre-trained multi-turn capability was overwritten by single-turn FC supervision. This motivates ToolACE continuity supervision in EXP-2.

---

### Investigation 3: `dict(messages)` Data Corruption Bug (May 28, 2026)

**Symptoms:** During pre-EXP-2 verification, the schema format distribution in `blended.jsonl` showed fewer jittered examples than expected.

**Evidence:** Commit `73c2ba4`, `docs/WEEK2_PROGRESS_REPORT.md` Milestone 12

**Root cause:** `apply_schema_jitter_to_messages(dict(messages), ...)` — `dict()` on a `list[dict]` silently extracts the first key-value pair from each element rather than creating a copy. Result: messages structure corrupted for all rows processed through the jitter path.

**Fix:** Changed `dict(messages)` to `messages` (pass list directly). Added four assertion guards.

**Impact:** EXP-2 training data was being prepared at the time of discovery. The fix was applied before training passed its first evaluation checkpoint. Verification script (`verify_dataset_fix.py`) confirmed 0% skip rate on 300 rows post-fix.

**Note:** EXP-1 was not affected — schema jitter was introduced after EXP-1 training completed.

---

## Open Questions

| Question | Blocking Dependency | Earliest Resolution |
|---|---|---|
| Does ToolACE continuity supervision restore multi-turn BFCL? | EXP-2 BFCL evaluation | After EXP-2 eval completes |
| Does EXP-2 preserve Exp 1's 85.95% single-turn? | EXP-2 BFCL evaluation | After EXP-2 eval completes |
| Does 2048-token cap in EXP-2 exclude the highest-TUS ToolACE trajectories? | Quantify truncation rate on high-TUS subset | Run `analyze_toolace.py` on blended.jsonl |
| What is the optimal xLAM:ToolACE ratio for single-turn vs. multi-turn balance? | Ablation experiments at 70/30, 50/50 | Not yet scheduled |
| Do FSM, CoT injection, and schema dropout each contribute independently? | 2×2×2 ablation grid | Not yet scheduled |
| Does schema jitter improve robustness to format variation? | Dedicated format-sensitivity BFCL run | Not yet measured |
| What failure taxonomy distribution does EXP-1 exhibit? | Run failure analysis on `bfcl_results_fintuned_onlyXLAM/` | Infrastructure exists; not yet run |
| Does TUS-filtered ToolACE Tier-1 (Phase 1 approach) outperform unfiltered 40% blend? | Phase 1 training + BFCL eval | Phase 1 not yet launched |

---

## Future Experiment Queue

### EXP-2-EVAL: EXP-2 BFCL Evaluation

**Hypothesis:** The 60/40 xLAM/ToolACE blend with continuity supervision restores multi-turn above the 24% baseline while keeping single-turn above 80%.

**Status:** Pending — training complete, evaluation not run.

**Blocking dependencies:** None. Run: `python scripts/run_phase1_bfcl_eval.py --run-dir outputs/checkpoints/blended_xlam_toolace_exp2`

---

### EXP-3 (Planned): Phase 1 — xLAM + ToolACE Tier-1

**Hypothesis:** Filtering ToolACE to high-TUS basic_reinjection trajectories (Tier-1 only) will produce cleaner multi-turn signal with less noise than the unfiltered 40% blend used in EXP-2.

**Status:** Config exists (`configs/train_phase1.yaml`). Dataset pipeline not yet run.

**Blocking dependencies:**
1. Run `scripts/analyze_toolace.py` on raw ToolACE to generate TUS scores
2. Run `scripts/split_toolace.py` to produce `toolace_train.jsonl` (Tier-1 subset)
3. Run `build_phase1_dataset.py` to produce blended train.jsonl

---

### EXP-4 (Planned): ToolACE Weight Ablation

**Hypothesis:** There exists an optimal xLAM:ToolACE weight ratio that maximizes the sum of single-turn and multi-turn BFCL scores.

**Status:** Not yet scheduled.

**Blocking dependencies:** EXP-2 results must exist to define the baseline for comparison.

---

### EXP-5 (Planned): Architectural Ablations

**Hypothesis:** FSM constrained decoding, CoT `_thought` injection, and schema dropout each have independent positive effects on multi-turn BFCL.

**Status:** Not yet scheduled.

**Blocking dependencies:** EXP-2 results. GPU budget for 2×2×2 = 8 runs.

---

### EXP-6 (Planned): DPO Alignment

**Hypothesis:** Preference optimization penalizing argument hallucination and rewarding clarification behavior will improve `miss_func` and `miss_param` categories.

**Status:** Not yet designed. No implementation exists.

**Blocking dependencies:** SFT baseline (EXP-2 or Phase 1) must be completed. Preference pair generation pipeline does not exist.

---

## Artifact Index

| Artifact | Path |
|---|---|
| Baseline multi-turn summary | `outputs/bfcl_metrics_baseline_new/summary.json` |
| Baseline long-context summary | `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/summary.json` |
| EXP-1 single-turn summary | `outputs/bfcl_metrics_fintuned_onlyXLAM/summary.json` |
| EXP-1 multi-turn summary | `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json` |
| EXP-1 run summary | `xlam_exp1_run_summary.md` |
| EXP-2 run summary | `blended_exp2_run_summary.md` |
| EXP-1 merged model | `outputs/merged_qwen3_xlam/` |
| QLoRA dry run resolved config | `outputs/checkpoints/qlora_dry_run/resolved_config.json` |
| Week 2 progress report | `docs/WEEK2_PROGRESS_REPORT.md` |
| Experiments reference | `docs/EXPERIMENTS.md` |

---

## Update Protocol

When adding a new experiment:

1. Add a row to **Experiment Registry**.
2. Add a full **Experiment Details** section using the same structure as above.
3. Update the **BFCL History** tables with actual numbers from `outputs/`.
4. Add new **Findings** if the results support or falsify a hypothesis.
5. Add to **Failed Assumptions** if an assumption was invalidated.
6. Close resolved **Open Questions** and add new ones.
7. Move experiments from **Future Experiment Queue** to **Experiment Details** once results exist.

Do not write speculative results. Use **Not yet measured** until `outputs/` artifacts exist.

*Last updated: May 29, 2026. Evidence base: `outputs/bfcl_metrics_baseline_new/`, `outputs/bfcl_metrics_fintuned_onlyXLAM/`, `outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/`, `outputs/bfcl_metrics_baseline_new_multi_turn_long_context/`, `xlam_exp1_run_summary.md`, `blended_exp2_run_summary.md`, `docs/WEEK2_PROGRESS_REPORT.md`.*
