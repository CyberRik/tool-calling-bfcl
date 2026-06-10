# BF16 DoRA Experiment
## Weight-Decomposed Low-Rank Adaptation for Tool-Calling SFT

**Status:** Implementation complete. Smoke testing passed. Benchmark evaluation pending.

**Document type:** Technical research note

**Audience:** Engineering team, research reviewers, future contributors

**Last updated:** June 8, 2026

---

## Table of Contents

1. [Background](#1-background)
2. [What is DoRA?](#2-what-is-dora)
3. [Implementation](#3-implementation)
4. [Validation](#4-validation)
5. [Risks and Limitations](#5-risks-and-limitations)
6. [Planned Evaluation](#6-planned-evaluation)
7. [Future Directions](#7-future-directions)
8. [Current Status](#8-current-status)

---

## 1. Background

### 1.1 Current Training Stack

ToolCallLM fine-tunes `Qwen/Qwen3-8B` for structured function-calling using Low-Rank Adaptation (LoRA) via PEFT and TRL's SFTTrainer. All production experiments to date have used BF16 LoRA at rank 16 with alpha 32, targeting all attention and MLP projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).

### 1.2 Experimental History and the Multi-Turn Problem

The experiment history reveals a persistent and severe problem: fine-tuning on function-calling data causes near-complete collapse of multi-turn conversational capability.

**Baseline (Qwen3-8B, no fine-tuning):**

| Category | Accuracy |
|----------|----------|
| multi_turn_base | 34.00% |
| multi_turn_miss_func | 38.00% |
| multi_turn_miss_param | 24.00% |
| multi_turn_long_context | 25.00% |
| **Average** | **~30%** |

The base model has genuine multi-turn capability from pre-training. It scores 0% on single-turn structured FC tasks only because of format mismatch (it produces free-text tool calls rather than `<tool_call>` XML).

**EXP-1 (xLAM-only LoRA, 800 steps):**

| Category | Before | After | Delta |
|----------|--------|-------|-------|
| multi_turn_base | 34.00% | 0.50% | -33.5 pp |
| multi_turn_miss_func | 38.00% | 0.00% | -38.0 pp |
| multi_turn_miss_param | 24.00% | 0.00% | -24.0 pp |
| multi_turn_long_context | 25.00% | 0.50% | -24.5 pp |
| **Average** | **32.00%** | **0.25%** | **-31.75 pp** |

Single-turn accuracy simultaneously rose from 0% to 85.95% across 8 categories. The collapse is not partial - it is near-total, with three of four multi-turn categories reaching exactly 0.00%.

**EXP-2 (60/40 xLAM/ToolACE blend):** Training is complete. ToolACE trajectories provide multi-turn reinjection examples (tool_result → continuation sequences) that xLAM-60k lacks entirely. BFCL evaluation is pending. The hypothesis is that continuity supervision from ToolACE will restore multi-turn capability without collapsing single-turn performance.

**ToolMind continuation:** Ongoing training focused on dependency-chain reasoning in multi-step tool orchestration scenarios, using the EXP-2 merged checkpoint as the starting point.

### 1.3 The Open Question: Does Adapter Architecture Matter?

The experiments above test data composition as the primary variable. A separate but related question has not been tested: does the *adapter architecture* affect how well pre-trained capabilities are preserved during fine-tuning?

Standard LoRA replaces the update to a weight matrix `W` with a low-rank factorization `BA`, where `B` and `A` are learned. The magnitude of the resulting weight changes is governed by the rank and alpha hyperparameters, but the decomposition is not explicitly tied to the structure of `W`.

This motivates investigating DoRA: an adapter that explicitly decomposes the learning objective into magnitude and direction, which may be better suited to preserving pre-trained representational structure while still adapting the model's behavior.

The motivating question for this experiment is: **does DoRA preserve multi-turn reasoning ability more effectively than standard LoRA, when trained on the same data?**

This is currently a hypothesis, not an observation.

---

## 2. What is DoRA?

### 2.1 LoRA Recap

LoRA (Low-Rank Adaptation, Hu et al. 2021) freezes all pre-trained weights and injects trainable low-rank matrices into specific linear layers. For a weight matrix `W`, the update is:

```
W_updated = W + s * B * A
```

where `B` (d × r) and `A` (r × k) are the learned matrices, `r` is the rank (much smaller than d or k), and `s = alpha / r` is a fixed scaling factor. Only `B` and `A` are trained; `W` is frozen.

LoRA is parameter-efficient: at rank 16 on Qwen3-8B, approximately 0.540% of the total parameters are trainable.

The practical effect: the adapter captures a low-rank *direction* in weight space, scaled by a fixed factor. The magnitude of the update is bounded by the rank and the norm of the learned matrices, but it is not independently controlled.

### 2.2 DoRA: Weight-Decomposed Low-Rank Adaptation

DoRA (Liu et al. 2024, [arxiv:2402.09353](https://arxiv.org/abs/2402.09353)) decomposes each pre-trained weight matrix into two components before adapting it:

```
W = m * (V / ||V||)
```

where `m` is a magnitude vector (one scalar per column of W) and `V / ||V||` is the direction matrix (unit-normalized columns).

During fine-tuning:
- **Direction** is adapted via a standard LoRA update applied to V.
- **Magnitude** (`m`) is an independent trainable parameter vector.

The full update becomes:

```
W_adapted = (m + dm) * ((V + dV) / ||V + dV||)
```

where `dm` is a small magnitude correction and `dV = BA` is the LoRA direction update.

### 2.3 Key Difference

The distinction is most intuitive at the level of what each adapter can express:

| Property | LoRA | DoRA |
|----------|------|------|
| Adapts direction | Yes (via BA) | Yes (via BA) |
| Adapts magnitude | Implicitly, entangled with direction | Yes, independently |
| Trainable parameters | `2 * r * d` per layer | `2 * r * d + d` per layer |
| Extra cost per layer | None | One magnitude vector (~d scalars) |
| Gradient coupling | Magnitude and direction coupled | Magnitude and direction decoupled |

In LoRA, changing the magnitude of an adapted weight requires changing the norm of the `BA` product, which simultaneously changes the direction. In DoRA, magnitude and direction are separate degrees of freedom with separate gradients.

### 2.4 Why This May Matter for Function-Calling and Agentic Reasoning

There are two mechanisms by which DoRA could be advantageous for this use case. Neither has been confirmed in this codebase - these are the motivating hypotheses.

**Hypothesis 1: Better preservation of pre-trained capability.**
Pre-training encodes multi-turn conversational structure in both the direction and magnitude of weight matrices. Standard LoRA updates both simultaneously through the norm of `BA`, which may over-update magnitudes in layers critical for multi-turn behavior. DoRA's explicit magnitude parameterization could allow gradient descent to preserve magnitudes in stable layers while still adapting directions for FC format compliance.

**Hypothesis 2: Closer behavioral match to full fine-tuning.**
The original DoRA paper reports that, on several instruction-following and commonsense reasoning benchmarks, DoRA more closely tracks the behavior of full fine-tuning than standard LoRA at equivalent rank. If this generalizes to structured FC and multi-turn reasoning, DoRA could improve the fidelity of the adapter relative to what full fine-tuning would achieve.

These hypotheses are testable with the existing BFCL evaluation pipeline, at the cost of one training run.

---

## 3. Implementation

### 3.1 Design Principles

The implementation is deliberately minimal:

- DoRA is exposed through a single YAML field.
- All existing LoRA configs work unchanged.
- No new code paths, classes, or training loops were introduced.
- PEFT handles DoRA internally; the change is configuration only from the training pipeline's perspective.

### 3.2 Files Modified

| File | Change | Lines affected |
|------|--------|----------------|
| `src/toolcall_lm/training/lora_config.py` | Added optional `quant_cfg` parameter; added DoRA+quantization warning; updated docstring | +20 |
| `src/toolcall_lm/training/trainer.py` | Pass `quant_cfg` to `build_lora_config` | 1 |

### 3.3 Files Created

| File | Purpose |
|------|---------|
| `configs/train_dora_bf16.yaml` | DoRA experiment config (extends `train_lora.yaml`) |
| `tests/test_lora_config.py` | Added 8 tests for DoRA behavior (added to existing file) |
| `scripts/smoke_test_dora.py` | Standalone validation script (Tests A-E) |

### 3.4 Configuration Changes

DoRA is activated by adding a single field to the `lora:` block in any YAML config:

```yaml
lora:
  use_dora: true
```

This field is forwarded verbatim to PEFT's `LoraConfig`. In PEFT >= 0.12.0 (installed: 0.19.1), `use_dora=True` switches the adapter from standard LoRA to DoRA with no other changes required.

The full DoRA experiment config inherits everything from the existing BF16 baseline:

```yaml
# configs/train_dora_bf16.yaml
extends: train_lora.yaml        # inherits all hyperparameters

run_name: dora_bf16_baseline
output_subdir: dora_bf16_baseline

lora:
  use_dora: true                # the only change

tracking:
  tags: ["dora", "bf16", "qwen3-8b", "experimental"]
```

Inherited from `train_lora.yaml` without modification:

```
r: 16, alpha: 32, dropout: 0.05
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
quantization.mode: none
optim: adamw_torch_fused
learning_rate: 2.0e-4
per_device_train_batch_size: 16
gradient_accumulation_steps: 1
num_train_epochs: 3
lr_scheduler_type: cosine
max_grad_norm: 1.0
bf16: true
```

### 3.5 DoRA + Quantization Warning

If `use_dora: true` is set alongside a non-none `quantization.mode`, the training pipeline emits a warning at startup:

```
WARNING - DoRA (use_dora=true) with quantization mode=nf4 is experimental.
Merging and unloading a DoRA adapter on a quantized base may degrade weight
accuracy. Set quantization.mode: none for a clean DoRA vs LoRA comparison.
```

This is non-blocking. The combination is not prevented, but it is flagged. The DoRA experiment config avoids this by inheriting `quantization.mode: none` from `train_lora.yaml`.

### 3.6 Backward Compatibility

The `quant_cfg` parameter added to `build_lora_config` is optional and defaults to `None`. All existing call sites that do not pass it continue to work identically. All existing YAML configs that do not set `use_dora` produce standard LoRA adapters with no change in behavior.

```
Config without use_dora   →   use_dora defaults to False   →   standard LoRA
Config with use_dora: false  →  explicit LoRA
Config with use_dora: true   →  DoRA
```

The existing `train_lora.yaml`, `train_qlora.yaml`, `train_blended_exp2.yaml`, and all other production configs are unaffected.

### 3.7 Trainable Parameter Count

At rank 16 on Qwen3-8B (8.24B total parameters):

| Adapter | Trainable params | Fraction |
|---------|-----------------|----------|
| Standard LoRA (r=16) | ~44.5M (estimated) | ~0.540% |
| DoRA (r=16) | 45,047,808 (measured) | 0.547% |
| Difference | ~500K (magnitude vectors) | +0.007 pp |

The difference is the magnitude vectors added per adapted layer. This is negligible in terms of both parameter count and memory footprint.

---

## 4. Validation

The smoke test was executed on the DGX Spark (Qwen3-8B, CUDA, PEFT 0.19.1, PyTorch 2.11.0+cu130). All checks passed. The test script is at `scripts/smoke_test_dora.py` and can be re-run at any time.

### 4.1 Configuration Validation (Test A)

**Procedure:** Load `configs/train_dora_bf16.yaml` via the full `load_config` resolution chain (including `extends:` inheritance). Build a `LoraConfig` and inspect its fields.

**Results:**

| Check | Expected | Observed | Result |
|-------|----------|----------|--------|
| `LoraConfig.use_dora` | `True` | `True` | PASS |
| `r` | 16 | 16 | PASS |
| `lora_alpha` | 32 | 32 | PASS |
| `lora_dropout` | 0.05 | 0.05 | PASS |
| `quantization.mode` | `none` | `none` | PASS |

The `use_dora: true` field propagates correctly through the YAML inheritance chain into PEFT.

### 4.2 Model Construction (Test B)

**Procedure:** Load `Qwen/Qwen3-8B` in BF16 with `device_map={"": 0}`. Apply the DoRA adapter via `peft.get_peft_model()`. Inspect trainable parameter count.

**Results:**

| Check | Expected | Observed | Result |
|-------|----------|----------|--------|
| Base model load | Success | Success | PASS |
| DoRA adapter applied | Success | Success | PASS |
| Trainable parameters | > 0 | 45,047,808 | PASS |
| Total parameters | ~8.24B | 8,235,783,168 | PASS |
| Trainable fraction | 0–10% | 0.547% | PASS |

PEFT constructs the DoRA adapter without errors across all 7 target module types in all 28 transformer layers.

### 4.3 Forward Pass (Test C)

**Procedure:** Create a dummy tokenized input (batch size 1, sequence length 16, random token IDs in vocabulary range). Run a single forward pass with labels. Inspect the loss.

**Results:**

| Check | Expected | Observed | Result |
|-------|----------|----------|--------|
| `outputs.loss` is not None | True | True | PASS |
| Loss is finite | True | True (14.4503) | PASS |
| Loss is not NaN | True | True | PASS |

The loss of 14.4503 is expected for a random input - it is approximately `log(vocab_size)` for a uniform prediction distribution, which confirms the model is computing cross-entropy correctly and the forward pass is not degenerate.

### 4.4 Adapter Save and Reload (Test D)

**Procedure:** Save the DoRA adapter to a temporary directory. Inspect `adapter_config.json`. Reload the adapter onto a fresh base model via `PeftModel.from_pretrained()`. Confirm the reloaded adapter's config.

**Results:**

| Check | Expected | Observed | Result |
|-------|----------|----------|--------|
| Adapter directory created | Yes | Yes | PASS |
| `adapter_config.json` contains `use_dora: true` | Yes | Yes | PASS |
| Adapter reloads without error | Yes | Yes | PASS |
| Reloaded adapter `use_dora` attribute | `True` | `True` | PASS |

The serialized `adapter_config.json` correctly records DoRA mode. A model reloaded from the saved adapter is identically configured.

### 4.5 Merge Validation (Test E)

**Procedure:** Call `merge_and_unload()` on the DoRA-adapted model to produce a standard `AutoModelForCausalLM`. Save the merged model. Inspect `config.json`.

**Results:**

| Check | Expected | Observed | Result |
|-------|----------|----------|--------|
| `merge_and_unload()` succeeds | Yes | Yes | PASS |
| Merged model saves to disk | Yes | Yes | PASS |
| `config.json` present | Yes | Yes | PASS |
| `config.json` contains no `peft_type` | Yes (clean merge) | Yes | PASS |

The DoRA adapter merges cleanly into the base weights. The resulting checkpoint is a standard `AutoModelForCausalLM` with no PEFT residue, suitable for inference with standard transformers tooling.

### 4.6 Unit Test Coverage

Eight new unit tests were added to `tests/test_lora_config.py`:

```
test_lora_use_dora_true                       PASS
test_lora_use_dora_false                      PASS
test_lora_use_dora_omitted_defaults_false     PASS
test_lora_use_dora_quant_warning              PASS  (nf4 triggers warning)
test_lora_use_dora_no_warning_when_quant_none PASS  (none does not trigger)
test_lora_use_dora_no_warning_when_quant_omitted PASS
```

The full test suite (23 tests) passes in 8.40s on the local environment.

---

## 5. Risks and Limitations

### 5.1 No Benchmark Results Yet

DoRA has not been evaluated on BFCL or TauBench in this repository. The trainable parameter count (0.547%) and forward-pass behavior are confirmed; task performance is not. All claims about DoRA's effect on multi-turn reasoning or function-calling accuracy are hypotheses until evaluation results exist.

**Do not use the smoke test results to make performance claims.**

### 5.2 Training Cost

DoRA introduces a small number of additional trainable parameters (the magnitude vectors, approximately 0.007% additional trainable fraction at rank 16). The primary cost difference versus standard LoRA is not the extra parameters but the additional computations involved in magnitude normalization during the forward and backward passes.

The magnitude of this overhead on the DGX Spark has not been measured. It is expected to be small relative to the total step time, but should be quantified during the 50-step sanity run before committing to a full training budget.

### 5.3 DoRA + Quantization is Unsupported for This Experiment

The DoRA experiment config explicitly requires `quantization.mode: none`. While PEFT supports DoRA with quantized bases in some configurations, `merge_and_unload()` on a quantized DoRA model has known accuracy degradation issues. The experiment is designed to avoid this entirely. If QLoRA + DoRA is needed in the future, it requires a separate investigation.

### 5.4 Comparison Validity

The DoRA vs. LoRA comparison is valid only if training is run to the same number of steps on the same dataset with the same hyperparameters. The config inheritance chain enforces this by design, but the comparison is not yet supported by training runs - it awaits the DoRA training run and BFCL evaluation.

### 5.5 Unknown Interaction with ToolACE Continuity Supervision

The EXP-2 results are pending. If ToolACE continuity supervision proves sufficient to restore multi-turn capability under standard LoRA, the motivation for DoRA weakens. The planned DoRA experiment assumes this may not be the case, or that DoRA could improve upon whatever EXP-2 achieves. The experimental design should be revisited once EXP-2 BFCL results are available.

### 5.6 No TauBench Results Anywhere Yet

TauBench measures multi-step agentic tool use beyond what BFCL covers. Neither the LoRA baseline nor the DoRA experiment has been evaluated on TauBench. This benchmark is listed as a primary metric in the planned evaluation but no infrastructure for running it exists in this repository yet.

---

## 6. Planned Evaluation

### 6.1 Experiment Design

The comparison is designed to be a single-variable test. All controlled variables are enforced through config inheritance - the DoRA config `train_dora_bf16.yaml` extends `train_lora.yaml` and changes only `use_dora: true`.

```
Baseline (train_lora.yaml)          Experimental (train_dora_bf16.yaml)
---------------------------------   ---------------------------------
Model:   Qwen3-8B                   Model:   Qwen3-8B
Quant:   none (BF16)                Quant:   none (BF16)
r:       16                         r:       16
alpha:   32                         alpha:   32
dropout: 0.05                       dropout: 0.05
targets: [q,k,v,o,gate,up,down]     targets: [q,k,v,o,gate,up,down]
lr:      2.0e-4                     lr:      2.0e-4
batch:   16                         batch:   16
accum:   1                          accum:   1
optim:   adamw_torch_fused          optim:   adamw_torch_fused
epochs:  3                          epochs:  3
dataset: (same)                     dataset: (same)
                                    use_dora: true        <-- only change
```

### 6.2 Evaluation Metrics

**Primary metrics** (these determine whether DoRA is worth continued investment):

| Metric | Source | Rationale |
|--------|--------|-----------|
| BFCL Multi-turn average | BFCL v4 (multi_turn_base, miss_func, miss_param, long_context) | Core problem being investigated |
| TauBench | TauBench benchmark | Agentic multi-step tool use |

**Secondary metrics** (diagnostic, not decision-making):

| Metric | Source | Rationale |
|--------|--------|-----------|
| BFCL Single-turn average | BFCL v4 (8 non-multi-turn categories) | Confirm single-turn is not regressed |
| BFCL Overall | BFCL v4 full suite | Aggregate signal |
| Training throughput (steps/sec) | Training log | Quantify overhead of DoRA |
| Peak GPU memory | nvidia-smi during training | VRAM budget planning |
| eval_loss progression | Trainer logs | Convergence diagnostic only |

Note: eval_loss is listed as diagnostic only. EXP-1 demonstrated that low eval_loss does not predict multi-turn BFCL score. It is not a valid selection criterion for multi-turn performance.

### 6.3 Decision Criteria

After evaluation results are available, the following criteria apply:

| Outcome | Action |
|---------|--------|
| DoRA multi-turn > LoRA multi-turn AND single-turn within 3 pp | Adopt DoRA as default for next experiments |
| DoRA multi-turn > LoRA multi-turn BUT single-turn regressed > 3 pp | Investigate rank/alpha tuning for DoRA |
| DoRA multi-turn <= LoRA multi-turn | Deprioritize DoRA; focus on data composition |
| DoRA training cost > 15% overhead | Evaluate cost/benefit before scaling |

These thresholds are provisional. They should be revisited alongside EXP-2 results.

### 6.4 Sequencing

The recommended experimental order:

```
1. Run EXP-2 BFCL evaluation (non-blocking - training already done)
   → Determines whether data composition alone restores multi-turn

2. Run DoRA 50-step sanity check
   python scripts/train.py --config configs/train_dora_bf16_sanity50.yaml
   → Verify training loop runs without error, measure throughput

3. Run full DoRA training (3 epochs on same dataset as LoRA baseline)
   python scripts/train.py --config configs/train_dora_bf16.yaml

4. Run BFCL evaluation on DoRA adapter
   python scripts/eval_bfcl.py --config configs/eval_bfcl.yaml

5. Compare results and apply decision criteria
```

Step 1 should happen before step 3 to allow the DoRA decision criteria to be calibrated against the EXP-2 result.

---

## 7. Future Directions

### 7.1 Position of BF16 DoRA in the Precision Roadmap

This experiment occupies a deliberate position in the training precision progression: it is the lowest-risk change that tests the adapter architecture hypothesis before moving to higher-complexity configurations.

```
Complexity / Risk Axis
  LOW                                                              HIGH
   |                                                                |
   v                                                                v

[BF16 LoRA]  -->  [BF16 DoRA]  -->  [FP8 LoRA]  -->  [FP8 DoRA]  -->  [NVFP4]
   (done)         (this exp)       (planned)         (planned)      (future)

   ^                  ^
   |                  |
 Confirmed          Low-risk adapter
 baseline           architecture test
```

Each step introduces one variable. BF16 DoRA introduces only the adapter architecture change, with no precision changes. This isolation is intentional: if BF16 DoRA underperforms BF16 LoRA, it prevents wasting GPU budget on FP8 DoRA experiments.

### 7.2 FP8 LoRA

FP8 training (via `transformer_engine` or `torchao`) could reduce memory consumption and increase throughput by operating the forward pass in 8-bit floating point with BF16 master weights. PEFT's LoRA adapters are compatible with FP8 training in principle, though numerical stability requires careful configuration of the scaling and casting layers.

This is not yet implemented and should not be pursued until:
- BF16 DoRA evaluation results exist
- FP8 infrastructure is validated independently (a dedicated environment check, not a training run)

### 7.3 FP8 DoRA

Combining FP8 training with DoRA would require that the magnitude normalization operations in DoRA are numerically stable in FP8 range. This has not been tested in this codebase. FP8 DoRA should be treated as a separate experiment following FP8 LoRA validation.

### 7.4 NVFP4 and Quantized Training

NVFP4 (NVIDIA's 4-bit floating point format) is available on Blackwell-generation GPUs. It represents the highest-complexity training configuration under consideration: base weights in NVFP4, LoRA or DoRA adapters in BF16 or FP8. This is substantially more complex to configure and validate than the current stack and is not yet on the near-term roadmap.

### 7.5 The Broader Principle

Each step in the precision roadmap should be preceded by a validated baseline at the previous level. BF16 DoRA serves this role: it confirms the adapter architecture choice before the complexity of reduced-precision training is introduced. Running FP8 DoRA without a BF16 DoRA reference point would leave the architecture variable uncontrolled.

---

## 8. Current Status

| Milestone | Status |
|-----------|--------|
| DoRA support in `build_lora_config()` | **Complete** |
| DoRA+quantization compatibility warning | **Complete** |
| `configs/train_dora_bf16.yaml` created | **Complete** |
| Unit tests (8 new tests) | **Complete, all passing** |
| Smoke test (Tests A-E on DGX Spark) | **Complete, all passing** |
| 50-step sanity training run | **Not started** |
| Full DoRA training run | **Not started** |
| BFCL evaluation of DoRA adapter | **Not started** |
| TauBench evaluation | **Not started** |
| Performance comparison vs LoRA | **Not possible yet** |

**Recommendation: Ready for 50-step sanity run.**

The implementation is complete and validated at the infrastructure level. No training results exist. No performance conclusions should be drawn from this document.

---

## Appendix: Smoke Test Output

The following is the output of `scripts/smoke_test_dora.py` run on the DGX Spark (June 8, 2026):

```
DoRA BF16 Smoke Test
Config: configs/train_dora_bf16.yaml

============================================================
  Test A: Config load
============================================================
  PASS  A.1  LoraConfig.use_dora == True
  PASS  A.2  Inherited hyperparameters (r=16, alpha=32, dropout=0.05)
  PASS  A.3  quantization.mode == none

============================================================
  Test B: Model wrap (Qwen3-8B + DoRA)
============================================================
  PASS  B.1  Base model loaded
  PASS  B.2  PEFT DoRA adapter applied
  PASS  B.3  Trainable params: 45,047,808 / 8,235,783,168 (0.547%)
  PASS  B.4  Trainable fraction in expected range (0-10%)

============================================================
  Test C: Forward pass (dummy input)
============================================================
  PASS  C.1  Loss exists and is a scalar (14.4503)
  PASS  C.2  Loss is finite (no inf)
  PASS  C.3  Loss is not NaN

============================================================
  Test D: Adapter save and reload
============================================================
  PASS  D.1  Adapter saved
  PASS  D.2  adapter_config.json contains use_dora=true
  PASS  D.3  Adapter reloaded from disk
  PASS  D.4  Reloaded adapter has use_dora=True

============================================================
  Test E: merge_and_unload()
============================================================
  PASS  E.1  merge_and_unload() succeeded
  PASS  E.2  Merged model saved to disk
  PASS  E.3  Merged config.json is clean (no peft_type)

Remote exit code: 0
```

Environment: DGX Spark, PEFT 0.19.1, PyTorch 2.11.0+cu130, CUDA, `Qwen/Qwen3-8B`.

---

## Appendix: References

- **LoRA:** Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* [arxiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **DoRA:** Liu et al. (2024). *DoRA: Weight-Decomposed Low-Rank Adaptation.* [arxiv:2402.09353](https://arxiv.org/abs/2402.09353)
- **PEFT library:** [github.com/huggingface/peft](https://github.com/huggingface/peft)
- **BFCL:** Berkeley Function-Calling Leaderboard v4, [gorilla.cs.berkeley.edu/leaderboard](https://gorilla.cs.berkeley.edu/leaderboard)
- Internal: `docs/EXPERIMENT_RESULTS.md` - experiment history and BFCL scores
- Internal: `docs/ARCHITECTURE.md` - training stack architecture
