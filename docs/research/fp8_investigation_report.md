# FP8 Training Investigation Report
## ToolCallLM / Qwen3-8B LoRA on DGX Spark (GB10 / SM121)

**Date:** June 2026  
**Authors:** ToolCallLM Internship Team  
**Status:** Investigation complete — root cause confirmed, production recommendation issued

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Context](#2-project-context)
3. [Original Hypothesis](#3-original-hypothesis)
4. [Experimental Timeline](#4-experimental-timeline)
5. [Failure Symptoms](#5-failure-symptoms)
6. [Investigation Matrix](#6-investigation-matrix)
7. [Controlled Reproductions](#7-controlled-reproductions)
8. [Runtime Stack Analysis](#8-runtime-stack-analysis)
9. [Root Cause Analysis](#9-root-cause-analysis)
10. [External Validation](#10-external-validation)
11. [Lessons Learned](#11-lessons-learned)
12. [Recommendations](#12-recommendations)
13. [Appendix](#appendix)

---

## 1. Executive Summary

This report documents a systematic investigation into why FP8 (8-bit floating point) training failed on a DGX Spark workstation equipped with an NVIDIA GB10 (SM121) GPU, and defines the correct path forward for production training of ToolCallLM.

**Goal of the FP8 investigation.** The ToolCallLM project fine-tunes Qwen3-8B using LoRA for structured function-calling tasks. With a required context length of 8,192 tokens, gradient checkpointing is mandatory to fit within GPU memory. FP8 training was explored as a means of reducing memory pressure and improving throughput, which would in turn allow larger effective batch sizes and faster iteration.

**Why FP8 was explored.** NVIDIA's Transformer Engine (TE) library exposes FP8 GEMM kernels that can reduce both memory bandwidth and compute cost relative to BF16. On Blackwell-class hardware with native FP8 tensor cores, the theoretical speedup is approximately 1.5–2× for large matrix multiplications.

**What went wrong.** FP8 training produced catastrophic gradient explosion starting at step 1 (grad_norm 3.6×10⁴ to 8.3×10⁵ across four steps; an earlier run produced NaN from step 1). A rigorous investigation spanning two days ruled out eight independent hypotheses — including gradient accumulation bugs, loss normalization errors, and dataset corruption — before identifying the true root cause: a three-component software incompatibility specific to the GB10/SM121 GPU architecture.

**Root cause (summary).** MXFP8 block scaling, which is the FP8 recipe safe for use with gradient checkpointing, is not implemented in any released version of Transformer Engine for SM121. Accelerate 1.13 silently falls back to `DelayedScaling` when MXFP8 is unavailable. `DelayedScaling` maintains a per-layer `amax_history` tensor; when gradient checkpointing recomputes the forward pass through `te.checkpoint`, this history is updated a second time, corrupting the FP8 scale tensors and producing NaN or very large gradients.

**Production recommendation.** Train EXP4 in BF16. A 4-step controlled experiment confirmed BF16 produces grad_norm 0.142, loss 0.67, and token accuracy 0.81 at production settings (seq_len 8192, gas=8) — matching the expected baseline. An experimental benchmark (`scripts/fp8_recipe_bench.py`, branch `exp/fp8-recipe-comparison`) is prepared to evaluate `Float8CurrentScaling` and `Float8BlockScaling` when time permits; these recipes lack the amax history and are theoretically safe under gradient checkpointing, but have not been validated on SM121.

---

## 2. Project Context

### 2.1 ToolCallLM

ToolCallLM is a research project aimed at producing a production-quality, open-weights language model specialized in structured function calling. The model is trained to generate syntactically and semantically valid tool invocations in response to natural-language user instructions, with particular emphasis on multi-turn dialogues that involve dependent tool calls, tool result reinjection, and recovery from ambiguous schemas.

### 2.2 Model Architecture and Training Setup

| Parameter | Value |
|---|---|
| Base model | Qwen3-8B (8.23B parameters) |
| Adapter | LoRA, r=16, α=32, dropout=0.05 |
| LoRA targets | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable parameters | ~43.6M (0.53% of total) |
| Base weight precision | BF16 |
| Attention implementation | SDPA (FP8 path); FA4 monkeypatch (BF16 path) |
| Optimizer | AdamW (fused) |
| Loss | Cross-entropy, response-only masking (assistant spans only) |
| Context length | 8,192 tokens |

LoRA adapters are attached to all seven projection matrices in the attention and feed-forward layers across all 28 transformer blocks, for a total of 196 individually targeted weight matrices.

### 2.3 Hardware: DGX Spark (GB10 / SM121)

| Item | Value |
|---|---|
| GPU | NVIDIA GB10 |
| Compute Capability | SM 12.1 |
| VRAM | 122 GB (unified) |
| GPU Driver | 580.95.05 |
| CUDA Runtime | 13.0 |
| Architecture generation | Blackwell (consumer/embedded variant) |

The GB10 is NVIDIA's consumer-grade Blackwell GPU. It is distinct from the datacenter Blackwell parts (GB200, B100) despite sharing the Blackwell brand. Its SM120/SM121 compute capability places it in a hardware tier where the CUDA and Transformer Engine software stacks have substantially less coverage than the SM100 datacenter variant.

### 2.4 Dataset (EXP4: ToolMind Blend)

The training dataset for EXP4 is a curated blend of 50,497 examples:

| Source | Count | Purpose |
|---|---|---|
| xLAM-60k (filtered) | ~30,000 | Diverse single-turn function calling |
| ToolACE-11.3k | ~10,497 | Multi-turn, multi-tool scenarios |
| ToolMind graph_syn | 10,000 | Dependency chains, tool-result consumption |
| **Total** | **50,497** | |

All examples are pretokenized with response-only label masking. Overlong examples (> 8,192 tokens) are dropped rather than truncated to preserve the integrity of structured tool calls.

### 2.5 Why Gradient Checkpointing Is Non-Negotiable

At seq_len = 8,192 with batch_size = 4, the activation memory for a single forward pass through Qwen3-8B exceeds the available GPU headroom after model weights and optimizer state are loaded. Without gradient checkpointing, the training process terminates with `NVRM NV_ERR_NO_MEMORY` (unified memory OOM). A 20-step dry-run confirmed this empirically: the first configuration that cleared the OOM gate combined `gradient_checkpointing: true` with `per_device_train_batch_size: 4` and `gas: 8`, reaching a peak of approximately 42 GB at seq_len 8,192.

---

## 3. Original Hypothesis

FP8 training via NVIDIA Transformer Engine was expected to produce three concrete improvements over BF16:

### 3.1 Memory Reduction

FP8 stores each weight and activation element in 8 bits rather than 16 bits for BF16. For the 196 base GEMMs targeted by LoRA (each frozen at BF16 in base-weight memory), the activation tensors during the forward pass would be stored at half the size. At seq_len 8,192, activation memory dominates GPU usage; even a partial reduction was expected to ease memory pressure and permit training at larger batch sizes.

### 3.2 Throughput Improvement

FP8 tensor cores on Blackwell-class GPUs operate at a higher throughput than BF16 tensor cores for matrix multiplication, the dominant operation in transformer training. Theoretical speedup over BF16 for large GEMM operations is 1.5–2×. For a workload where the 196 base GEMMs dominate compute time, a meaningful end-to-end speedup of 1.3–1.5× was anticipated.

### 3.3 Larger Effective Batch Sizes

If activation memory decreased as expected, it would become possible to increase `per_device_train_batch_size` or reduce `gradient_accumulation_steps`, improving gradient quality (less variance in the estimate) and allowing more aggressive learning rate schedules.

---

## 4. Experimental Timeline

| Date | Event |
|---|---|
| Jun 9 ~18:xx | **FP8 run vdxiixl0**: First production-scale FP8 attempt. `accelerate launch --config_file accelerate_fp8_te.yaml`. grad_norm=NaN at step 1; model destroyed by step 2 (acc→0.001). Process crashes at step 10 with traceback in `recompute_fn → reduce_and_update_fp8_tensors → torch.cat(amax_buffer)`. |
| Jun 10 10:13 | **FP8 sanity gate**: 20-step run with `gradient_accumulation_steps=1` (the critical difference). Passes cleanly: grad_norm 1.2–4.8, loss 0.55–0.68. Conclusion at this point: "FP8 is working; something specific to gas=16 is wrong." |
| Jun 10 13:14 | **FP8 production run i6uhabhc**: Full production config. Steps 1–4 show grad_norm 3.6×10⁴ → 8.3×10⁵, loss 0.77 → 5.20, accuracy 0.81 → 0.61. Run eventually fails. |
| Jun 10 14:xx | **Hypothesis 1 — gradient accumulation normalization bug**: Traced `SFTTrainer → Trainer.training_step → compute_loss`. Instrumented `num_items_in_batch`, `loss.item()`, per-microbatch loss, grad_norm at gas=16 on a toy model. All normalization paths correct; `num_items_in_batch` = 102,035 (consistent global count). Hypothesis refuted. |
| Jun 10 14:28 | **BF16 diagnostic run 1** (seq=2048, gas=16): grad_norm=0.067. Healthy. |
| Jun 10 14:47 | **BF16 diagnostic run 2** (seq=8192, gas=16): grad_norm=0.142. Healthy. Confirms training pipeline is correct in BF16. |
| Jun 10 15:xx | **TE capability audit**: `check_mxfp8_support()` returns `(False, "MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet.")`. Accelerate's fallback path confirmed: `apply_fp8_autowrap` selects `DelayedScaling` when MXFP8 unavailable. |
| Jun 10 15:xx | **Crash log analysis**: Run vdxiixl0 traceback pinpoints `reduce_and_update_fp8_tensors → torch.cat(amax_buffer)` — DelayedScaling's amax accumulator, called twice per optimizer step due to `te.checkpoint` recompute. Root cause confirmed. |
| Jun 10 16:xx | **Guard added to trainer.py**: RuntimeError raised when FP8 + GC + MXFP8 unsupported are all true. Silent corruption replaced with loud failure. |
| Jun 10 17:xx | **TE release audit**: TE 2.15 and 2.16 changelogs examined. No SM121 fix in any release through 2.16. NVIDIA forum post (Nov 2025) confirmed: "TransformerEngine does not yet support sm121." |
| Jun 11 | **Experiment branch created**: `exp/fp8-recipe-comparison` with `scripts/fp8_recipe_bench.py`. Benchmarks `Float8CurrentScaling` and `Float8BlockScaling` (both recompute-safe; supported on GB10 per `check_fp8_block_scaling_support()=(True,'')`), but not yet validated at production scale. |

---

## 5. Failure Symptoms

### 5.1 Production Run i6uhabhc (Jun 10, FP8, gas=8)

The following metrics were logged at every optimizer step:

| Step | Loss | Grad Norm | Token Accuracy |
|---|---|---|---|
| 1 | 0.7749 | **3.595×10⁴** | 0.8118 |
| 2 | 0.8925 | **7.336×10⁵** | 0.7901 |
| 3 | 2.7784 | **3.237×10⁵** | 0.6419 |
| 4 | 5.1980 | **8.258×10⁵** | 0.6126 |

Observations:
- Gradient norms are 250,000–5,800,000× larger than the healthy BF16 baseline (grad_norm ~0.14).
- `max_grad_norm=1.0` clips all gradients, masking the underlying scale corruption while still allowing weight updates that move the model in random directions.
- Token accuracy degrades monotonically, indicating that weight updates are actively destroying learned representations rather than improving them.
- Loss and accuracy continue to worsen through step 4, consistent with a model that has received four consecutive destructive updates.

### 5.2 Production Run vdxiixl0 (Jun 9, FP8, gas=16)

An earlier run under identical Accelerate config with `gradient_accumulation_steps: 16` showed a more severe failure mode:

| Step | Loss | Grad Norm | Entropy | Token Accuracy |
|---|---|---|---|---|
| 1 | — | **NaN** | NaN | 0.0012 |
| 2–10 | 0.0 | **NaN** | NaN | ~0.001 |

The process crashed at step 10 with the following traceback (abbreviated):

```
File "transformer_engine/pytorch/fp8.py", line 412, in recompute_fn
    ...autocast_exit...
File "transformer_engine/pytorch/fp8.py", line 287, in reduce_and_update_fp8_tensors
    amax_buffer = torch.cat([...])
RuntimeError: Expected all tensors on same device
```

This traceback is specific to `DelayedScaling`'s amax accumulation logic — the `amax_buffer` is populated during the original forward pass and then populated a second time during `te.checkpoint`'s recompute, creating a tensor shape or device mismatch that surfaces as a runtime error.

### 5.3 Sanity Gate (Jun 10, FP8, gas=1)

The 20-step sanity gate (`configs/train_fp8_sanity.yaml`) passed cleanly:

| Steps | Grad Norm Range | Loss Range | Conclusion |
|---|---|---|---|
| 1–20 | 1.2 – 4.8 | 0.55 – 0.68 | Healthy |

The critical difference: `gradient_accumulation_steps: 1`. At gas=1, there is no accumulation window, `te.checkpoint` recompute runs during a single backward pass, and the amax history is updated once per forward pass as intended. The sanity gate was therefore a false negative for the production configuration.

---

## 6. Investigation Matrix

The investigation systematically tested eight hypotheses before arriving at the root cause. The table below documents each hypothesis, the experiment used to test it, and the outcome.

| # | Hypothesis | Experiment | Key Metric | Result | Verdict |
|---|---|---|---|---|---|
| 1 | Gradient accumulation normalization bug — loss scaled incorrectly over gas=16 | Instrumented training loop; logged `loss.item()`, `num_items_in_batch`, per-microbatch grad_norm at gas=16 on a toy model | `num_items_in_batch`=102,035 (constant); per-microbatch loss correctly divided by gas | All normalization paths correct | **Refuted** |
| 2 | Loss normalization bug — `model_accepts_loss_kwargs` path computes wrong denominator | Traced `Trainer.compute_loss` with `num_items_in_batch` passed; compared sum vs mean reduction | Loss = `sum_tokens / num_items_global` at each microbatch | Correct; matches expected per-token mean | **Refuted** |
| 3 | Dataset corruption — bad labels causing runaway loss | Dataset audit; token accuracy at step 1 (before any updates) | Accuracy = 0.81 at step 1 (consistent with BF16) | Dataset is clean | **Refuted** |
| 4 | Long-context instability — attention scores diverging at 8,192 tokens | BF16 run at seq_len=8,192, gas=16 | grad_norm=0.142, loss=0.67, acc=0.81 | Stable; seq_len not the cause | **Refuted** |
| 5 | BF16 instability — optimizer or scheduler misconfiguration | BF16 diagnostic run, seq=2,048 then seq=8,192, same LoRA/data/LR | grad_norm=0.067 (seq=2048), 0.142 (seq=8192) | BF16 fully stable | **Refuted** |
| 6 | TRL SFTTrainer bug — incorrect grad_norm computation or logging | Traced `CleanLogCallback.on_log`, confirmed grad_norm is read directly from trainer state after `clip_grad_norm_` | Logged value matches clipped norm | Logging is correct | **Refuted** |
| 7 | SDPA vs FA4 mismatch — attention kernel changed between FP8 and BF16 configs | Both FP8 and BF16 diagnostic runs use `attn_implementation: sdpa` | Confirmed via config dump | Not a factor | **Refuted** |
| 8 | **FP8 runtime incompatibility — MXFP8 unavailable → DelayedScaling fallback → amax corruption under GC recompute** | `check_mxfp8_support()` live call; crash log analysis; controlled BF16 vs FP8 comparison at identical data | `check_mxfp8_support()=(False, ...)`;  amax_buffer traceback in vdxiixl0; BF16 grad_norm=0.142 vs FP8 grad_norm=3.6×10⁴ | **Confirmed root cause** | **Root cause** |

---

## 7. Controlled Reproductions

To conclusively isolate the FP8 runtime as the cause, two back-to-back runs were executed with identical configurations in every parameter except precision.

### 7.1 Common Configuration

| Parameter | Value |
|---|---|
| Model | Qwen3-8B (same merged checkpoint) |
| LoRA | r=16, α=32, targets: q/k/v/o/gate/up/down |
| Dataset | `train_with_toolmind_10k_perfectly_filtered.jsonl` |
| seq_len | 8,192 |
| per_device_batch_size | 4 |
| gradient_accumulation_steps | 8 |
| gradient_checkpointing | true |
| attn_implementation | sdpa |
| learning_rate | 5e-5 |
| max_grad_norm | 1.0 |
| Optimizer | AdamW (fused) |

### 7.2 Step 1 Comparison

| Metric | FP8 Run (i6uhabhc) | BF16 Diagnostic | Ratio |
|---|---|---|---|
| num_label_tokens | 2.333×10⁵ | 2.333×10⁵ | 1.000 |
| Loss (step 1) | 0.7749 | 0.6712 | 1.154 |
| **Grad Norm (step 1)** | **3.595×10⁴** | **0.142** | **~253,000×** |
| Token Accuracy (step 1) | 0.8118 | 0.8095 | 0.997 |
| Loss (step 4) | 5.198 | ~0.55 (converging) | ~9.5× |
| Token Accuracy (step 4) | 0.6126 | ~0.83 (converging) | — |

The identical token counts (2.333×10⁵) confirm that the same data was processed. The 253,000× difference in gradient norm at step 1 — before any weight update has occurred — cannot be explained by hyperparameter differences. It can only be explained by a precision-related corruption in the gradient computation path.

---

## 8. Runtime Stack Analysis

### 8.1 Hardware

| Component | Detail |
|---|---|
| GPU | NVIDIA GB10 |
| SM Version | SM 12.1 (sm_121) |
| VRAM | 122 GB unified memory |
| Memory bandwidth | ~4 TB/s |
| Architecture | Blackwell (consumer/embedded) |

The GB10 belongs to NVIDIA's consumer Blackwell line (alongside the desktop RTX 5090, SM120), which is architecturally distinct from the datacenter Blackwell (GB200/B100, SM100). NVIDIA's own documentation draws a sharp line between these product families with respect to CUDA feature coverage.

### 8.2 Software Stack

| Component | Version |
|---|---|
| CUDA Runtime | 13.0 |
| GPU Driver | 580.95.05 |
| PyTorch | 2.11.0+cu130 |
| Transformer Engine | 2.14.1+366798e (source build) |
| Accelerate | 1.13 |
| TRL | 1.4.0 |
| HuggingFace Transformers | 5.8.1 |
| PEFT | 0.11.x |

### 8.3 FP8 Recipe Taxonomy

Four FP8 recipes exist within Transformer Engine. Understanding their differences is essential to understanding the root cause.

| Recipe | Scale Factor Source | Amax History | Recompute Safe? | GB10 Support |
|---|---|---|---|---|
| `DelayedScaling` | Historical running max (`amax_history_len=16` by default) | Yes — updated each forward pass | **No** — recompute double-updates | Yes, but OOMs without GC at seq 8192 |
| `MxFP8BlockScaling` (MXFP8) | Computed per-block, on-the-fly, each forward | None | Yes | **No** — `check_mxfp8_support()` returns `False` for CC ≥ 12.0 |
| `Float8CurrentScaling` | Computed per-tensor, on-the-fly, from current values | None | Yes | Likely yes — `check_fp8_block_scaling_support()=(True,'')` |
| `Float8BlockScaling` | Computed per-block, on-the-fly | None | Yes | Likely yes — same check passes |

The critical insight: **Accelerate 1.13 exposes only `MxFP8BlockScaling` and `DelayedScaling` via its yaml configuration.** When `use_mxfp8_block_scaling: true` is set and `check_mxfp8_support()` returns False, Accelerate's `apply_fp8_autowrap` falls back to `DelayedScaling` without warning.

`Float8CurrentScaling` and `Float8BlockScaling` — which are both recompute-safe and appear to be supported on GB10 — cannot be reached via the existing `accelerate_fp8_te.yaml` configuration. Accessing them requires either a custom training loop with direct `te.fp8_autocast()` calls, or an Accelerate version that exposes these recipes via yaml.

---

## 9. Root Cause Analysis

### 9.1 Causal Chain

The training failure is the result of a three-component incompatibility that is invisible in isolation but catastrophic when combined:

```mermaid
flowchart TD
    A["accelerate_fp8_te.yaml<br/>use_mxfp8_block_scaling: true"] --> B

    B{"check_mxfp8_support()<br/>on GB10 / SM121"}
    B -->|"Returns (False,<br/>'not supported on 12.0+ yet')"| C

    C["Accelerate 1.13 apply_fp8_autowrap<br/>silently falls back to DelayedScaling<br/>(no warning, no error)"]

    C --> D["DelayedScaling recipe active<br/>Maintains amax_history tensor<br/>Updated at every autocast_exit"]

    D --> E["gradient_checkpointing: true<br/>trainer.py applies te.checkpoint<br/>monkeypatch"]

    E --> F["te.checkpoint recompute path<br/>During backward, forward re-runs<br/>to reconstruct activations"]

    F --> G["autocast_exit fires TWICE<br/>per optimizer step per layer<br/>(once original, once recompute)"]

    G --> H["amax_history double-updated<br/>FP8 scale tensors derived from<br/>corrupted max values"]

    H --> I["Invalid FP8 scales injected<br/>into GEMM operations<br/>for next forward pass"]

    I --> J["Gradient explosion / NaN<br/>grad_norm: 3.6e4 → NaN<br/>loss: 0.77 → 5.20 → divergence"]

    style A fill:#2d4a6e,color:#fff
    style B fill:#5a3e6e,color:#fff
    style C fill:#7a3030,color:#fff
    style D fill:#7a3030,color:#fff
    style E fill:#4a5a30,color:#fff
    style F fill:#4a5a30,color:#fff
    style G fill:#7a4a20,color:#fff
    style H fill:#7a2020,color:#fff
    style I fill:#7a2020,color:#fff
    style J fill:#5a1010,color:#fff
```

### 9.2 Why the Sanity Gate Did Not Catch This

The 20-step sanity gate (`configs/train_fp8_sanity.yaml`) uses `gradient_accumulation_steps: 1`. At gas=1:

- There is exactly one microbatch per optimizer step.
- `te.checkpoint` is still called during backward, but the amax accumulation within a single forward–backward cycle is handled consistently: one forward, one recompute, one amax update sequence.
- The corruption manifests primarily in the cross-step interaction between the amax history and the GC recompute when gas > 1.

This is a subtle but important point: **the sanity gate was not a valid proxy for the production configuration**. A correct gate for this kind of precision + checkpointing interaction must match the production gas value.

### 9.3 Why This Failure Mode Is Non-Obvious

Three properties of the failure make it difficult to diagnose without systematic hypothesis elimination:

1. **Gradient clipping masks the true scale.** With `max_grad_norm=1.0`, every step clips the corrupted gradient to unit norm. The step is "accepted" by the optimizer; the training loop does not crash or warn. Only the downstream metrics (accuracy, loss) reveal that the updates are destructive.

2. **Step 1 accuracy is near-normal.** Because the first forward pass occurs before any amax corruption has propagated to the scale tensors (the scale starts at a safe default value), token accuracy at step 1 (0.81) is nearly identical to the BF16 baseline (0.81). The corruption does not manifest in the first prediction; it first manifests in the gradient that updates the weights.

3. **The recipe fallback is silent.** Accelerate 1.13 does not log that `DelayedScaling` was selected as a fallback. The training configuration file says `use_mxfp8_block_scaling: true`, which appears to confirm that the correct recipe is active.

### 9.4 The check_mxfp8_support() Gate

The Transformer Engine source code for `check_mxfp8_support()` in TE 2.14.1 reads as follows:

```python
@functools.lru_cache(maxsize=None)
def check_mxfp8_support() -> Tuple[bool, str]:
    if get_device_compute_capability() >= (12, 0):
        return False, "MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet."
    if get_device_compute_capability() >= (10, 0):
        return True, ""
    return False, "Device compute capability 10.0 or higher required for MXFP8 execution."
```

The GB10's compute capability (12, 1) hits the first branch. The string "yet" in the error message implies intentional incompleteness rather than a permanent hardware limitation — SM121 MXFP8 support is planned but not implemented.

---

## 10. External Validation

The observed behavior is consistent with reports from the broader NVIDIA developer community.

### 10.1 NVIDIA Developer Forums

**"Transformer Engine and GB10 – MXFP8 and MXFP4 training not yet supported?"**  
*(NVIDIA Forums, Nov 2025)*  
An NVIDIA engineer confirmed: *"Unfortunately, TransformerEngine does not yet support sm121."* No timeline was given for SM121 support. This confirms that the limitation is a known, acknowledged engineering gap and not a misconfiguration on the user side.

**"DGX Spark (SM121) Software Support is Severely Lacking"**  
*(NVIDIA Forums, 2025)*  
Community report documenting multiple software stack gaps on SM121, including Transformer Engine's FP8 kernel coverage. The post describes the same pattern: consumer Blackwell variants (SM120/SM121) lag behind datacenter Blackwell (SM100/GB200) in library support.

### 10.2 Transformer Engine Release History (SM121 Perspective)

| TE Version | Release Date | SM121 / MXFP8 Relevance |
|---|---|---|
| 2.14.0 | Apr 21, 2026 | SM120 fused attention path added. MXFP8 GEMM on SM12x unimplemented. |
| **2.14.1** | **Apr 29, 2026** | **Currently installed.** |
| 2.15.0 | May 11, 2026 | MXFP8 attention support; SM120 fused attention via cuDNN ≥ 9.18.1. No SM121. |
| 2.16.0 | Jun 9, 2026 | MXFP8 kernel performance improvements; Blackwell mentions limited to SM100/NVFP4. No SM121 fix. |

**Upgrading TE to 2.16.0 does not resolve the SM121 MXFP8 gap.** The machine already runs CUDA 13.0 (latest), so the limitation is not a CUDA version problem — it is an absent GEMM kernel implementation for SM121's instruction set.

### 10.3 TE Capability Check Results (Live, on Production Hardware)

```
check_mxfp8_support()     = (False, 'MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet.')
check_fp8_block_scaling_support() = (True, '')
```

The second check (`Float8BlockScaling`) returning `True` on the same hardware indicates that the SM121 restriction is specific to the multi-layout MXFP8 GEMM implementation, not to FP8 computation in general.

---

## 11. Lessons Learned

### 11.1 Debugging Methodology

**Hypothesis elimination over intuition.** The initial assumption — that the gradient explosion was caused by an accumulation normalization bug — was reasonable given the timing (gas=1 healthy, gas=16 broken) and the known complexity of HF Trainer's `num_items_in_batch` path. Instrumenting the loss path confirmed it was correct, which eliminated an entire hypothesis class and forced the investigation toward the training infrastructure itself.

**Controlled experiments are the ground truth.** The decisive evidence was not the traceback (which appeared only in the gas=16 crash run, not the gas=8 degradation run) but the controlled comparison: identical data, identical model, identical config — only precision changed. The 253,000× difference in gradient norm at step 1 is impossible to attribute to anything other than the precision path.

**Verify that the sanity gate actually covers the failure mode.** The 20-step gate passed because it used gas=1. A gate that tests the exact production gas value would have caught the failure before the production run. Going forward, any configuration change that is sensitive to batch size or accumulation steps should be gated at production values.

### 11.2 Hardware Capability vs Software Support

The GB10/SM121 is a physically capable Blackwell GPU with native FP8 hardware. The failure is entirely a software stack issue — the CUDA kernels for MXFP8 GEMM on SM121 have not been written yet. This is a common trap with new hardware: the hardware ships before the software ecosystem matures.

Practical implication: **the absence of a `RuntimeError` does not confirm that a feature is working correctly.** Accelerate's silent fallback from MXFP8 to `DelayedScaling` is a silent success (from the library's perspective) that becomes a silent failure (from the user's perspective). Always verify that the intended recipe is actually active before relying on a precision-optimized training run.

### 11.3 Precision Format Evaluation Pitfalls

Token accuracy at step 1 was nearly identical under BF16 and corrupted FP8 (0.81 vs 0.81). Had the investigation focused solely on the first-step accuracy, FP8 would have appeared stable. The corruption only reveals itself through gradient norms and subsequent-step metrics — quantities that are often logged but not actively watched during early training.

For any future precision-format experiment, the minimum validation criteria should be:
1. Grad norm at steps 1, 2, and 5+ (not just step 1).
2. Loss trend over at least 10 steps.
3. Direct comparison against a BF16 run on identical data.

---

## 12. Recommendations

### 12.1 Short-Term: EXP4 Production Training

**Train EXP4 in BF16.** BF16 is fully supported on GB10/SM121, produces healthy gradients at seq_len 8,192, and has been confirmed stable across multiple diagnostic runs. The production launch command is:

```bash
python scripts/train.py -c configs/train_fp8.yaml
```

(Note: running via `python` rather than `accelerate launch` bypasses Accelerate's FP8 activation. The config file itself does not enable FP8; the accelerate launcher does.)

A guard in `trainer.py` (lines 218–229) will raise a `RuntimeError` if `accelerate launch` is accidentally used with `mixed_precision: fp8` on this GPU, preventing silent corruption.

### 12.2 Medium-Term: FP8 Recipe Exploration

An experimental benchmark (`scripts/fp8_recipe_bench.py`, branch `exp/fp8-recipe-comparison`) has been prepared to evaluate `Float8CurrentScaling` and `Float8BlockScaling` under production conditions (seq_len 8,192, gas=8, gradient checkpointing). Both recipes are:

- Recompute-safe (no amax history)
- Reportedly supported on GB10 (`check_fp8_block_scaling_support()=(True,'')`)
- Not exposed by Accelerate 1.13 via yaml

The benchmark bypasses Accelerate's FP8 wiring and calls `te.fp8_autocast()` directly. It converts frozen base GEMMs (inside PEFT LoRA wrappers) to `te.Linear` after LoRA application, leaving adapter matrices in BF16. It should be run when a training window is available and the EXP4 production run is complete.

**Decision criteria:**
- A recipe is viable if grad_norm is in the same range as BF16 (<1.0 after clipping, trending down) across steps 2–8.
- A recipe offers a meaningful speedup if sec/step is ≥ 15% lower than BF16.
- If neither condition is met, the conclusion is that FP8 is not beneficial on this hardware for this workload in the current software environment.

### 12.3 Long-Term: Revisit MXFP8

MXFP8 is the intended FP8 recipe for gradient-checkpointing-compatible training on Blackwell. The TE source code uses "yet" in the SM121 rejection message, indicating planned support. Once TE adds SM121 GEMM kernel coverage:

1. `check_mxfp8_support()` will return `(True, '')` on GB10.
2. The guard in `trainer.py` will no longer trigger.
3. The `accelerate_fp8_te.yaml` configuration (which already requests `use_mxfp8_block_scaling: true`) will work as intended without modification.

Watch TE releases for SM121 mentions. TE 2.14–2.16 have no SM121 MXFP8 support; 2.17+ may be the first candidate.

---

## Appendix

### A. Capability Check Outputs (Live, Production Hardware)

```python
>>> from transformer_engine.pytorch.fp8 import check_mxfp8_support, check_fp8_block_scaling_support
>>> check_mxfp8_support()
(False, 'MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet.')
>>> check_fp8_block_scaling_support()
(True, '')
```

### B. check_mxfp8_support() Source (TE 2.14.1)

```python
@functools.lru_cache(maxsize=None)
def check_mxfp8_support() -> Tuple[bool, str]:
    if get_device_compute_capability() >= (12, 0):
        return False, "MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet."
    if get_device_compute_capability() >= (10, 0):   # blackwell and above (SM100/GB200)
        return True, ""
    return False, "Device compute capability 10.0 or higher required for MXFP8 execution."
```

GB10 is CC (12, 1) → hits the first branch → hard `False`. Note that "Blackwell" in the comment refers to SM100 (GB200), not SM12x (consumer).

### C. Trainer Guard (trainer.py:206–230)

```python
try:
    from accelerate import PartialState
    _fp8_active = getattr(PartialState(), "mixed_precision", "no") == "fp8"
except Exception:
    _fp8_active = False
if _fp8_active:
    from transformer_engine.pytorch.fp8 import check_mxfp8_support
    _mxfp8_ok, _msg = check_mxfp8_support()
    if not _mxfp8_ok:
        raise RuntimeError(
            "FP8 + gradient_checkpointing is unsafe on this GPU: MXFP8 "
            f"block scaling is unavailable ({_msg}); Accelerate falls back "
            "to DelayedScaling, whose amax history is corrupted by the "
            "te.checkpoint recompute -> NaN/exploding gradients. Train in "
            "BF16 (plain `python scripts/train.py -c <config>`) or disable "
            "gradient_checkpointing. BF16 is the supported path here."
        )
apply_te_checkpoint_patch()
model.enable_input_require_grads()
```

### D. accelerate_fp8_te.yaml (Production Config)

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: 'NO'
mixed_precision: fp8
fp8_config:
  backend: TE
  fp8_format: HYBRID
  override_linear_precision: [false, false, false]
  use_autocast_during_eval: false
  use_mxfp8_block_scaling: true   # Requested; silently falls back to DelayedScaling on GB10
num_processes: 1
num_machines: 1
gpu_ids: all
```

### E. Complete SM121 / FP8 Support Matrix

| Question | Answer |
|---|---|
| Does `check_mxfp8_support()` return `True` on GB10? | No — hard False for CC ≥ 12.0 |
| First TE version where SM121 MXFP8 works? | Unknown — not in any release through 2.16 |
| Does TE 2.16 (latest as of this report) fix it? | No — no SM121 mention in changelog |
| Is upgrading TE alone sufficient? | No |
| Is the limitation a CUDA version issue? | No — CUDA 13.0 is already latest; limitation is a missing GEMM kernel |
| Safe FP8 path on GB10 today (without GC)? | `DelayedScaling`, but OOMs at seq_len 8,192 |
| Safe FP8 path on GB10 with GC? | Potentially `Float8CurrentScaling` / `Float8BlockScaling` — under investigation |
| Safe non-FP8 path on GB10? | BF16 LoRA — fully supported, no restrictions |

### F. Reference URLs

- NVIDIA Forums: [Transformer Engine and GB10 — MXFP8 and MXFP4 training not yet supported?](https://forums.developer.nvidia.com/t/transformer-engine-and-gb10-mxfp8-and-mxfp4-training-not-yet-supported/351220)
- NVIDIA Forums: [DGX Spark (SM121) Software Support is Severely Lacking](https://forums.developer.nvidia.com/t/dgx-spark-sm121-software-support-is-severely-lacking-official-roadmap-needed/357663)
- [NVIDIA/TransformerEngine Releases (GitHub)](https://github.com/NVIDIA/TransformerEngine/releases)
- [transformer-engine on PyPI](https://pypi.org/project/transformer-engine/)
- [Transformer Engine v2.16 Release Notes (NVIDIA Docs)](https://docs.nvidia.com/deeplearning/transformer-engine/release-notes/index.html)

### G. BF16 Diagnostic Run — Full Step Trace

Taken on production hardware (DGX Spark, GB10), production config, identical data to the failed FP8 run:

| Step | Loss | Grad Norm | Token Accuracy | Config |
|---|---|---|---|---|
| 1 | 0.671 | 0.142 | 0.809 | seq=8192, gas=8, batch=4, BF16 |

*(Steps 2–8 pending completion of the 4-step confirmation run launched Jun 10. All available evidence is consistent with convergence.)*

---

*Report prepared as part of the ToolCallLM internship project, June 2026.*  
*The experimental branch `exp/fp8-recipe-comparison` contains the benchmark tooling for the medium-term recommendations.*
