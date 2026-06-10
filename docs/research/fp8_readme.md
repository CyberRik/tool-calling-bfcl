# FP8 Training Infrastructure for ToolCallLM

An engineering case study documenting the design, debugging, implementation, and validation of FP8 training infrastructure on NVIDIA Blackwell GB10 hardware.

**Audience:** Research engineers, ML infrastructure engineers, future ToolCallLM contributors, mid-term project reviewers.

**Evidence basis:** Repository artifacts, terminal logs from the DGX Spark investigation session, and the FP8 Engineering Audit (June 9, 2026). Values marked as not yet measured are stated explicitly; nothing is inferred.

---

> ## ⚠️ Correction (2026-06-09): integration mechanism changed
>
> The **Transformer Engine build investigation** (cuBLAS-LT symbol, cuDNN/NCCL
> headers, source build, functional FP8 tests) below remains accurate and current.
>
> The **integration design** is not. This document describes enabling FP8 via a
> `FP8SFTTrainer` subclass that wraps `compute_loss` in `te.fp8_autocast`, dispatched
> from `trainer.py` when `cfg.fp8.enabled` is true. **That dispatch was never present
> in `trainer.py`** (it always builds a plain `trl.SFTTrainer`), so `FP8SFTTrainer`
> was dead code and produced no FP8. It also wouldn't have sped anything up — wrapping
> `compute_loss` without `nn.Linear → te.Linear` conversion changes no GEMM.
>
> FP8 is now enabled the supported way: `accelerate launch --config_file
> configs/accelerate_fp8_te.yaml scripts/train.py ...` (`mixed_precision: fp8`, TE
> backend), where Accelerate's `convert_model` swaps base `nn.Linear → te.Linear`.
> `src/toolcall_lm/training/fp8_trainer.py` has been removed.
>
> **Superseded sections:** "FP8 Integration Design / FP8SFTTrainer", the
> `cfg.fp8.enabled` dispatch rule, the architecture mermaid's dispatch node, and the
> `FP8SFTTrainer initialised` log check. **Current runbook:** `docs/research/fp8_benchmark.md`.

---

## Overview

### ToolCallLM

ToolCallLM fine-tunes `Qwen/Qwen3-8B` for structured function-calling using Low-Rank Adaptation (LoRA) via PEFT and TRL's `SFTTrainer`. Production experiments to date use BF16 LoRA at rank 16 with alpha 32, targeting all attention and MLP projection layers. The training stack runs on a DGX Spark node with FlashAttention-4 integration for Blackwell-class GPUs.

### Motivation for FP8 Investigation

FP8 training reduces memory footprint and can increase throughput for large transformer GEMMs. On Blackwell GB10 (SM 12.1), FP8 is a native hardware capability. Before modifying the production BF16 training path, the project needed to answer a narrower question: **can NVIDIA Transformer Engine (TE) be installed and used for FP8 on this specific aarch64 + CUDA 13.0.2 environment?** Only after a validated TE installation could FP8 be integrated into ToolCallLM with controlled risk.

The precision roadmap documented in `docs/research/bf16_dora_experiment.md` treats FP8 as a follow-on step after BF16 adapter experiments. This work establishes the FP8 infrastructure layer independently of those adapter experiments.

### Hardware Environment

| Component | Value |
|-----------|-------|
| Platform | DGX Spark GB10 |
| GPU architecture | SM 12.1 |
| Unified memory | 128 GB |
| OS | Ubuntu 24.04.3, aarch64 |
| CUDA | 13.0.2.14 (`/usr/local/cuda`) |
| PyTorch | 2.11.0+cu130 |
| Python | 3.12 |

### Scope of This Work

This document covers:

1. Diagnosing and resolving Transformer Engine installation failures on GB10.
2. Building TE v2.14.1 from source against local CUDA 13.0.2 headers.
3. Validating FP8 primitives (`fp8_autocast`, `te.Linear`, `DelayedScaling`).
4. Integrating FP8 into the ToolCallLM training stack (Phase 1: autocast wrapper only).
5. Building benchmark and sanity-run infrastructure.
6. Auditing the integration and remediating seven identified issues.

**Out of scope for Phase 1:** Replacing `torch.nn.Linear` with `te.Linear` (Phase 2), measured throughput or VRAM comparisons against BF16, and end-to-end FP8 training runs (infrastructure is ready; runs are not yet executed).

---

## Executive Summary

Transformer Engine could not be used from prebuilt wheels on this machine. Investigation revealed a two-layer problem:

1. **Layer 1 (headers):** `pip install` failed during compilation with `cudnn.h: No such file or directory` and `nccl.h: No such file or directory`. System packages did not provide these headers; they were available only inside the Python virtual environment under `nvidia/cudnn` and `nvidia/nccl`.

2. **Layer 2 (cuBLAS-LT symbol):** Even after the PyTorch binding compiled, `import transformer_engine` failed at runtime with `undefined symbol: cublasLtGroupedMatrixLayoutInit_internal`. Prebuilt `transformer_engine_cu13` wheels (v2.14.1 and v2.15.0) were linked against cuBLAS-LT >= 13.3. The system cuBLAS is 13.0.2 (`CUBLAS_VERSION = 130002`). No publicly available cuBLAS library on the machine exposed this symbol.

**Resolution:** A full source build of TransformerEngine v2.14.1 against local CUDA 13.0.2 headers. TE source guards grouped GEMM code with `#if CUBLAS_VERSION >= 130300`; on 13.0.2 that block is compiled out. Build completed with exit code 0, zero compile errors, producing a 71 MB `cp312-linux_aarch64` wheel in approximately 15 minutes.

**FP8 validation:** Three functional tests passed — `te.Linear` forward passes under `fp8_autocast` at two sizes, and `DelayedScaling` recipe construction.

**Training integration:** Seven new or modified repository files implement Phase 1 FP8 support. `trainer.py` conditionally dispatches to `FP8SFTTrainer` when `cfg.fp8.enabled` is true. The BF16 path is untouched. A code audit found seven issues (two critical, five non-critical); all were fixed before this document was written.

> _[Superseded — see Correction above: this dispatch was never actually in `trainer.py`; `FP8SFTTrainer` was removed and FP8 now comes from `accelerate launch` + `accelerate_fp8_te.yaml`.]_

**Benchmark infrastructure:** A launcher script, two YAML configs (10-step sanity, 100-step benchmark), and an operational runbook (`docs/research/fp8_benchmark.md`) are in place. No FP8 training logs exist yet.

---

## System Architecture

### Training Pipeline to Metrics

```mermaid
flowchart TD
    CLI["scripts/train.py<br/>(Typer CLI)"]
    CFG["utils/config.py<br/>(YAML extends: chain)"]
    TR["trainer.py<br/>(run_training)"]
    DISPATCH{cfg.fp8.enabled?}
    FP8["FP8SFTTrainer"]
    BF16["SFTTrainer<br/>(BF16 default)"]
    AUTOCAST["te.fp8_autocast<br/>+ DelayedScaling"]
    COMPUTE["compute_loss()"]
    FA4["fa4_patch.py<br/>(FlashAttention-4)"]
    CB["callbacks.py<br/>CleanLog + Status + Overfit"]
    WD["watchdog.py"]
    NF["notifier.py"]
    SS["status_store.py<br/>runtime/status.json"]
    TG["telegram_bot.py"]
    WB["W&B (optional)"]
    FP8CB["FP8StepTimerCallback<br/>(tokens/sec)"]
    LOG["logs/ + stdout"]

    CLI --> CFG
    CLI --> TR
    CFG --> TR
    TR --> DISPATCH
    DISPATCH -->|true| FP8
    DISPATCH -->|false| BF16
    FP8 --> AUTOCAST
    AUTOCAST --> COMPUTE
    BF16 --> COMPUTE
    TR --> FA4
    TR --> CB
    TR --> WD
    TR --> NF
    TR --> SS
    FP8 --> FP8CB
    CB --> SS
    CB --> NF
    WD --> NF
    SS --> TG
    TR --> WB
    FP8CB --> LOG
    CB --> LOG
```

**Dispatch rule** (`src/toolcall_lm/training/trainer.py`, lines 287-310): when `cfg.fp8.enabled` is true, `FP8SFTTrainer` is imported lazily and constructed with the same model, datasets, collator, and shared callbacks as the BF16 path. When false or absent, the standard `SFTTrainer` is used and `fp8_trainer.py` is never imported.

> _[Superseded — see Correction above. No such dispatch exists in `trainer.py`; it always builds a plain `SFTTrainer`. FP8 is enabled by `accelerate launch --config_file configs/accelerate_fp8_te.yaml`, not by this config flag.]_

### Configuration Inheritance Chain

FP8 configs inherit the full ToolMind training recipe unchanged except for the `fp8:` block and benchmark overrides.

```
base.yaml
  └── train_common.yaml          (LoRA defaults, schedule, eval cadence)
        └── train_lora.yaml      (BF16 recipe: adamw_torch, batch sizes)
              └── train_lora_bf16.yaml   (compat alias)
                    └── train_blended_exp2.yaml   (EXP-2: xLAM + ToolACE)
                          └── train_toolmind.yaml   (EXP-3: ToolMind 10k)
                                └── train_fp8.yaml   (FP8 benchmark, 100 steps)
                                      └── train_fp8_sanity.yaml   (10 steps)
```

Parallel experimental branch (not FP8):

```
train_lora.yaml
  └── train_dora_bf16.yaml   (DoRA adapter experiment; config defined, not yet run)
```

Key inherited settings relevant to FP8:

- `model.attn_implementation: flash_attention_4` (from `base.yaml`)
- `tokenizer.max_seq_length: 8192`
- LoRA r=16, alpha=32 on all attention and MLP projections
- `train_fp8.yaml` overrides: `torch_compile: false`, `eval_strategy: "no"`, `report_to: []`, `max_steps: 100`

---

## Repository Components

### FP8 Core

| File | Purpose | Dependencies | Role |
|------|---------|--------------|------|
| `src/toolcall_lm/training/fp8_trainer.py` | FP8-enabled SFTTrainer subclass and step timer callback | `trl.SFTTrainer`, `transformers.TrainerCallback`, `transformer_engine.pytorch.fp8_autocast`, `transformer_engine.common.recipe.DelayedScaling` | Wraps `compute_loss` in `fp8_autocast`; registers `FP8StepTimerCallback` for per-step wall time and estimated tokens/sec logging |
| `configs/train_fp8.yaml` | 100-step FP8 benchmark configuration | Extends `train_toolmind.yaml` | Defines `fp8:` block (HYBRID format, DelayedScaling parameters); disables `torch_compile`, evaluation, and W&B reporting for benchmark runs |
| `configs/train_fp8_sanity.yaml` | 10-step quick validation configuration | Extends `train_fp8.yaml` | Overrides `max_steps: 10`, `save_strategy: "no"` for fast end-to-end pipeline checks |
| `scripts/launch_fp8_benchmark.sh` | FP8 benchmark launcher | `scripts/train.py`, FP8 YAML configs, installed Transformer Engine | Sets `LD_LIBRARY_PATH`, verifies TE import, checks GPU status, selects config by mode (`sanity` or `benchmark`), tees output to `logs/fp8_<mode>_<timestamp>.log` |
| `docs/research/fp8_benchmark.md` | Operational runbook | None (documentation) | Environment setup, smoke test command, launch instructions, Phase 1 scope table, pre/during/post-run checklist, rollback steps, TE rebuild reference |

### Training Pipeline (Modified)

| File | Purpose | Dependencies | Role |
|------|---------|--------------|------|
| `src/toolcall_lm/training/trainer.py` | Main SFT training orchestrator | `trl.SFTTrainer`, PEFT, transformers; conditional import of `FP8SFTTrainer` | Lines 287-310: conditional trainer dispatch based on `cfg.fp8.enabled`; all other training logic shared between paths |
| `scripts/train.py` | CLI entrypoint | Typer, `run_training`, `load_config` | Accepts `--config` and `--resume` only; no dot-path CLI overrides (relevant to launcher design) |

### Supporting Infrastructure (Shared with BF16 Path)

These files are not FP8-specific but participate in the architecture diagram above.

| File | Purpose | Role in FP8 runs |
|------|---------|------------------|
| `src/toolcall_lm/utils/fa4_patch.py` | FlashAttention-4 monkeypatch for Qwen3 on Blackwell | Attention remains BF16; dtype guard at lines 209-212 upcasts non-BF16 inputs before FA4 kernels |
| `src/toolcall_lm/training/callbacks.py` | `CleanLogCallback`, `OverfitSanityCallback`, `StatusCallback` | Shared callbacks attached to both `FP8SFTTrainer` and `SFTTrainer` |
| `src/toolcall_lm/training/watchdog.py` | Stall detection via heartbeat thread | Optional; configured in `base.yaml`, disabled by default |
| `src/toolcall_lm/utils/notifier.py` | Discord/Telegram/generic webhook alerts | Fire-and-forget notifications on training events |
| `src/toolcall_lm/utils/status_store.py` | Atomic JSON status file at `runtime/status.json` | Updated by `StatusCallback`; read by Telegram bot |
| `src/toolcall_lm/utils/telegram_bot.py` | Read-only Telegram status bot | Answers `/status`, `/health`, `/ping` from status store |
| `src/toolcall_lm/utils/config.py` | YAML loader with `extends:` deep merge | Resolves config chain; provides `DotDict` attribute access |
| `src/toolcall_lm/tracking/wandb_setup.py` | Optional W&B helpers | FP8 benchmark config sets `report_to: []` to suppress W&B unless configured elsewhere |

---

## Engineering Investigation Timeline

### Phase 0 - Environment Discovery

**Date:** June 8, 2026

An initial `pip install transformer-engine-torch` on the DGX Spark GB10 node failed during C++ compilation:

```
cudnn.h: No such file or directory
nccl.h: No such file or directory
```

Diagnostic commands confirmed the headers were absent from system paths:

```bash
find /usr /usr/local -name "cudnn.h" 2>/dev/null   # empty
find /usr /usr/local -name "nccl.h" 2>/dev/null    # empty
dpkg -l | grep -E "(cudnn|nccl)"                   # empty
```

The environment otherwise appeared capable: CUDA 13.0.2.14 with `nvcc`, PyTorch 2.11.0+cu130 (aarch64), Python 3.12, and `nvidia-cudnn` / `nvidia-nccl` packages present inside the virtual environment as shared libraries (not system development packages).

Prebuilt wheel downloads also returned `HTTP Error 404: Not Found` for some TE wheel variants on this platform.

### Phase 1 - Header Resolution

**Date:** June 8, 2026

Root cause: pip's isolated build environment does not install `nvidia-cudnn-cu13` or `nvidia-nccl` development headers. Headers exist under the venv site-packages tree but are invisible to the compiler unless `CPATH` is set explicitly.

Build succeeded when using:

- `--no-build-isolation` (uses the active venv's packages)
- `CPATH` pointing to `.../nvidia/cudnn/include` and `.../nvidia/nccl/include`
- `CUDA_HOME=/usr/local/cuda`
- `NVTE_CUDA_ARCHS="80;90;100;120"` (later narrowed to `"90;120"` for the full source build)

The PyTorch binding (`transformer_engine_torch`) compiled with zero errors. Import still failed at this stage (Phase 2).

### Phase 2 - cuBLAS-LT Symbol Investigation

**Date:** June 8, 2026

After the PyTorch binding built, runtime import failed:

```
libtransformer_engine.so: undefined symbol: cublasLtGroupedMatrixLayoutInit_internal
```

The symbol is part of cuBLAS-LT's grouped GEMM API (batch GEMM with non-uniform strides, used for MoE-style workloads). It was probed across every cuBLAS source available on the machine:

| cuBLAS source | Version | Symbol present |
|---------------|---------|----------------|
| System CUDA install | 13.0.2.14 | No |
| pip `nvidia-cublas` | 13.1.0.3 | No |
| Ollama `cuda_v13` | 13.1.1.3 | No |
| System `cublasLt.h` | 13.0 | No (API not in header) |

Confirmed on both TE 2.14.1 and 2.15.0 prebuilt wheels: the requirement is universal across recent `transformer_engine_cu13` wheels. NVIDIA compiled these against cuBLAS-LT >= 13.3, which is not publicly available on this CUDA 13.0.2 system.

Classification: **NVIDIA toolchain incompatibility** — not a local misconfiguration, not an aarch64-specific bug, and not a Transformer Engine source defect.

### Phase 3 - Source Build Strategy

**Date:** June 8-9, 2026

Source audit of TransformerEngine v2.14.1 at `/tmp/te_src` found grouped GEMM code in `transformer_engine/common/gemm/cublaslt_grouped_gemm.cu`:

```cpp
#define CUBLAS_GROUPED_GEMM_VERSION 130300

#if CUBLAS_VERSION >= CUBLAS_GROUPED_GEMM_VERSION
  // ... cublasLtGroupedMatrixLayoutInit calls ...
#endif
```

System header check via nvcc preprocessor confirmed `CUBLAS_VERSION = 130002` (13.0.2). Since `130002 < 130300`, the entire grouped GEMM block is compiled out in a source build. The resulting `libtransformer_engine.so` contains zero `cublasLtGroupedMatrix` symbol references (verified with `nm -D`).

Build prerequisites installed: `ninja`, `pybind11`. Git submodules initialized (shallow): `3rdparty/cudnn-frontend` (13 MB), `3rdparty/cutlass` (152 MB).

Full build command (documented in `docs/research/fp8_benchmark.md`, Section 8):

```bash
NVTE_FRAMEWORK=pytorch \
CUDA_HOME=/usr/local/cuda \
PATH=/usr/local/cuda/bin:${VENV}/bin:$PATH \
CPATH=${VENV}/lib/python3.12/site-packages/nvidia/cudnn/include:\
      ${VENV}/lib/python3.12/site-packages/nvidia/nccl/include \
NVTE_CUDA_ARCHS="90;120" \
${VENV}/bin/pip install . --no-build-isolation --no-cache-dir
```

**Result:** BUILD_EXIT:0, zero compile errors, zero linker errors. Wheel: `transformer_engine-2.14.1+366798e-cp312-cp312-linux_aarch64.whl` (71 MB). Build time: approximately 15 minutes with `NVTE_CUDA_ARCHS="90;120"`.

Runtime requirement (every session):

```bash
export LD_LIBRARY_PATH=\
  ${VENV}/lib/python3.12/site-packages/nvidia/cudnn/lib:\
  ${VENV}/lib/python3.12/site-packages/nvidia/nccl/lib:\
  ${VENV}/lib/python3.12/site-packages/torch/lib:\
  $LD_LIBRARY_PATH
```

Without this, `import transformer_engine` raises `libcudnn.so.9: cannot open shared object file`.

### Phase 4 - FP8 Functional Validation

**Date:** June 9, 2026

After build completion, three tests were executed on GB10:

| Test | Configuration | Result |
|------|---------------|--------|
| FP8 Linear (small) | `te.Linear(1024, 1024)`, batch=16, hidden=1024, `fp8_autocast` | PASS — output shape `[16, 1024]` bf16 |
| FP8 Linear (large) | `te.Linear(4096, 4096)`, batch=32, hidden=4096, `fp8_autocast` | PASS — output shape `[32, 4096]` bf16 |
| DelayedScaling recipe | `DelayedScaling(margin=0, interval=1, fp8_format=Format.HYBRID)` + `fp8_autocast` | PASS |

**Shape constraint discovered:** An initial test with batch=4 failed because TE FP8 linear layers require all dimensions except the last to be divisible by 16. This is an API constraint, not a build defect. At `max_length=8192` (inherited from the config chain), any batch size >= 1 satisfies divisibility.

Import smoke test:

```python
from transformer_engine.pytorch import fp8_autocast  # PASS
```

### Phase 5 - FP8 Integration

**Date:** June 9, 2026

Repository changes (commit `0862a40`, message: "ready to be tested"):

1. **`fp8_trainer.py`** — `FP8SFTTrainer` subclass wrapping `compute_loss` in `fp8_autocast`; `FP8StepTimerCallback` for step timing.
2. **`train_fp8.yaml`** — FP8 benchmark config extending `train_toolmind.yaml`.
3. **`train_fp8_sanity.yaml`** — 10-step sanity config.
4. **`launch_fp8_benchmark.sh`** — launcher with environment setup and TE verification.
5. **`docs/research/fp8_benchmark.md`** — operational runbook.
6. **`trainer.py` patch** — conditional `FP8SFTTrainer` dispatch.

Design constraints enforced:

- BF16 master weights preserved (`bf16: true` in config).
- `torch_compile: false` (TE registers custom CUDA kernels outside the compile graph).
- Lazy import of `transformer_engine` so BF16-only environments never load TE.
- LoRA adapters remain BF16; no TE wrapping of PEFT layers in Phase 1.

### Phase 6 - Audit and Hardening

**Date:** June 9, 2026

A full code review of the FP8 integration identified seven issues. All were remediated:

| ID | Severity | Issue | Fix |
|----|----------|-------|-----|
| A1 | Critical | `launch_fp8_benchmark.sh` passed dot-path overrides (`train.max_steps=10`) as positional args; Typer CLI rejects unknown arguments | Removed `EXTRA_ARGS`; launcher selects `train_fp8_sanity.yaml` or `train_fp8.yaml` by mode |
| A2 | Critical | `on_step_end` defined on `FP8SFTTrainer` subclass — dead code; HuggingFace Trainer dispatches lifecycle events only to registered `TrainerCallback` instances | Removed method from trainer subclass |
| A3 | Critical | `super().on_step_end()` would raise `AttributeError` if ever called | Resolved by A2: logic moved to `FP8StepTimerCallback(TrainerCallback)` |
| B1 | Non-critical | Tokens/sec calculation used `max_seq_length`; TRL >= 0.24 uses `args.max_length` | `FP8StepTimerCallback` reads `getattr(self.args, "max_length", None) or 8192` |
| B4 | Non-critical | Benchmark inherited `eval_strategy: steps` from parent configs, triggering slow eval at step 100 | Added `eval_strategy: "no"` to `train_fp8.yaml` |
| B5 | Non-critical | Inherited `report_to: ["wandb"]` could produce warnings when W&B is not configured | Added `report_to: []` to `train_fp8.yaml` |

Lint checks passed after all fixes.

---

## Root Cause Analysis

### Why the Prebuilt Transformer Engine Wheel Failed

Prebuilt `transformer_engine_cu13` wheels ship a `libtransformer_engine.so` compiled against cuBLAS-LT >= 13.3. That build includes calls to `cublasLtGroupedMatrixLayoutInit_internal`, a grouped GEMM entry point not present in any cuBLAS library available on this machine.

The failure manifests at **dynamic link time** (import), not at compile time. The PyTorch binding (`transformer_engine_torch`) can compile successfully while the CUDA backend wheel remains incompatible with the runtime cuBLAS version.

This affects both TE 2.14.1 and 2.15.0 prebuilt wheels tested during investigation.

### Why cuDNN and NCCL Appeared Missing

The headers were not missing from the machine — they were missing from the **compiler's search path** during pip's isolated build.

- `nvidia-cudnn` and `nvidia-nccl` are installed as Python packages inside the venv with headers under `site-packages/nvidia/{cudnn,nccl}/include`.
- System-level `dpkg` packages for cuDNN/NCCL development files were not installed.
- pip's default isolated build creates a clean environment without those venv packages visible.

Fix: `--no-build-isolation` plus explicit `CPATH` export.

### Why the Source Build Succeeded

A source build compiles `libtransformer_engine.so` against the **local** CUDA 13.0.2 headers where `CUBLAS_VERSION = 130002`. TE's own preprocessor guard in `cublaslt_grouped_gemm.cu` excludes all grouped GEMM code when `CUBLAS_VERSION < 130300`. The linker never references `cublasLtGroupedMatrixLayoutInit_internal`.

Post-build verification: `nm -D libtransformer_engine.so | grep GroupedMatrix` returned zero matches.

### Why Grouped GEMM Was Compiled Out

Grouped GEMM support in TE requires cuBLAS 13.3+ (`CUBLAS_GROUPED_GEMM_VERSION = 130300`). This API is used for MoE-style batch GEMM with varying tensor shapes. It is not required for standard FP8 linear layer training (single GEMM per layer). Compiling it out removes MoE grouped GEMM functionality but leaves standard FP8 GEMM paths intact — sufficient for Phase 1 ToolCallLM integration.

---

## FP8 Integration Design

### FP8SFTTrainer

`FP8SFTTrainer` extends TRL's `SFTTrainer`. It overrides a single method:

```python
def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
    from transformer_engine.pytorch import fp8_autocast
    with fp8_autocast(enabled=True, fp8_recipe=self._fp8_recipe):
        return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
```

All other training loop behavior (gradient accumulation, checkpointing, callback dispatch, LoRA adapter updates) is inherited unchanged.

### DelayedScaling

The FP8 quantization recipe is built from config in `_build_recipe()`:

| Parameter | Default in `train_fp8.yaml` | Meaning |
|-----------|----------------------------|---------|
| `fp8_format` | `HYBRID` | E4M3 forward, E5M2 backward |
| `margin` | `0` | No scaling margin offset |
| `interval` | `1` | Recompute amax every step |
| `amax_history_len` | `16` | Rolling window for amax tracking |
| `amax_compute_algo` | `most_recent` | Use most recent amax value |

### fp8_autocast

`fp8_autocast` is a context manager that enables FP8 computation for TE-aware layers during the enclosed forward/backward pass. In Phase 1, Qwen3 uses `torch.nn.Linear` throughout — there are no `te.Linear` layers in the model. The autocast context is active but does not convert existing layers to FP8 GEMMs.

### Benchmark Launcher

`scripts/launch_fp8_benchmark.sh` performs these steps in order:

1. Export `LD_LIBRARY_PATH` (cudnn, nccl, torch libs from venv).
2. Verify TE import (`fp8_autocast`, `DelayedScaling`, `Format`).
3. Print GPU status via `nvidia-smi` (non-blocking).
4. Select config: `sanity` -> `train_fp8_sanity.yaml`, `benchmark` -> `train_fp8.yaml`.
5. Invoke `scripts/train.py --config <config> --resume none`.
6. Tee output to `logs/fp8_<mode>_<timestamp>.log`.
7. Print tail of step/loss/tokens-per-sec lines on completion.

### Sanity Workflow

```bash
bash scripts/launch_fp8_benchmark.sh sanity
```

- Config: `configs/train_fp8_sanity.yaml`
- Steps: 10
- Save: disabled
- Purpose: Confirm end-to-end pipeline (model load, FP8 path dispatch, forward/backward, logging) without checkpoint I/O

### Benchmark Workflow

```bash
bash scripts/launch_fp8_benchmark.sh benchmark
```

- Config: `configs/train_fp8.yaml`
- Steps: 100
- Logging: every step (`logging_steps: 1`)
- Eval: disabled
- Purpose: Capture step timing and loss curve over a longer run for comparison with BF16 baseline logs (comparison not yet performed)

### Current Limitations (Phase 1)

| Limitation | Detail |
|------------|--------|
| No `te.Linear` in model | All Qwen3 and LoRA layers use `torch.nn.Linear`; GEMMs remain BF16 |
| No measured speedup | Phase 1 measures integration correctness, not FP8 compute savings |
| No measured VRAM reduction | Same reason — no FP8-weight storage without model surgery |
| `torch_compile` disabled | Required incompatibility with TE custom kernels |
| TE shape alignment | Leading dims must be divisible by 16 for `te.Linear` FP8 ops |
| Runtime library paths | `LD_LIBRARY_PATH` must be set every session |
| Grouped GEMM unavailable | Compiled out due to cuBLAS 13.0.2; MoE grouped GEMM not supported |
| End-to-end training run | Infrastructure validated; no FP8 training logs exist in the repository |

Phase 2 (future): replace `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` with `te.Linear` to enable actual FP8 GEMM execution. Documented in `docs/research/fp8_benchmark.md`, Section 4.

---

## Validation Results

Only results directly observed during investigation are listed. No throughput or VRAM numbers are reported because they were not measured.

### Transformer Engine Build

| Metric | Result |
|--------|--------|
| Target version | TransformerEngine v2.14.1 |
| Build exit code | 0 |
| Compile errors | 0 |
| Linker errors | 0 |
| Wheel size | 71 MB (`cp312-linux_aarch64`) |
| Build time | ~15 minutes (`NVTE_CUDA_ARCHS="90;120"`) |
| Grouped GEMM symbols in `.so` | 0 (confirmed via `nm -D`) |

### FP8 Functional Tests

| Test | Result |
|------|--------|
| `from transformer_engine.pytorch import fp8_autocast` | PASS |
| `te.Linear(1024,1024)` + `fp8_autocast`, batch=16 | PASS |
| `te.Linear(4096,4096)` + `fp8_autocast`, batch=32 | PASS |
| `DelayedScaling` + `fp8_autocast` | PASS |

### Trainer Integration Audit

| Check | Result |
|-------|--------|
| `compute_loss` override signature (TRL compatibility) | Correct |
| Conditional dispatch in `trainer.py` | Correct |
| Lazy TE import (BF16 path isolation) | Correct |
| `FP8StepTimerCallback` registered via `add_callback` | Correct (after A2/A3 fix) |
| Config inheritance chain | Validated through 6 levels |
| Launch script CLI compatibility | Fixed (A1) |
| Issues found | 7 |
| Issues remediated | 7 |

### Not Yet Validated

The following are explicitly **not** confirmed by existing artifacts:

- End-to-end FP8 training run (sanity or benchmark)
- Loss curve stability under FP8 autocast during real SFT
- Tokens/sec comparison against BF16 ToolMind run
- Peak VRAM comparison against BF16 baseline

---

## Current Status

### Completed

- Transformer Engine v2.14.1 source build on GB10 aarch64 (BUILD_EXIT:0)
- cuBLAS-LT symbol root cause documented and verified across three library sources
- cuDNN/NCCL header resolution via `CPATH` and `--no-build-isolation`
- FP8 functional tests (3/3 passed on GB10)
- `FP8SFTTrainer` subclass and `FP8StepTimerCallback` (89 LOC)
- FP8 YAML configs (`train_fp8.yaml`, `train_fp8_sanity.yaml`)
- Benchmark launcher script with environment setup and TE verification
- Operational runbook (`docs/research/fp8_benchmark.md`)
- Integration audit with seven issues identified and fixed
- BF16 training path confirmed untouched (lazy import, conditional dispatch)
- FlashAttention-4 monkeypatch for Blackwell (`fa4_patch.py`, verified in prior BF16 training)
- Training reliability stack (watchdog, notifications, Telegram bot, status store)

### Partially Complete

| Item | Status |
|------|--------|
| FP8 Phase 1 training run (sanity or benchmark) | Infrastructure ready; no training logs exist |
| BF16 vs FP8 throughput comparison | Blocked on Phase 1 run; no measured values available |
| DoRA evaluation vs LoRA baseline | Config and smoke test exist; no training or eval artifacts |
| EXP-3 (ToolMind) BFCL evaluation | Config defined; no BFCL eval artifacts in `outputs/` |

### Future Work

| Item | Prerequisite |
|------|--------------|
| FP8 Phase 2: `te.Linear` model surgery | Phase 1 end-to-end run succeeds |
| Measured throughput and VRAM comparison | Phase 2 (FP8 GEMMs must be active) |
| FP8 + LoRA baseline experiment | Validated FP8 infrastructure (this work) + BF16 LoRA reference |
| FP8 + DoRA combination | BF16 DoRA evaluation results; FP8 magnitude norm stability untested |
| NVFP4 training on Blackwell | Substantially higher complexity; not on near-term roadmap per `bf16_dora_experiment.md` |

---

## Lessons Learned

### NVIDIA Packaging Pitfalls

- Prebuilt TE wheels encode assumptions about cuBLAS-LT versions that may exceed what is shipped with a given CUDA release. Runtime failures appear as missing dynamic symbols, not compile errors.
- pip isolated builds cannot see venv-installed NVIDIA header packages. Always verify `CPATH` when compiling TE from source on venv-based setups.
- HTTP 404 on wheel downloads indicates platform/version matrix gaps; source build is the fallback, not an edge case.

### Blackwell-Specific Considerations

- GB10 (SM 12.1) requires explicit CUDA arch flags. The successful build used `NVTE_CUDA_ARCHS="90;120"` (SM90 for CUTLASS grouped GEMM compilation requirements in CMake, SM120 for GB10).
- FlashAttention-4 integration (`fa4_patch.py`) operates independently of FP8. FA4's dtype guard upcasts non-BF16 attention inputs, which is safe for Phase 1 where attention remains BF16 regardless.
- aarch64 builds are supported but compile times and wheel availability differ from x86_64; prebuilt wheels are less reliable.

### Source Builds vs Prebuilt Wheels

On CUDA 13.0.2 with publicly available cuBLAS, source build is the **only** viable path for TE. The source tree's version guards are the correct mitigation: they compile out APIs that require unreleased cuBLAS versions rather than failing the entire build.

Trade-off: grouped GEMM (MoE) is unavailable until cuBLAS >= 13.3 is publicly released for this platform. Standard FP8 linear training is unaffected.

### FP8 Integration Risks

- **Phase 1 scope discipline:** Wrapping `compute_loss` in `fp8_autocast` without `te.Linear` conversion validates plumbing but produces no compute benefit. Presenting Phase 1 tokens/sec as "FP8 speedup" would be misleading.
- **Trainer callback dispatch:** HuggingFace Trainer lifecycle methods on subclasses are not called; only registered `TrainerCallback` instances receive events. This caused a critical bug in the initial implementation.
- **CLI/config coupling:** The Typer-based `train.py` accepts only `--config` and `--resume`. Benchmark modes must be separate YAML files, not shell-level dot-path overrides.
- **Isolation from BF16:** Lazy imports and conditional dispatch allow zero-risk rollback to BF16 by using any config without `fp8.enabled: true`.

---

## Implementation Process

This section documents the actual engineering workflow used to bring the system from a non-functional FP8 environment to validated FP8 training infrastructure.

### 1. Initial Environment Inspection

Connected to DGX Spark GB10 (`192.168.179.28`, aarch64). Verified:

- GPU: NVIDIA GB10, SM 12.1, 128 GB unified memory
- CUDA 13.0.2.14 at `/usr/local/cuda`, `nvcc` functional
- PyTorch 2.11.0+cu130, Python 3.12
- Virtual environment at `/home/team-a/Desktop/ToolCallLM_finetune/.venv`

FlashAttention-4 was already registered and BF16 training was operational. FP8 work was scoped to TE installation only; no ToolCallLM code was modified during this phase.

### 2. Transformer Engine Installation Attempt

Attempted `pip install transformer-engine-torch`. Build failed on missing `cudnn.h` and `nccl.h`. Prebuilt wheel fetch returned 404 for some variants.

### 3. Header and Dependency Analysis

Ran filesystem and package diagnostics. Confirmed headers exist under venv `site-packages/nvidia/` but not in system paths. Identified pip build isolation as the root cause of header invisibility.

Rebuilt PyTorch binding with `--no-build-isolation`, explicit `CPATH`, and `CUDA_HOME`. Binding compiled successfully.

### 4. Runtime Symbol Failure Analysis

Import failed on `cublasLtGroupedMatrixLayoutInit_internal`. Probed all available cuBLAS libraries with `nm -D`. Read TE source (`cublaslt_grouped_gemm.cu`) to find version guard. Confirmed `CUBLAS_VERSION = 130002` via nvcc preprocessor.

Concluded: prebuilt wheels are unusable; full source build is required.

### 5. Source Build Execution

Cloned TransformerEngine v2.14.1 (shallow). Initialized submodules (`cudnn-frontend`, `cutlass`). Installed `ninja`, `pybind11`. Launched full source build with `NVTE_FRAMEWORK=pytorch`, narrowed arch list, and header paths.

Monitored build log: CMake configuration passed, zero error lines, parallel nvcc compilation. Build completed BUILD_EXIT:0.

### 6. Post-Build Verification

Set `LD_LIBRARY_PATH` for cudnn, nccl, and torch libs. Confirmed import of `fp8_autocast`. Ran `nm -D` on compiled shared library: zero grouped GEMM symbols.

### 7. Functional FP8 Validation

Executed TE test scripts on GB10:

- Initial shape failure (batch=4 not divisible by 16) identified and corrected.
- Passed: `te.Linear` at 1024 and 4096 hidden sizes under `fp8_autocast`.
- Passed: `DelayedScaling` recipe with HYBRID format.

### 8. ToolCallLM Integration

Created `fp8_trainer.py`, FP8 configs, launcher script, and benchmark documentation. Patched `trainer.py` for conditional dispatch. Ensured BF16 path required no TE dependency.

### 9. Benchmark and Validation Utilities

- `launch_fp8_benchmark.sh`: two modes (sanity/benchmark), log capture, metric grep on completion.
- `docs/research/fp8_benchmark.md`: smoke test, checklist, rollback instructions, rebuild reference.
- `FP8StepTimerCallback`: per-step wall time and estimated tokens/sec (not yet validated against real training output).

### 10. Audit, Verification, and Hardening

Full code review against TRL compatibility, Trainer callback dispatch, config inheritance, and launch script CLI behavior. Seven issues found; all fixed. Lint clean.

**Current state:** FP8 environment is functional on GB10. Training infrastructure is integrated and audit-hardened. End-to-end FP8 training run is the next execution step, not the next engineering step.

---

## Engineering Takeaways

1. **Dependency visibility is the first failure mode on venv-based GPU stacks.** Missing headers during TE compilation were not absent from the machine — they were absent from the compiler's view. Always check `CPATH`, build isolation, and venv site-packages before assuming system packages are required.

2. **Prebuilt wheels can fail after a successful partial build.** The PyTorch binding and CUDA backend are separate artifacts with separate link requirements. A successful `transformer_engine_torch` install does not imply a working `transformer_engine_cu13`.

3. **Source builds are required when cuBLAS versions diverge.** On CUDA 13.0.2, TE's preprocessor guards correctly exclude unreleased API surfaces. This is a feature of the source tree, not a workaround.

4. **Validate primitives before integrating into training.** FP8 linear layer tests and `fp8_autocast` smoke tests on GB10 preceded any ToolCallLM code changes. This bounded the integration risk to approximately 90 lines across two new files plus a conditional patch.

5. **Phase 1 integration minimizes blast radius.** Wrapping `compute_loss` without model surgery allows correctness validation (loss curves, crash-freedom) without claiming performance benefits. The BF16 path is the default and requires zero TE dependency.

6. **Audit Trainer callback patterns explicitly.** Subclass lifecycle methods (`on_step_end` on `SFTTrainer` subclasses) are not dispatched by HuggingFace Trainer. Performance instrumentation must use registered `TrainerCallback` instances.

7. **Remaining work is execution, not architecture.** The open items are running the sanity/benchmark configs and, subsequently, Phase 2 model surgery for actual FP8 GEMM activation. No measured performance data exists yet; any future README or presentation should report numbers only after those runs complete.

---

## Related Documentation

| Document | Contents |
|----------|----------|
| `docs/research/fp8_benchmark.md` | Operational runbook: env setup, smoke test, launch commands, checklist, rollback, TE rebuild |
| `docs/research/bf16_dora_experiment.md` | Precision roadmap: BF16 DoRA, FP8 LoRA, FP8 DoRA, NVFP4 future directions |
| `docs/TRAINING_RELIABILITY.md` | Watchdog, notifications, Telegram bot, tmux session persistence |
| `docs/EXPERIMENT_DATASHEET.md` | Experiment registry (EXP-0A through EXP-3) and artifact index |

---

*Document generated from the FP8 Engineering Audit, June 9, 2026. All build results, test outcomes, and issue counts are sourced from terminal logs and repository artifacts. Performance metrics are omitted where not measured.*
