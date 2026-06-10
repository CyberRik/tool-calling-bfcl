# FP8 Benchmark Guide

**Hardware:** DGX Spark GB10 (SM 12.1) · CUDA 13.0.2 · PyTorch 2.11.0+cu130 · Python 3.12 (aarch64)
**TE version:** 2.14.1+366798e (source build — prebuilt wheels don't work on CUDA 13.0)

---

## What changed (2026-06-09) — standardized on the Accelerate path

FP8 is now enabled **exclusively** through HF Accelerate's `mixed_precision: fp8`
(Transformer Engine backend), via `configs/accelerate_fp8_te.yaml`. The earlier
`FP8SFTTrainer` / `te.fp8_autocast` wrapper was **removed**: it was never wired
into `trainer.py` (which always builds a plain `trl.SFTTrainer`), so it produced
no FP8 and was dead code. Concretely:

- **Removed** `src/toolcall_lm/training/fp8_trainer.py` (`FP8SFTTrainer`, `FP8StepTimerCallback`).
- **`scripts/launch_fp8_benchmark.sh`** now runs `accelerate launch --config_file
  configs/accelerate_fp8_te.yaml scripts/train.py ...` instead of plain `python`.
- **`configs/train_fp8.yaml`** no longer carries an (inert) `fp8:` block — all FP8
  recipe settings live in `configs/accelerate_fp8_te.yaml`.
- `trainer.py` is **unchanged** and has no FP8-specific code; the BF16 training
  path is completely unaffected.

Why this is the correct mechanism: Accelerate's TE integration calls
`convert_model` to swap eligible `nn.Linear → te.Linear` (skipping matrices whose
in/out dims aren't divisible by 16, i.e. small LoRA adapters), so the large frozen
base GEMMs actually execute in FP8. The plain autocast wrapper did not convert any
layer and therefore could never speed anything up.

> **Status:** infrastructure is correct and the TE build is validated, but an
> end-to-end FP8 *training* run has **not** been executed yet. Run the sanity
> mode first (below) and watch the validation points before trusting numbers.

---

## 1. Required Environment Setup

Every terminal that runs FP8 training must export these paths before launching.
The launcher script does this automatically; for manual invocations:

```bash
VENV=/home/team-a/Desktop/ToolCallLM_finetune/.venv
PY_PKGS="${VENV}/lib/python3.12/site-packages"

export LD_LIBRARY_PATH=\
"${PY_PKGS}/nvidia/cudnn/lib:"\
"${PY_PKGS}/nvidia/nccl/lib:"\
"${PY_PKGS}/torch/lib:"\
"${LD_LIBRARY_PATH:-}"
```

Without these paths, `import transformer_engine` raises `libcudnn.so.9: cannot open shared object file`.

---

## 2. Quick Smoke Test (TE import + FP8 linear, no training)

```bash
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM
source ../.venv/bin/activate

python -c "
import torch
import transformer_engine.pytorch as te
from transformer_engine.pytorch import fp8_autocast
from transformer_engine.common.recipe import DelayedScaling, Format

recipe = DelayedScaling(margin=0, interval=1, fp8_format=Format.HYBRID)
linear = te.Linear(4096, 4096, bias=False).cuda().bfloat16()
x = torch.randn(32, 4096, device='cuda', dtype=torch.bfloat16)
with fp8_autocast(enabled=True, fp8_recipe=recipe):
    y = linear(x)
print('FP8 smoke test PASS — output shape:', y.shape)
"
```

Expected: `FP8 smoke test PASS — output shape: torch.Size([32, 4096])`

---

## 3. Launch Commands

```bash
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM

# Sanity run — 10 steps, confirms the FP8 pipeline runs end-to-end
bash scripts/launch_fp8_benchmark.sh sanity

# Full benchmark — 100 steps, captures loss + throughput for comparison with BF16
bash scripts/launch_fp8_benchmark.sh benchmark
```

Logs land in `logs/fp8_<mode>_<timestamp>.log`.

Equivalent manual command (what the launcher runs):

```bash
accelerate launch --config_file configs/accelerate_fp8_te.yaml \
  scripts/train.py --config configs/train_fp8_sanity.yaml --resume none
```

**BF16 vs FP8 A/B (apples-to-apples):** use `configs/train_fp8_bench.yaml`, which
pins `attn_implementation: sdpa` so FP8 is the only variable:

```bash
# BF16 arm
python scripts/train.py -c configs/train_fp8_bench.yaml 2>&1 | tee runtime/bench_bf16.log
# FP8 arm
accelerate launch --config_file configs/accelerate_fp8_te.yaml \
  scripts/train.py -c configs/train_fp8_bench.yaml 2>&1 | tee runtime/bench_fp8.log
```

Compare `train_samples_per_second` / `train_runtime` printed by the Trainer at the
end of each run.

> Note: `train_fp8.yaml` inherits `attn_implementation: flash_attention_4`. For a
> clean FP8-vs-BF16 throughput comparison prefer `train_fp8_bench.yaml` (sdpa) so
> the attention backend is identical across arms.

---

## 4. What FP8 Covers

| Layer type | Computation |
|---|---|
| Base `nn.Linear` (q/k/v/o, gate/up/down) → `te.Linear` via Accelerate convert_model | **FP8 GEMM** |
| LoRA adapter matrices (rank 8/16/32, dims not ÷16) | BF16 (skipped by convert_model) |
| Attention (FlashAttention-4 / sdpa) | BF16 (unchanged) |
| Norms, activations | BF16 (unchanged) |

FP8 applies to the large frozen base-weight GEMMs; LoRA stays BF16. Master
weights and optimizer state remain BF16.

---

## 5. Validation Checklist

### Pre-launch
- [ ] No other GPU job running — `nvidia-smi` shows low VRAM in use
- [ ] `LD_LIBRARY_PATH` includes cudnn/nccl/torch lib paths (launcher sets this)
- [ ] `python -c "from transformer_engine.pytorch import fp8_autocast"` exits 0
- [ ] `train.torch_compile: false` in the config chain

### During run (watch the log)
- [ ] Accelerate prints `mixed_precision: fp8` / a TE FP8 banner at startup
- [ ] Step 1 log line appears within ~3 minutes (model load + first forward)
- [ ] No `RuntimeError: NVTE` or precision-conflict errors in the first 5 steps
- [ ] Loss is finite (not NaN/inf) by step 5
- [ ] **bf16 + fp8 interaction:** confirm no Trainer/Accelerate assertion about
      `bf16=True` conflicting with `mixed_precision=fp8` (TE runs FP8 inside the
      BF16 context; if it errors, drop `bf16: true` from `train_fp8.yaml`)

### Post-run
- [ ] Loss at last step < loss at step 1 (curve decreasing)
- [ ] Compare `train_samples_per_second` to the BF16 arm
- [ ] Compare peak VRAM to the BF16 arm
- [ ] Checkpoint dir `outputs/fp8_benchmark_v1/` exists (benchmark mode)

---

## 6. Rollback

The BF16 path requires zero TE/Accelerate FP8 involvement:

```bash
# Any normal config launched with plain python is BF16 — nothing FP8 is imported.
python scripts/train.py --config configs/train_toolmind.yaml
```

To fully remove FP8 scaffolding: `git revert` the FP8 commit (configs +
launcher + accelerate config + docs). `trainer.py` is not FP8-aware, so reverting
cannot affect BF16 training.

---

## 7. TE Source Build Reference

If TE needs to be rebuilt (e.g. after venv recreation):

```bash
VENV=/home/team-a/Desktop/ToolCallLM_finetune/.venv
cd /tmp
git clone https://github.com/NVIDIA/TransformerEngine --branch v2.14.1 --depth 1 te_src
git -C te_src submodule update --init --depth 1 3rdparty/cudnn-frontend 3rdparty/cutlass
${VENV}/bin/pip install ninja pybind11

cd /tmp/te_src
NVTE_FRAMEWORK=pytorch \
CUDA_HOME=/usr/local/cuda \
PATH=/usr/local/cuda/bin:${VENV}/bin:$PATH \
CPATH=${VENV}/lib/python3.12/site-packages/nvidia/cudnn/include:${VENV}/lib/python3.12/site-packages/nvidia/nccl/include \
NVTE_CUDA_ARCHS="90;120" \
${VENV}/bin/pip install . --no-build-isolation --no-cache-dir
```

Build time: ~15 minutes. 0 errors expected. Wheel: 71 MB (cp312-linux-aarch64).
Prebuilt `transformer_engine_cu13` wheels fail on this box (linked against
cuBLAS-LT ≥ 13.3; system cuBLAS is 13.0.2) — source build is required.
