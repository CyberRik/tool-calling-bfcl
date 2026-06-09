# FP8 Benchmark Guide

**Hardware:** DGX Spark GB10 (SM 12.1) · CUDA 13.0.2 · PyTorch 2.11.0+cu130 · Python 3.12 (aarch64)
**TE version:** 2.14.1+366798e (source build — prebuilt wheels don't work on CUDA 13.0)

---

## 1. Required Environment Setup

Every terminal that runs FP8 training must export these paths before launching Python. The launcher script does this automatically, but for manual invocations:

```bash
VENV=/home/team-a/Desktop/ToolCallLM_finetune/.venv
PY_PKGS="${VENV}/lib/python3.12/site-packages"

export LD_LIBRARY_PATH=\
"${PY_PKGS}/nvidia/cudnn/lib:"\
"${PY_PKGS}/nvidia/nccl/lib:"\
"${PY_PKGS}/torch/lib:"\
"${LD_LIBRARY_PATH:-}"
```

Without these paths, `import transformer_engine` will raise `libcudnn.so.9: cannot open shared object file`.

---

## 2. Quick Sanity Check (no training, no full GPU warmup)

```bash
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM
source ../.venv/bin/activate

# Smoke test: TE import + FP8 linear forward pass (CPU overhead only for import)
python -c "
import transformer_engine.pytorch as te
from transformer_engine.pytorch import fp8_autocast
from transformer_engine.common.recipe import DelayedScaling, Format
import torch

recipe = DelayedScaling(margin=0, interval=1, fp8_format=Format.HYBRID)
linear = te.Linear(4096, 4096, bias=False).cuda().bfloat16()
x = torch.randn(32, 4096, device='cuda', dtype=torch.bfloat16)
with fp8_autocast(enabled=True, fp8_recipe=recipe):
    y = linear(x)
print('FP8 smoke test PASS — output shape:', y.shape)
"
```

Expected output: `FP8 smoke test PASS — output shape: torch.Size([32, 4096])`

---

## 3. Launch Commands

```bash
cd /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM

# Sanity run — 10 steps, confirms pipeline works end-to-end
bash scripts/launch_fp8_benchmark.sh sanity

# Full benchmark — 100 steps, captures metrics for comparison with BF16
bash scripts/launch_fp8_benchmark.sh benchmark
```

Logs land in `logs/fp8_<mode>_<timestamp>.log`.

---

## 4. What FP8 Actually Covers (Phase 1 Scope)

This integration uses `te.fp8_autocast` only. It does **not** replace `torch.nn.Linear` with `te.Linear` in the model.

| Layer type | Computation |
|---|---|
| `te.Linear` layers (none in Qwen3 currently) | FP8 GEMM |
| `torch.nn.Linear` (all Qwen3 + LoRA layers) | BF16 GEMM |
| Attention (FlashAttention-4) | BF16 (unchanged) |
| Norms, activations | BF16 (unchanged) |

**What this benchmark measures:** Integration overhead, autocast context correctness, loss curve stability.
**What requires Phase 2 (model surgery):** Actual FP8 GEMM speedup requires converting `q_proj, k_proj, v_proj, ...` to `te.Linear`.

Phase 1 is the mandatory correctness gate before Phase 2.

---

## 5. Benchmark Checklist

### Pre-launch
- [ ] TauBench (or other GPU job) has exited — `nvidia-smi` shows <1 GB VRAM used
- [ ] `LD_LIBRARY_PATH` includes cudnn/nccl/torch lib paths (launcher sets this)
- [ ] `python -c "from transformer_engine.pytorch import fp8_autocast"` exits 0
- [ ] `configs/train_fp8.yaml` has `fp8.enabled: true`
- [ ] `train.torch_compile: false` in config chain (check inherited toolmind config)
- [ ] Enough disk space for checkpoint: `df -h outputs/` → need ~4 GB free per checkpoint

### During run (watch log)
- [ ] Step 1 log line appears within 3 minutes (model load + first forward pass)
- [ ] `FP8SFTTrainer initialised` appears in log (confirms FP8 path taken)
- [ ] No `RuntimeError: NVTE` errors in first 5 steps
- [ ] Loss is finite (not NaN or inf) by step 5
- [ ] `tokens/sec` is logged every step

### Post-run
- [ ] Loss at step 100 < loss at step 1 (curve is decreasing)
- [ ] Compare `tokens/sec` to BF16 baseline (from prior ToolMind run logs)
- [ ] Compare peak VRAM to BF16 baseline
- [ ] `outputs/fp8_benchmark_v1/` checkpoint directory exists

---

## 6. Expected Metrics (Phase 1 Estimates)

| Metric | BF16 baseline | FP8 Phase 1 (expected) |
|---|---|---|
| Tokens/sec | ~X tok/s | ~X tok/s (same — no te.Linear yet) |
| Peak VRAM | ~Y GB | ~Y GB (same — no compute savings) |
| Step time | ~Z sec | ~Z sec ± small overhead from autocast |
| Loss curve | decreasing | should match BF16 (correctness check) |

> Phase 1 goal is not performance — it is confirming the integration doesn't break loss curves or crash. Speedup comes in Phase 2 with `te.Linear` model surgery.

---

## 7. Rollback Instructions

FP8 path is fully isolated. To revert to BF16 instantly:

**Option A — use existing BF16 config (zero code changes):**
```bash
python scripts/train.py --config configs/train_toolmind.yaml
```
The `FP8SFTTrainer` is never instantiated when `fp8.enabled` is absent or false.

**Option B — explicitly disable in FP8 config:**
```yaml
# in configs/train_fp8.yaml
fp8:
  enabled: false
```
`trainer.py` falls back to the standard `SFTTrainer` branch.

**Option C — git revert (removes all FP8 files):**
```bash
git revert --no-commit HEAD
# or specifically:
git checkout HEAD -- src/toolcall_lm/training/trainer.py
```
`fp8_trainer.py` is only imported inside the `if cfg.fp8.enabled` branch — removing it while BF16 config is used causes no import error.

---

## 8. TE Source Build Reference

If TE needs to be rebuilt (e.g., after venv recreation):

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
