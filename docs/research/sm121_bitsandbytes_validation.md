# SM121 bitsandbytes Validation — GB10 / DGX Spark

**Date:** 2026-06-11
**Blocker:** #4 of the EXP4 Unsloth migration
**Question:** Which bitsandbytes version on GB10 (sm_121, aarch64, CUDA 13), and
is sm_121 actually supported?

---

## Determination

**Use `bitsandbytes >= 0.49.0` (latest stable). Install with plain
`pip install -U bitsandbytes` on the GB10 (CUDA 13) host.** No source build, no
preview wheel.

### Evidence — bitsandbytes' official install matrix

| OS | CUDA Toolkit | Targets |
|---|---|---|
| Linux aarch64 | 11.8 – 12.6 | sm75, sm80, sm90 — **no sm_121** |
| **Linux aarch64** | **12.8 – 13.0** | sm75, sm80, sm90, sm100, sm110, sm120, **sm121** ✅ |

- **GB10 is sm_121 + aarch64 + CUDA 13.0**, which lands squarely in the
  `12.8–13.0` aarch64 row → **sm_121 cubins are shipped** in the standard
  aarch64-sbsa wheel. Official, no workaround needed.
- DGX Spark is **server-class sbsa ARM**, *not* Jetson/L4T. The HF install
  guide's "Jetson requires source build" caveat therefore **does not apply** —
  the standard sbsa wheel is the correct artifact.
- Linux build minimum **glibc 2.24** (GB10's Ubuntu satisfies this).

### Why ≥0.49.0 specifically (not 0.48.x, not the preview wheel)

| Version | sm_121? | Unsloth blacklist `!=0.46.0,!=0.48.0`? | 0.48.x regressions fixed? |
|---|---|---|---|
| 0.46.0 | — | ❌ blacklisted | — |
| 0.48.0 | yes (aarch64 12.8–13.0) | ❌ **blacklisted** | ❌ (the regressions originate here) |
| **≥0.49.0** | **yes** | ✅ allowed | ✅ (int8 device-move, blockwise-index, offload all fixed by 0.48.1/0.48.2/0.49.x) |
| 1.33.7-preview (continuous-release aarch64) | yes | ✅ (1.33.7 > 0.45.5, not excluded) | n/a | fallback only — no longer needed now that stable wheels cover sm_121 |

The earlier plan to use the `1.33.7.preview` aarch64 wheel was a workaround from
*before* official sm_121 wheels existed. With stable wheels now targeting sm_121,
**0.49.0+ is cleaner**: pinnable, regression-free, and unsloth-compatible.

---

## Verification — `scripts/verify_bnb_sm121.py`

Run **on the GB10 box** (requires a CUDA GPU; aborts on CPU hosts). It proves the
installed wheel actually executes a 4-bit GEMM on sm_121 — not just that it
imports. Steps:

1. Report torch / CUDA / device capability (expect `sm_121`).
2. Report bitsandbytes version; assert it is not 0.46.0 / 0.48.0.
3. NF4-quantize a small Qwen3 model (`BitsAndBytesConfig`, nf4, double-quant,
   bf16 compute), run a forward pass, confirm finite logits + report peak VRAM.
   A successful forward proves the sm_121 4-bit cubins are present and load.

```bash
# On GB10:
pip install -U bitsandbytes            # pulls the sbsa / CUDA-13 wheel (sm_121)
python scripts/verify_bnb_sm121.py     # small model (Qwen3-0.6B)
python scripts/verify_bnb_sm121.py --model Qwen/Qwen3-8B   # full base, optional
```

### Pass criteria
- capability == `sm_121`
- bitsandbytes version not in {0.46.0, 0.48.0}
- `Linear4bit` modules present and NF4 forward produces finite logits

### If the forward fails with a symbol/kernel error
The installed wheel was built against CUDA ≤12.6 (sm75/80/90 only — no sm_121).
Confirm `torch.version.cuda` is 12.8–13.0 and reinstall:
`pip install -U --force-reinstall bitsandbytes`. As a last resort, compile from
source on-device with `cmake -DCOMPUTE_BACKEND=cuda -DCOMPUTE_CAPABILITY=121 -S .`.

---

## GB10 box — observed (2026-06-11, over SSH)

Confirmed directly on `thinkstationpgx-17fa` (aarch64):

- Device: **NVIDIA GB10, capability sm_121**, CUDA 12.9 — matches expectations.
- **bitsandbytes 0.49.2 is already installed** in the working venvs
  (`jupyterlab/.venv`, `baseline_eval/.venv`, and the repo `.venv`s) — i.e. the
  recommended ≥0.49.0, not 0.46.0/0.48.0. ✅
- `transformers 4.56.1` is present in `jupyterlab/.venv` (≈ the pinned 4.56.2).

### Runtime kernel test — DEFERRED (GPU saturated)
A tiny NF4 quantize/dequant was attempted to prove sm_121 kernels execute. It
could not run: the GPU is **fully consumed by the running vLLM teacher** (synthetic
data generation) — even `torch.cuda.mem_get_info()` raised `CUDA error: out of
memory` at context init. No headroom. **Re-run `scripts/verify_bnb_sm121.py` once
the vLLM teacher finishes / frees memory.** (This is a resource-availability
deferral, not a compatibility problem.)

### ⚠️ New caveat — torch build must support sm_121
The `jupyterlab/.venv` torch (**2.8.0+cu129**) warns:
`Maximum cuda capability supported by this version of PyTorch is (12.0)` — i.e. it
has **no native sm_121 cubins** (would rely on sm_120 PTX JIT). This is a per-venv
artifact, **not** the production path, but it means: **confirm the production
torch (from `nvcr.io/nvidia/pytorch:25.11`) reports sm_121 support**, e.g.
`python -c "import torch; print(torch.cuda.get_arch_list())"` should include
`sm_121`/`compute_121`. Add this to the Docker build acceptance check.

## Bottom line

sm_121 is **officially supported** and **bnb 0.49.2 is already on the box** —
blocker closed at the version/determination level. Two open runtime items, both
gated on the GPU being free: (1) execute `verify_bnb_sm121.py`; (2) confirm the
production torch lists `sm_121` in its arch list. Pin **bitsandbytes>=0.49.0**.
