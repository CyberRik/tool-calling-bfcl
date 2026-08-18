# DGX Spark GB10 — Billed-Session Runbook

**Goal:** capture three missing artifacts in one paid session with zero wasted minutes.

| # | Artifact | Why it matters | GPU time |
|---|---|---|---|
| **A** | `reports/logs/log_nf4_gc_b4.txt` | The `54.49 s / 601 tok/s / 49.6 GiB` headline. It is the **denominator of the "22% faster, 45 GiB lighter"** claim and the only row in `perf_audit_dgx_spark.md:39` with no committed log — `perf_audit_sweep.sh` piped it to `grep` instead of a file. | ~6 min |
| **B** | FP8 crash traceback | Converts "Accelerate silently fell back" from **inferred** to **observed**. Need `reduce_and_update_fp8_tensors` in the stack while the config requests MXFP8. | ~10 min |
| **C** | Capability-probe output | `check_mxfp8_support() == (False, ...)` + `check_fp8_block_scaling_support() == (True, '')` on real sm_121 silicon. Cheapest, highest-value-per-minute artifact in the session. | ~1 min |

**Two stacks are required and they are mutually exclusive.** Never install them in the same environment.

| | Stack 1 — Unsloth (Docker) | Stack 2 — FP8 (venv) |
|---|---|---|
| Serves | Artifact **A** | Artifacts **B**, **C** |
| Source | `Dockerfile.unsloth` | `docs/research/fp8_benchmark.md` §7 |
| Base | `nvcr.io/nvidia/pytorch:25.11-py3` | bare venv, Python 3.12 |
| torch | from base image | **2.11.0+cu130** |
| transformers | **4.56.2** (`--no-deps`) | 4.5x (whatever `requirements.txt` resolves) |
| trl | **0.22.2** (`--no-deps`) | ≥0.11 |
| bitsandbytes | **0.49.2** exactly | n/a |
| peft / accelerate | ≥0.13.0 / ≥0.34.0 | ≥0.12 / **1.13.x — pin this** |
| datasets | **4.3.0** | ≥2.20 |
| unsloth | latest, `--no-deps` | **must not be installed** |
| TE | **must not be installed** | **2.14.1, source build** |
| torchao | **removed** (see ⚠️ T1) | absent |

> ⚠️ **The `accelerate` version is load-bearing for artifact B.** `fp8_investigation_report.md:38` attributes the silent MXFP8→DelayedScaling fallback to **Accelerate 1.13**. A newer Accelerate may raise instead of falling back — which would *destroy* the artifact you are paying to capture. Pin it. `requirements.txt:8` says `accelerate>=0.34.0`, which is **not** a sufficient pin.

---

## Phase 0 — Pre-flight (~2 min, no GPU work)

Run every line. Do not proceed past a failure.

```bash
# 0.1 — Device identity. MUST print (12, 1) and ~119-128 GiB.
nvidia-smi
python3 -c "
import torch
cc = torch.cuda.get_device_capability(0)
p  = torch.cuda.get_device_properties(0)
print('device      :', p.name)
print('capability  :', cc)
print('gpu mem GiB :', round(p.total_memory/1024**3, 1))
print('torch       :', torch.__version__, '| cuda', torch.version.cuda)
print('arch_list   :', torch.cuda.get_arch_list())
assert cc == (12, 1), f'NOT sm_121 — got {cc}. STOP.'
"

# 0.2 — Unified pool as the benchmark actually measures it (/proc/meminfo, NOT NVML).
#       NVML is blind on GB10; perf_audit_bench.py reads MemTotal - min(MemAvailable).
grep -E '^(MemTotal|MemAvailable)' /proc/meminfo
awk '/MemTotal/ {printf "MemTotal: %.1f GiB\n", $2/1024/1024}' /proc/meminfo

# 0.3 — CUDA toolkit + cuBLAS version (decides whether TE needs a source build).
nvcc --version
python3 -c "
import subprocess,re
o=subprocess.run(['nvcc','-E','-x','c++','-'],input='#include <cublas_v2.h>\nCUBLAS_VERSION\n',
                 capture_output=True,text=True).stdout.strip().split('\n')[-1]
print('CUBLAS_VERSION =', o)"

# 0.4 — Disk. Model 16.4 GB + docker layers + TE build ≈ 80 GB safe floor.
df -h ~ /var/lib/docker 2>/dev/null

# 0.5 — Confirm nothing else owns the GPU. A leftover vLLM server will make
#       every run below fail at context init (this exact thing already blocked
#       a prior session — see sm121_bitsandbytes_validation.md:88-94).
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

**Expected from `0.1`:** capability `(12, 1)`. `arch_list` should contain `sm_121` or `compute_121`.

> ⚠️ **S1 — silent failure.** If `arch_list` shows a max of `sm_120` and no `sm_121`, torch is running your kernels through **sm_120 PTX JIT**, not native cubins. Everything still "works" — first-call latency just gets absorbed into the warmup steps. Your throughput numbers would then not be comparable to the committed table. `sm121_bitsandbytes_validation.md:96-103` hit exactly this with torch 2.8.0+cu129. **Record the `arch_list` output verbatim in your commit message.**

---

## Phase 1 — Start the two long builds in parallel, immediately (~5 min of typing, then wait)

These are the only things on the critical path. Kick both off before anything else.

### 1.1 — Model download (background, ~16.4 GB)

Qwen3-8B is **Apache-2.0 and ungated — no HF token required.** A token only raises your rate limit.

```bash
pip install -U "huggingface_hub[cli]" hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1

# The repo's configs hard-code this exact path in ~12 places
# (eval_base_qwen3_8b_bfcl.yaml:15, perf_audit_bench.py:77, every sweep script).
# Replicating the path is far cheaper than editing configs on the clock.
sudo mkdir -p /home/team-a/Desktop && sudo chown -R "$USER" /home/team-a/Desktop

nohup hf download Qwen/Qwen3-8B \
  --local-dir /home/team-a/Desktop/qwen3 \
  --exclude "*.pth" "original/*" \
  > ~/dl_qwen3.log 2>&1 &
```

Size: **~16.4 GB** of BF16 safetensors (consistent with the committed `model_mem_gib: 16.5` in `reports/logs/log_bf16_uns_gc_b4_8192.txt`). NF4 runs quantize on load — you still download the full BF16 weights.

Verify when done:
```bash
du -sh /home/team-a/Desktop/qwen3
ls /home/team-a/Desktop/qwen3   # expect config.json, tokenizer*, model-0000N-of-*.safetensors
```

> ⚠️ **S2 — silent failure.** A partial/interrupted download leaves a valid-looking directory. `from_pretrained` then dies **after** ~2 minutes of loading, not immediately. Always `du -sh` and confirm ≈16 GB before launching a run.

### 1.2 — Unsloth image build (background, 45–90 min)

This compiles triton, xformers, and flash-attention 2 from source for `sm_121`. It is by far the longest item.

```bash
cd <repo-root>
nohup docker build -f Dockerfile.unsloth -t toolcall-unsloth:latest . \
  > ~/build_unsloth.log 2>&1 &

tail -f ~/build_unsloth.log   # Ctrl-C to detach; build keeps running
```

> ⚠️ **S3 — the expensive silent failure.** `Dockerfile.unsloth:76` and `:90` set `TORCH_CUDA_ARCH_LIST="12.1"`. If either source build falls back to a default arch list, xformers/FA2 kernels silently run via PTX JIT or dispatch to a slow path — you get numbers, they just aren't comparable. **Grep the finished build log** for `12.1` / `sm_121` in the xformers and flash-attn stages before trusting artifact A.

> ⚠️ **S4.** The build hits `jp.archive.ubuntu.com` (`Dockerfile.unsloth:54`) and clones four GitHub repos. On a fresh rented box with slow egress this is where the time actually goes. If `pip install .` for xformers dies on OOM, drop `MAX_JOBS` from 16 to 8.

### 1.3 — While those run: build the FP8 venv + TE (~20 min, CPU only)

Do this **on the host, in parallel** with the Docker build. Expect CPU contention; both are compile-bound. If the box has few cores, lower `MAX_JOBS` in 1.2 first.

```bash
cd <repo-parent>          # the venv lives one level ABOVE the repo — launch_fp8_benchmark.sh:23
python3.12 -m venv .venv
VENV="$(pwd)/.venv"

"${VENV}/bin/pip" install -U pip ninja pybind11
"${VENV}/bin/pip" install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
"${VENV}/bin/pip" install "accelerate==1.13.*"      # PINNED — see warning at top
cd <repo-root> && "${VENV}/bin/pip" install -r requirements.txt && "${VENV}/bin/pip" install -e .

# --- Transformer Engine 2.14.1 SOURCE build (~15 min, 71 MB wheel) ---
# Prebuilt transformer_engine_cu13 wheels are linked against cuBLAS-LT >= 13.3
# and fail with `undefined symbol: cublasLtGroupedMatrixLayoutInit_internal`.
# System cuBLAS here is 13.0.2 (CUBLAS_VERSION=130002), and TE guards its
# grouped-GEMM code with `#if CUBLAS_VERSION >= 130300`, so a source build
# compiles that block out entirely. Source: fp8_investigation_report.md:79-81.
cd /tmp
git clone https://github.com/NVIDIA/TransformerEngine --branch v2.14.1 --depth 1 te_src
git -C te_src submodule update --init --depth 1 3rdparty/cudnn-frontend 3rdparty/cutlass
cd /tmp/te_src

NVTE_FRAMEWORK=pytorch \
CUDA_HOME=/usr/local/cuda \
PATH=/usr/local/cuda/bin:${VENV}/bin:$PATH \
CPATH=${VENV}/lib/python3.12/site-packages/nvidia/cudnn/include:${VENV}/lib/python3.12/site-packages/nvidia/nccl/include \
NVTE_CUDA_ARCHS="90;120" \
${VENV}/bin/pip install . --no-build-isolation --no-cache-dir
```

> ⚠️ **S5 — CPATH is mandatory.** Without it, pip's isolated build cannot see the venv-installed cuDNN/NCCL headers and the compile dies on `cudnn.h: No such file or directory` **~10 minutes in**. `--no-build-isolation` + explicit `CPATH` are both required (`fp8_investigation_report.md:241-245`).

> 📌 **Note `NVTE_CUDA_ARCHS="90;120"` — not `121`.** That is verbatim from the committed recipe. sm_121 is binary-compatible with sm_120 cubins, so this works, but it means **TE has no sm_121-specific kernels at all** — which is exactly the terrain that `check_mxfp8_support()` refuses to enter. Do not "fix" this to 121; it would change what you are measuring.

Verify TE loads (needs `LD_LIBRARY_PATH` on **every** invocation):

```bash
PY_PKGS="${VENV}/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${PY_PKGS}/nvidia/cudnn/lib:${PY_PKGS}/nvidia/nccl/lib:${PY_PKGS}/torch/lib:${LD_LIBRARY_PATH:-}"

"${VENV}/bin/python" -c "
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling, DelayedScaling, Format
print('TE OK:', getattr(te,'__version__','installed'))"
```
> ⚠️ **S6.** Without `LD_LIBRARY_PATH`, `import transformer_engine` fails with `libcudnn.so.9: cannot open shared object file`. **Put the export in `~/.bashrc` now** so you cannot forget it mid-session.

---

## Phase 2 — Artifact C: capability probe (~1 min GPU) — **DO THIS FIRST**

Cheapest run, needs only the TE venv, and it is the single artifact that upgrades your strongest resume claim from *inferred* to *observed*. Run it the instant Phase 1.3 finishes — do not wait on Docker.

```bash
cd <repo-root>
mkdir -p reports/logs

"${VENV}/bin/python" - <<'PY' 2>&1 | tee reports/logs/fp8_capability_probe_sm121.txt
import torch, transformer_engine
import transformer_engine.pytorch as te
from transformer_engine.pytorch.fp8 import (
    check_mxfp8_support, check_fp8_block_scaling_support,
)
print("=== FP8 recipe capability probe — GB10 / DGX Spark ===")
print("device                        :", torch.cuda.get_device_name(0))
print("compute capability            :", torch.cuda.get_device_capability(0))
print("torch                         :", torch.__version__, "| cuda", torch.version.cuda)
print("transformer_engine            :", getattr(transformer_engine, "__version__", "?"))
print()
print("check_mxfp8_support()            =", check_mxfp8_support())
print("check_fp8_block_scaling_support()=", check_fp8_block_scaling_support())
print()
# Prove FP8 GEMMs execute at all, so a False above is a RECIPE gate and not a
# broken install. DelayedScaling is the recipe Accelerate silently falls back to.
from transformer_engine.pytorch import fp8_autocast
from transformer_engine.common.recipe import DelayedScaling, Format
lin = te.Linear(4096, 4096, bias=False).cuda().bfloat16()
x = torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16)
with fp8_autocast(enabled=True, fp8_recipe=DelayedScaling(margin=0, interval=1,
                                                         fp8_format=Format.HYBRID)):
    y = lin(x)
print("DelayedScaling FP8 GEMM        : PASS, out", tuple(y.shape))
try:
    from transformer_engine.common.recipe import MxFP8BlockScaling
    with fp8_autocast(enabled=True, fp8_recipe=MxFP8BlockScaling()):
        y = lin(x)
    print("MXFP8 FP8 GEMM                 : PASS (UNEXPECTED — TE may have added sm_121)")
except Exception as e:
    print("MXFP8 FP8 GEMM                 : FAILED as expected ->", type(e).__name__, e)
PY
```

**Expected** (`fp8_investigation_report.md:470-476`):
```
check_mxfp8_support()             = (False, 'MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet.')
check_fp8_block_scaling_support() = (True, '')
```

> 📌 If MXFP8 now returns `True`, TE has added sm_121 support since 2.14.1 — **that is a finding, not a failure.** Commit the log either way and note the TE version.

**Commit immediately — do not batch commits at the end of a paid session:**
```bash
git add reports/logs/fp8_capability_probe_sm121.txt
git commit -m "artifact: TE 2.14.1 FP8 recipe capability probe on GB10 sm_121

check_mxfp8_support() = (False, ...) / check_fp8_block_scaling_support() = (True, '')
captured live on device. Backs the MXFP8-unimplemented claim in
docs/research/fp8_investigation_report.md with an observed artifact."
```

---

## Phase 3 — Artifact B: reproduce the FP8 crash (~10 min GPU)

### 3.1 — Two blockers you must clear *before* launching

**Blocker 1 — the model in the config chain does not exist on a fresh box.**
`train_fp8.yaml` → `extends: train_toolmind.yaml` → `model.name: /home/.../outputs/merged_qwen3_blended_exp2_1`. That merged checkpoint was never committed. Override it with the env var `config.py:156` honours:

```bash
export BASE_MODEL=/home/team-a/Desktop/qwen3
```

**Blocker 2 — the training data does not exist either.** `.gitignore` excludes `*.jsonl` repo-wide, so `data/train/processed/train_with_toolmind_10k_perfectly_filtered.jsonl` (50,497 rows) is **not** in the repo. Build a stand-in from the one raw corpus that *is* committed:

```bash
cd <repo-root>
cp data/train/raw_disabled/toolace.jsonl data/train/raw/      # 36 MB, tracked in git
"${VENV}/bin/python" scripts/preprocess_data.py -c configs/base.yaml
wc -l data/train/processed/train.jsonl
```

> ⚠️ **S7 — fidelity caveat, state this in the commit message.** The original crash ran on the ToolMind blend at long context. ToolACE rows are shorter, so activation pressure is lower. **The amax double-update does not depend on sequence length** — it is driven by `te.checkpoint` recompute × `gradient_accumulation_steps=16` — so the traceback should still reproduce. But this is a *substitute* corpus and the commit must say so.

### 3.2 — Write the repro config

`train_fp8.yaml` pins `train_file` to the missing blend, so override it. **Only `gradient_accumulation_steps` matters for the crash**: the 20-step sanity gate passed at `gas=1` and was a false negative; production failed at `gas=16` (`fp8_investigation_report.md:121-122, 182`).

```bash
cat > configs/train_fp8_repro.yaml <<'YAML'
# train_fp8_repro.yaml — minimal reproduction of the sm_121 FP8 gradient explosion.
# Substitutes committed data + base weights for the uncommitted ToolMind blend and
# merged exp2 checkpoint. gas=16 is the load-bearing setting: gas=1 passes cleanly
# (the sanity gate's false negative), gas=16 triggers the amax double-update.
extends: train_fp8.yaml

run_name: fp8_repro_sm121
output_subdir: fp8_repro_sm121

model:
  name: /home/team-a/Desktop/qwen3
  attn_implementation: sdpa

data:
  train_file: "data/train/processed/train.jsonl"

train:
  max_steps: 12                    # crash landed at step 10 in run vdxiixl0
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 16  # DO NOT set to 1 — that is the false negative
  gradient_checkpointing: true     # DO NOT disable — it is the crash mechanism
  logging_steps: 1
  save_strategy: "no"
  eval_strategy: "no"
  report_to: []                    # no W&B on a metered box
YAML
```

### 3.3 — Launch

```bash
cd <repo-root>
export BASE_MODEL=/home/team-a/Desktop/qwen3
PY_PKGS="${VENV}/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${PY_PKGS}/nvidia/cudnn/lib:${PY_PKGS}/nvidia/nccl/lib:${PY_PKGS}/torch/lib:${LD_LIBRARY_PATH:-}"
mkdir -p reports/logs

# NOTE: .txt, not .log — `*.log` is gitignored and you would lose the artifact.
"${VENV}/bin/accelerate" launch \
  --config_file configs/accelerate_fp8_te.yaml \
  scripts/train.py --config configs/train_fp8_repro.yaml --resume none \
  2>&1 | tee reports/logs/fp8_crash_repro_sm121.txt
```

**What proves the claim.** The config requests MXFP8 (`accelerate_fp8_te.yaml:37 use_mxfp8_block_scaling: true`) yet the failure lands in DelayedScaling's amax accumulator. Grep for exactly that contradiction:

```bash
grep -nE "mixed_precision|mxfp8|MXFP8|DelayedScaling|reduce_and_update_fp8_tensors|amax|grad_norm|recompute_fn" \
  reports/logs/fp8_crash_repro_sm121.txt
```

Success looks like **either**:
- a traceback through `recompute_fn → reduce_and_update_fp8_tensors → torch.cat(amax_buffer)` (`fp8.py:287`), **or**
- `grad_norm` at 1e4–1e5 while the BF16 baseline is ~0.14 (a 250,000× ratio), with loss climbing 0.77 → 5.20.

Either one is the artifact. The first is stronger — it names the fallback recipe in the stack.

> ⚠️ **S8 — the crash may not reproduce, and that is itself informative.** Reasons: newer Accelerate raises instead of falling back; TE ≠ 2.14.1; ToolACE rows too short to trigger. **If it runs clean, capture the log anyway** and immediately run the diagnostic below to find out *which* recipe was actually installed:

```bash
"${VENV}/bin/python" - <<'PY'
# Which recipe does Accelerate ACTUALLY build from this yaml? This is the
# inference the investigation report never directly observed.
from accelerate.utils import FP8RecipeKwargs
import yaml, inspect
cfg = yaml.safe_load(open("configs/accelerate_fp8_te.yaml"))["fp8_config"]
print("yaml requests:", cfg)
import accelerate; print("accelerate:", accelerate.__version__)
from accelerate.utils import transformer_engine as te_utils
print(inspect.getsource(te_utils.apply_fp8_autowrap))
PY
```
That source dump shows the fallback branch verbatim and is a legitimate artifact on its own.

**Commit:**
```bash
git add reports/logs/fp8_crash_repro_sm121.txt configs/train_fp8_repro.yaml
git commit -m "artifact: FP8 crash reproduction on GB10 sm_121 (observed, not inferred)

accelerate_fp8_te.yaml requests use_mxfp8_block_scaling: true, yet the failure
lands in DelayedScaling's amax accumulator -> confirms the silent recipe
fallback. Substitutions vs the original run (uncommitted assets):
  - data : ToolACE (committed) instead of the ToolMind 50,497-row blend
  - model: base Qwen3-8B instead of merged_qwen3_blended_exp2_1
gas=16 + gradient_checkpointing=true preserved — these are the mechanism."
```

### 3.4 — Optional, ~12 lines, closes a real gap

`fp8_investigation_report.md` Appendix C documents a `RuntimeError` guard at `trainer.py:206-230` that **does not exist in the code** — `midterm_engineering_audit.md:70` already flags this, and the commit it cites (`eddda17`) is not a valid object in this repo. Adding it costs no GPU time and makes the doc true. Insert immediately before `apply_te_checkpoint_patch()` at `src/toolcall_lm/training/trainer.py:206`; the exact body is in Appendix C.

---

## Phase 4 — Artifact A: the missing headline benchmark (~6 min GPU)

Runs only after 1.2 finishes. **No dataset needed** — `perf_audit_bench.py:144-148` generates a synthetic fixed-shape batch with `torch.randint`, deliberately, to isolate compute from dataloader and padding effects. Model weights are the only external input.

Flags reproduce `perf_audit_sweep.sh:22` exactly (`--warmup 2 --timed 5`, engine defaults to `unsloth`):

```bash
cd <repo-root>
mkdir -p reports/logs runtime

docker run --rm --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=32g \
  -v "$(pwd):/workspace" -w /workspace \
  -v /home/team-a/Desktop/qwen3:/home/team-a/Desktop/qwen3:ro \
  -e PYTHONPATH=/workspace/src \
  toolcall-unsloth:latest \
  python scripts/perf_audit_bench.py \
    --model /home/team-a/Desktop/qwen3 \
    --quant nf4 --engine unsloth --gc true \
    --batch 4 --seq 8192 \
    --warmup 2 --timed 5 \
    --out runtime/perf_audit.jsonl --tag nf4_gc_b4 \
  > reports/logs/log_nf4_gc_b4.txt 2>&1

echo "exit=$?"
grep -E "RESULT|MEMGUARD" reports/logs/log_nf4_gc_b4.txt | tail -1
```

**Expected**, to match `perf_audit_dgx_spark.md:39`:
```
"step_s_median": ~54.49, "tokens_per_s": ~601, "peak_mem_gib": ~49.6, "model_mem_gib": ~7.9
```

> ⚠️ **T1 — do NOT uninstall torchao here.** `perf_audit_sweep4.sh:13` prefixes `pip uninstall -y torchao` only for the **BF16** arm (Unsloth's torchao≥0.16 gate blocks the 16-bit load path on the image's 0.14). The NF4 path does not need it. Adding it changes the environment relative to the committed comparison rows.

> ⚠️ **S9 — `--engine` defaults to `unsloth`, but pass it explicitly.** The 22%/45 GiB claim is *precisely* Unsloth-vs-HF at otherwise identical settings. A silent engine flip makes the number meaningless.

> ⚠️ **S10 — MEMGUARD, not OOM.** `perf_audit_bench.py:58-69` hard-kills with `os._exit(75)` when `MemAvailable` drops below 6 GiB, because on GB10 an OOM freezes the whole host instead of raising. **Exit 75 = memory guard, exit 137 = OOM-killer, neither is a crash bug.** At b4/8192/GC-on you should peak ~49.6 of ~119.6 GiB — nowhere near the floor. If you see the guard fire, something else is holding memory (re-check Phase 0.5).

> ⚠️ **S11 — one config per container, always.** The header comment at `perf_audit_bench.py:5-7` is explicit: peak unified memory is `MemTotal − min(MemAvailable)`, sampled at 5 Hz across the **whole process**. A second config in the same process inherits the first one's allocator high-water mark and reports garbage memory.

**Commit — `runtime/perf_audit.jsonl` needs `-f`** (`.gitignore` excludes `*.jsonl` repo-wide; `reports/logs/*.txt` is fine):

```bash
git add reports/logs/log_nf4_gc_b4.txt
git add -f runtime/perf_audit.jsonl
git commit -m "artifact: nf4_gc_b4 headline benchmark log (b4 x 8192, NF4, GC on, Unsloth)

Closes the one measured row in docs/research/perf_audit_dgx_spark.md:39 with no
committed log — perf_audit_sweep.sh:22 piped it through grep instead of tee.
This run is the denominator of the '22% faster / 45 GiB lighter than HF+PEFT'
claim (vs the committed reports/logs/log_nf4hf_gc_b4.txt)."
```

---

## Phase 5 — If GPU time remains

Ranked by value per minute.

1. **`group_by_length` A/B (~30 min).** The 848 s → 400 s / **2.12×** number is your strongest throughput claim and has **no committed artifact** — neither the two configs nor `runtime/ab_*.log`. `scripts/perf_audit_ab_gbl.sh` is committed; it needs the uncommitted exp5 blend, so it requires the same data substitution as Phase 3.1. **A full-pass A/B on identical rows is mandatory** — the partial-window version measured the flag *backwards* (`perf_audit_dgx_spark.md:190`). Budget the full pass or skip it; a short window is worse than no data.
2. **The supported FP8 recipes (~15 min).** `check_fp8_block_scaling_support()` returns `(True, '')`, and `Float8CurrentScaling` / `Float8BlockScaling` are both amax-free and therefore recompute-safe — but Accelerate's YAML cannot select them, and `scripts/fp8_recipe_bench.py` (cited in the report) **does not exist in this repo**. A direct `fp8_autocast(fp8_recipe=Float8BlockScaling())` micro-benchmark would turn "identified, not validated" into a measured result.
3. **`scripts/verify_bnb_sm121.py` (~2 min).** Committed, never executed — a prior attempt was blocked by a vLLM server hogging the GPU. Proves NF4 cubins genuinely execute on sm_121.

---

## Time budget

| Phase | Wall clock | GPU busy | Blocks on |
|---|---|---|---|
| 0 — pre-flight | 2 min | ~0 | — |
| 1.1 — model download | 10–25 min | 0 | network |
| 1.2 — Docker build | 45–90 min | 0 | CPU + network |
| 1.3 — venv + TE build | ~20 min | 0 | CPU (contends with 1.2) |
| 2 — **artifact C** | 1 min | 1 min | 1.3 |
| 3 — **artifact B** | 10 min | 10 min | 1.1 + 1.3 |
| 4 — **artifact A** | 6 min | 6 min | 1.1 + 1.2 |
| **Total GPU busy** | | **~17 min** | |

The session is **~90% build-and-download**. Everything in Phase 1 is GPU-idle, so if the instance bills by GPU-hour rather than wall-clock, front-load all three builds and the real cost is under 20 minutes.

## The one-page version

```bash
# 1. verify sm_121 -> STOP if not (12, 1)
# 2. background: model download + docker build
# 3. foreground: venv + TE source build (CPATH is mandatory)
# 4. artifact C: capability probe          -> commit
# 5. artifact B: FP8 crash repro (gas=16)  -> commit
# 6. artifact A: nf4_gc_b4 bench           -> commit (needs `git add -f` for the jsonl)
```

**Commit after every single artifact.** A session that ends unexpectedly with three uncommitted logs bought nothing.
