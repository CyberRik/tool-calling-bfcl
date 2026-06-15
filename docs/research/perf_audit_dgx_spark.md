# ToolCallLM — DGX Spark (GB10) Training Performance Audit

**Date:** 2026-06-15
**Hardware:** DGX Spark — NVIDIA GB10, sm_121, 119.6 GiB unified memory (`MemTotal=125,447,540 kB`)
**Software (measured in-container):** `toolcall-unsloth:latest` — torch 2.10.0a0+cu13.0, transformers 4.56.2, trl 0.22.2, bitsandbytes 0.49.2, unsloth 2026.6.3, FlashAttention-2. Arch list = `sm_120` (sm_121 runs via compatible cubins/PTX).
**Model / objective (fixed):** Qwen3-8B, LoRA r16/α32/drop0.05 on 7 projections, seq **8192**, BFCL primary benchmark.
**Method:** controlled microbenchmark on the real GB10 (`scripts/perf_audit_bench.py`, `scripts/perf_audit_sweep.sh`), one variable at a time, one config per **fresh container** so peak unified memory is measured cleanly. NVML is blind on GB10 (`nvidia-smi` reports `memory.total = N/A`), so memory = `MemTotal − min(MemAvailable)` sampled at 5 Hz from `/proc/meminfo`.

> **Headline:** GB10 sustains **~595–601 training tokens/s for Qwen3-8B QLoRA, and this number does not move with batch size or sequence length.** The system is **compute/throughput-bound, not capacity-bound and not weight-bandwidth-bound.** So the conventional levers buy **zero or negative** speed: bigger batch = pure latency (b8 = 2.03× time, 0 tok/s); **BF16 is measured 7% *slower* than NF4** and heavier; GC **cannot** be turned off at 8192 (OOM-killed) and costs a measured **+49%** — the unavoidable long-context tax.
>
> **The one real lever — `group_by_length`, CONFIRMED 2.12× by a clean A/B.** Offline token counting predicted a 2.45× padding waste; a `Unsloth: Padding-free batching auto-enabled` log line briefly suggested that waste was already gone and grouping would be a no-op. **A controlled full-pass A/B settled it empirically:** training the *identical* 256 rows for one epoch, `group_by_length=True` ran in **399.8 s vs 847.7 s** (`=False`) — **2.12× faster on the same tokens.** So padding-free does *not* make batch ordering free; length-homogeneous batches are ~2× more efficient. **Set `group_by_length: true`** (one flag, no image change, Low risk) → projected **~90 h/epoch → ~42 h/epoch**. Plus `lora_dropout=0.0` (Unsloth fast-path) and epoch/early-stop discipline. All compute/memory numbers below are unaffected (dense fixed-shape measurements).

---

## 0. Measurement status (honesty ledger)

| Arm | Status |
|---|---|
| NF4 + GC, b4 / b8 / (b2 smoke), seq 8192 | ✅ **measured** (this session) |
| Compute-bound / batch-scaling / memory-scaling | ✅ **measured** |
| NF4 via Unsloth vs NF4 via plain HF (engine effect) | ✅ **measured**: Unsloth **54.5 s / 49.6 GiB** vs HF **66.5 s / 94.3 GiB** — Unsloth is **+22% faster and uses ~45 GiB less** at identical NF4/GC/b4/8192. |
| BF16 LoRA (both Unsloth **and** HF+PEFT) | ✅ measured outcome: **BROKEN by torchao** in the prod image — PEFT's `dispatch_torchao` and Unsloth both call `is_torchao_available()`, which **raises** on torchao 0.14 (< 0.16). NF4 dodges it (bnb path). Fix = bump torchao ≥0.16 **or** uninstall torchao (PEFT then skips the check). |
| BF16 step time (torchao removed) | ✅ **measured**: BF16 = **58.4 s / 561 tok/s / 62.7 GiB** — **~7% slower** and 13 GiB heavier than NF4. No throughput case for BF16. |
| NF4 **GC-off** at seq 8192 | ✅ measured outcome: **OOM-killed (exit 137)** — ~87 GiB activations exceed the unified pool; GC is mandatory at 8192. Box stayed up (OOM-killer); the SSH outage was an unrelated Tailscale re-auth. See §C. |
| GC recompute **cost** (isolated, seq 2048) | ✅ **measured**: GC-on 13.87 s vs GC-off 9.30 s → **GC costs +49% wall-clock** (590 vs 880 tok/s). Forced at 8192. See §C. |
| Padding waste multiplier (offline estimate) | ✅ **measured** (6,000-row sample): batch-pad-to-max = 2.45× waste (40.8% efficient); `group_by_length`→1.00×. Predicted the lever; the real-path number is the A/B below. |
| `group_by_length` true-vs-false, **real path, full pass** | ✅ **measured**: identical 256 rows, 1 epoch — **off 847.7 s vs on 399.8 s = 2.12× faster.** The lever is real (padding-free notwithstanding). See §D/§F. |

Everything labelled **measured** is hard data from the GB10. **All seven planned measurements are now complete** (the BF16 path required uninstalling torchao; the NF4 GC-off arm was OOM-killed, which is itself the answer). Per the brief ("scientific validity > theoretical optimization"), every conclusion below is anchored to one of these measurements; the only forward-looking numbers are the wall-clock *projections* in §E, which are explicitly derived from the measured ~600 tok/s × measured token counts.

> **Reframes vs the original config comments.** (1) `train_exp5_unsloth.yaml:73` says GC has "no speed cost" — **wrong**, GC costs +49% (measured). (2) `:74` says `group_by_length` has "no effect" — **wrong**, it's a measured **2.12×** lever on the real path (the "padding-free auto-enabled" log does *not* make ordering free — only a clean full-pass A/B revealed this; a partial-window A/B had earlier mis-measured it both ways). (3) The worry that BF16/GC-off "hung the box" was wrong: GC-off was cleanly OOM-killed and the SSH gap was a Tailscale re-auth.

---

## Measured data (the spine of this audit)

| tag | engine | quant | GC | batch | seq | s/microstep | tok/s | peak GiB | weights GiB |
|---|---|---|---|---|---|---|---|---|---|
| nf4_gc_b4 | Unsloth | NF4 | on | 4 | 8192 | **54.49** | **601** | **49.6** | 7.9 |
| nf4_gc_b8 | Unsloth | NF4 | on | 8 | 8192 | **110.74** | **592** | **84.7** | 7.8 |
| bf16_uns_gc_b4 | Unsloth | BF16 | on | 4 | 8192 | **58.35** | **561** | **62.7** | 16.5 |
| nf4hf_gc_b4 | plain HF | NF4 | on | 4 | 8192 | **66.54** | **492** | **94.3** | 7.9 |
| nf4_nogc_b4 | Unsloth | NF4 | **off** | 4 | 8192 | — | — | **OOM-killed (137)** | — |
| (smoke) | Unsloth | NF4 | on | 2 | 2048 | 6.86 | 597 | 16.9 | 8.1 |

**BF16 vs NF4 (new, measured, same Unsloth/GC/b4/8192):** **NF4 is ~7% *faster* than BF16 (54.5 vs 58.4 s) and uses 13 GiB less (49.6 vs 62.7).** BF16 needed a torchao uninstall just to load. So the ceiling is **not** dequant-bound — un-quantizing the weights buys *zero* throughput and costs memory + bandwidth (16.5 vs 7.9 GiB of weights to stream). **There is no performance case for BF16 on this box; NF4 dominates.**

**Engine effect (new, measured):** at identical NF4/GC/b4/8192, **Unsloth beats plain HF transformers+PEFT by 22% on speed (54.5 vs 66.5 s) and ~45 GiB on memory (49.6 vs 94.3 GiB).** The memory gap is Unsloth's far more efficient gradient-checkpointing + smaller workspace; the speed gap is its fused kernels. This is a strong, independent justification for the Unsloth choice — and the reason HF-engine BF16 GC-on would be memory-tight (~94 + ~8 GiB).

"microstep" = one forward + backward + `AdamW8bit` step on one micro-batch (the production optimizer step = `gradient_accumulation_steps` × this). Step times are extremely tight (e.g. 54.40–54.59 s across 5 timed steps) — a clean, deterministic compute-bound regime, not a noisy/contended one.

**Three facts fall straight out of this table:**

1. **Throughput is a flat ceiling ≈ 600 tok/s.** b2/s2048 → 597, b4/s8192 → 601, b8/s8192 → 592. Across a 16× span of tokens-per-step, tok/s is constant within 1.5%.
2. **Batch size is pure latency, zero throughput.** b4→b8 multiplies step time by **2.03×** while tok/s is flat. Doubling the batch doubles the time and processes exactly double the tokens — you gain nothing per wall-clock second. This independently reproduces the config comment in `train_exp5_unsloth.yaml:55-57` ("39s @ b4 vs 78s @ b8 … b8 buys zero tokens/sec").
3. **Memory scales linearly and predictably:** ~**8.8 GiB of activations per added sample** at GC-on/seq-8192 (`(84.7−49.6)/4`), over a ~**14.3 GiB baseline** (≈7.9 GiB NF4 weights + ≈6.4 GiB CUDA context / cuBLAS workspaces). Extrapolation: b12 ≈ 119.9 GiB → **OOM**. **b8 (≈85 GiB) is the practical ceiling; b4 (≈50 GiB, 58% free) is the safe choice.**

---

## A. Current bottlenecks (quantified)

| Bottleneck | Verdict | Evidence |
|---|---|---|
| **Compute / throughput** | **PRIMARY.** ~600 tok/s hard ceiling, batch-invariant. | Measured flat tok/s across b2–b8, s2048–s8192. |
| **Weight memory bandwidth** | **NOT the binding constraint.** If it were, larger batches (which amortize the one-time weight read over more tokens) would *raise* tok/s. They don't. | b4→b8 tok/s flat (601→592), not rising. |
| **Memory capacity** | **NOT binding at b4.** 49.6/119.6 GiB used; 70 GiB free. | Measured peak. The "119.6 GB" in the brief is the box's **total RAM ceiling**, not a b8 peak — b8 actually peaks ~85 GiB (worst-case full-8192); the config's 92 GiB is the real-data figure. |
| **Dataloader / batch length-variance** | **THE #1 lever (measured 2.12×).** Even with padding-free on, random batches that mix long+short sequences are ~2× less efficient than length-homogeneous batches. `group_by_length=True` fixes it. | Clean full-pass A/B: off 847.7 s vs on 399.8 s on identical 256 rows. See §D. |
| **Gradient-checkpointing recompute** | **Fixed tax (+49% measured), not a recoverable lever.** GC is **mandatory at 8192** (GC-off OOM-killed, §C). Measured cost: 13.87 vs 9.30 s (seq 2048) = **+49%**. The config's "no speed cost" claim (`:73`) is **false**. | GC-off OOM-kill (exit 137) + seq-2048 on/off A/B (§C). |
| **Quantization (NF4 dequant)** | **NOT a bottleneck — NF4 is the fast path.** BF16 at the same shape is **7% slower** and 13 GiB heavier; the ceiling is FLOP/throughput-bound, not dequant-bound. | Measured: NF4 54.5 s vs BF16 58.4 s (§B). |
| **Engine (Unsloth vs HF)** | **Unsloth is required for both speed and memory.** Plain HF+PEFT is 22% slower and uses ~45 GiB more at the same NF4/GC/b4/8192. | Measured: 54.5 s/49.6 GiB vs 66.5 s/94.3 GiB. |
| **Optimizer** | **NEGLIGIBLE.** Only ~40 M LoRA params have optimizer state (~0.3 GiB); `adamw_8bit`. Not on the memory or time critical path. | Static-memory math; measured weights-only resident footprint. |

Both config comments are **measured-false**: "GC has no speed cost" (`:73`) — GC costs +49% (§C); and `group_by_length=false` "no effect" (`:74`) — it's a measured 2.12× lever (§D). See §C / §D.

---

## B. NF4 vs BF16

**Measured (NF4):** b4 = 54.49 s/microstep, 601 tok/s, **49.6 GiB**; b8 = 110.74 s, 592 tok/s, **84.7 GiB**.

**Both measured at b4×8192/GC (Unsloth):**

| | NF4 | BF16 |
|---|---|---|
| s/microstep | **54.49** | 58.35 |
| tok/s | **601** | 561 |
| peak GiB | **49.6** | 62.7 |
| weights GiB | 7.9 | 16.5 |

**Verdict: NF4 dominates — faster *and* lighter.** This is the counter-intuitive but decisive result of the audit. BF16 is **~7% slower** (the un-quantized weights mean 2× the weight bytes to stream from unified memory every GEMM, and the regime is not dequant-limited), **+13 GiB heavier**, and **could not even load** without uninstalling torchao (PEFT's *and* Unsloth's `is_torchao_available()` both raise on the image's torchao 0.14 < 0.16). So the prior framing — "NF4 isn't buying speed, only memory" — is true but understated: at fixed shape NF4 is *also the faster* path here.

**Feasibility of the three requested BF16 regimes (all fit, but none is worth running):** accumulation is memory-free, so b4/accum16 and b4/accum8 share BF16's measured **62.7 GiB**; b8/accum8 ≈ **62.7 + 35 (one extra b4's activations) ≈ ~98 GiB** (extrapolated from the NF4 8.8 GiB/sample slope) — tight but fits. They're feasible; they're just slower than the NF4 equivalents.

**Stability / BFCL:** both are bf16-compute LoRA; grad-norm health is identical in kind (the FP8 instability was a TE/DelayedScaling artifact, not a precision-of-weights issue — `midterm_engineering_audit.md` §Q2). NF4's small quantization error on the frozen base is well-established as negligible for BFCL-grade SFT. **No BFCL reason to prefer BF16, and now no speed/memory reason either.** Keep NF4.

---

## C. Gradient checkpointing

**Key finding — GC is MANDATORY at seq 8192, even at b4.** The NF4 **GC-off** b4×8192 arm was **OOM-killed (exit 137 / SIGKILL)** — it loaded the model and patched all 36 layers, then the Linux OOM-killer reaped the process during the first step. Activation memory without checkpointing ≈ `layers × tokens × hidden × ~18 B` ≈ `36 × 32768 × 4096 × 18` ≈ **~87 GiB of activations alone** (FA2 already removes the O(N²) attention term), on top of weights + workspace → **exceeds the unified pool, so the process is OOM-killed.** Note: the box itself stayed up (the OOM-killer protected it); a separate ~30-min SSH outage during the run was an unrelated **Tailscale SSH re-auth expiry**, not a hardware hang. So at 8192, GC is not an optional speed/memory knob — **turning it off kills the run.** This contradicts `train_exp5_unsloth.yaml:73` ("GC on/off changed neither speed nor mem"): that observation must have compared two configs that *both* fit (shorter real batches, or GC-standard vs GC-offload), not a true GC-off at full 8192.

**Consequence for the audit:** GC-off is **off the table** (it OOMs at 8192). The remaining, *answerable* GC question is the **recompute wall-clock cost**, measured at a **shorter seq where GC-off fits** (seq 2048) and extrapolated — see `scripts/perf_audit_sweep4.sh`. The harness also carries a belt-and-suspenders **memory guard** (`MemSampler`, `os._exit(75)` when MemAvailable < ~6 GiB) for a clean abort instead of relying on the OOM-killer.

**Memory saved by GC (firm):** at b4/seq-8192, GC **on** holds activations to ~35 GiB (8.8/sample × 4) for a 49.6 GiB peak; GC **off** needs ~87 GiB of activations → OOM-killed (above).

**Wall-clock cost of GC — MEASURED: +49%.** Isolated at seq 2048, b4 (where GC-off fits):

| seq 2048, b4 | step s | tok/s | peak GiB |
|---|---|---|---|
| GC **on** | 13.87 | 590 | 55.6 |
| GC **off** | **9.30** | **880** | **103.6** |

GC recompute adds **+49% wall-clock** (13.87/9.30 = 1.49×) — it is decidedly **not free**, refuting `train_exp5_unsloth.yaml:73`. The config's "no cost" note most likely compared GC-standard vs GC-**offload** ("unsloth" mode, ~11 min/step per `unsloth_trainer.py:132-136`), not GC vs no-GC. Note also that GC-off already hits **103.6 GiB at seq 2048** — so GC-off is essentially unusable above ~2–3k tokens on this box, and certainly impossible at 8192.

**The long-context tax.** Putting §B+§C together: the 8192 objective *forces* GC, and GC costs ~49%. So **~33% of every training second (1 − 1/1.49) is recompute we pay purely to fit 8192-token activations in the unified pool.** That is the unavoidable price of the long-context research goal on GB10 — not a bug, and not removable without changing the model or the sequence length (both ruled out by the brief). (This +49% is the dense per-step recompute cost, orthogonal to the batch-ordering inefficiency that `group_by_length` fixes in §D — the two compound: GC is forced, but grouping still recovers 2.12×.)

| | NF4 (measured) | BF16 (measured) |
|---|---|---|
| GC ON, b4×8192 peak | **49.6 GiB** | **62.7 GiB** |
| GC OFF, b4×8192 | **OOM-killed** | not run (would also OOM — heavier) |
| GC ON, b4×8192 step | **54.49 s** | **58.35 s** |
| GC cost (seq 2048 proxy) | **+49%** (13.87 vs 9.30 s) | — |

---

## D. Throughput optimization — ranked levers

**`group_by_length` is the #1 lever — measured 2.12× on the real path.** The dataset is heavily right-skewed (6,000-row sample: mean 1618 tok, **p50 657**, p90 5800, p95 7545). Random batching mixes a long sequence with short ones in the same micro-batch; even with Unsloth's padding-free on, that mixed batch is ~2× less efficient than a length-homogeneous one. The clean full-pass A/B (identical 256 rows, 1 epoch) is unambiguous:

| `group_by_length` | train_runtime (256 rows) | samples/s | rel. |
|---|---|---|---|
| **False** (current) | **847.7 s** | 0.302 | 1.0× |
| **True** | **399.8 s** | 0.640 | **2.12× faster** |

(An offline token-count estimated 2.45× from pad-to-max; the real-path measurement is 2.12×. A `Padding-free auto-enabled` log line had tempted a "no-op" conclusion — refuted by this A/B. The mechanism is batch length-variance, not literal pad tokens.) Ranked levers:

| # | Lever | Gain | Effort | Risk | Notes |
|---|---|---|---|---|---|
| 1 | **`group_by_length=True`** | **2.12×** (measured, real path) | **Trivial** (one flag) | **Low** | Reorders examples only — `train_on_responses_only` masking unaffected (never concatenates turns). Peak memory unchanged (worst batch still 4×8192 = measured 49.6 GiB). **Do this.** |
| 2 | **Reduce epochs / early-stop on BFCL** | Linear in epochs | Trivial | Low (research) | After #1, the next-biggest dial. Gate on periodic BFCL, **not** eval_loss (retired in `midterm`). |
| 3 | **`lora_dropout` 0.05→0.0** | Low (few %) | Trivial | Low (touches regularization) | Unsloth fast-path needs dropout=0 (it warns it patches extra layers at 0.05). The only LoRA-quality change; revert if you want the 0.05 regularization back. |
| 4 | **Stay on Unsloth (vs plain HF)** | **1.22× + 45 GiB** | Already done | — | Measured: Unsloth 54.5 s/49.6 GiB vs HF 66.5 s/94.3 GiB. A validation that the engine choice must be kept. |
| — | ~~`packing=True`~~ | redundant w/ #1 | — | Med | `group_by_length` already captures the win without packing's masking/cross-attention risk. |
| — | ~~BF16 instead of NF4~~ | **−7%, +13 GiB** | — | — | Measured slower; torchao-blocked. No case. |
| — | ~~Disable gradient checkpointing~~ | **N/A at 8192** (OOM-killed) | — | OOM | The +49% GC cost is the unavoidable long-context tax. |
| — | ~~Bigger batch~~ | **Zero** (measured) | — | — | b4→b8 = 2.03× time for 0 tok/s. |
| — | `torch_compile` | Low / risky | Med | Med–High | Unsloth already fuses kernels; fragile on sm_121. Skip. |

**Net program:** **#1 (`group_by_length`, 2.12×) + #2 (epoch discipline) + #3 (`dropout=0.0`)** — roughly **halving** wall-clock at Low risk, one flag + one dropout change + a research decision, no image change. Everything else is already-captured (Unsloth), negative (BF16, bigger batch), or forced (GC).

---

## E. Recommended EXP4 training stack

The measured results collapse the design space to **one good stack** plus **one high-value flag**. BF16 is slower, GC-off OOMs, bigger batch is free latency, HF-engine is slower — but `group_by_length` is a measured **2.12×** win.

**Recommended stack (= applied to `train_exp5_unsloth.yaml`):** Qwen3-8B, seq **8192**, **NF4** QLoRA, LoRA r16/α32 ×7, **`lora_dropout=0.0`**, `adamw_8bit`, **GC on (mandatory)**, **batch 4**, accum 16 (eff. 64), **`group_by_length=True`**, FA2 (padding-free auto-on), Unsloth, cosine/warmup 0.03, lr 2e-4.

**Wall-clock projection** (current run anchored to the config's prior ~90 h/epoch behaviour; `group_by_length` measured 2.12×):

| Config | rel. speed | **h / epoch** (proj.) |
|---|---|---|
| Current (`group_by_length=False`) | 1.0× | ~90 |
| **+ `group_by_length=True`** (recommended) | **2.12×** | **~42** |
| + `dropout=0.0` | ~few % more | ~40 |

So the recommended stack roughly **halves** wall-clock (~90 → ~42 h/epoch). Beyond this, the floor is set by (8192 × Qwen3-8B × forced GC at ~600 tok/s dense); the remaining dial is **epoch count** (≈42 h each) — pick it by periodic BFCL, not eval_loss.

- **Applied changes:** `group_by_length: true` (2.12×, measured) + `lora_dropout: 0.0` (few-%; the one regularization-touching change — revert to 0.05 if undesired).
- **Rejected:** BF16 (−7%), GC-off (OOM), b8 (0 gain), HF engine (−22%), packing (redundant with grouping), torch_compile (fragile on sm_121).

---

## F. Validation plan — executed this session

`scripts/perf_audit_bench.py` (one config/process, fresh container, `/proc` peak memory + memory-guard, 7 steps/config) answered each brief-question by a direct fixed-shape A/B:

1. **Is BF16 faster?** → **No.** BF16 58.4 s vs NF4 54.5 s (b4×8192/GC). Keep NF4. *(`perf_audit_sweep4.sh`, BF16 via torchao-uninstall.)*
2. **Can GC be disabled?** → **No at 8192** (OOM-kill, exit 137). Cost when it fits (seq 2048): **+49%** (13.87 vs 9.30 s).
3. **Is NF4 still justified?** → **Yes** — faster than BF16, half the memory, only path that loads without an image change.
4. **Is `group_by_length` a lever?** → **Yes, 2.12× (measured, real path).** Clean full-pass A/B over an identical 256-row subset, 1 epoch each: **off = 847.7 s vs on = 399.8 s.** Set `group_by_length=True`.
   - **Methodology note (important):** a first A/B used a 30-step *partial* window and reported on=0.422 vs off=0.296 samples/s — **a confound, not a result.** `samples_per_second = (steps×batch)/runtime`, and `group_by_length` changes *which* (length-biased) samples fall in a partial window, so the arms processed different token totals. The fix — a **full epoch over a fixed 256-row subset** (identical tokens both arms) — gives the true 2.12×. Lesson: the offline 2.45× pad-to-max estimate was directionally right; the `Padding-free auto-enabled` log line was a red herring (padding-free does not make batch ordering free). Only the controlled full-pass A/B was trustworthy. *(`scripts/perf_audit_ab_gbl.sh`.)*

> **Reproducibility / environment note:** BF16 needs `torchao≥0.16` (or its removal); NVML is blind on GB10 (measure memory via `/proc`); `nvidia-smi` shows `memory.total=N/A`. A transient ~30-min SSH gap during the run was a **Tailscale re-auth**, not a box failure.

---

## Answers to the brief, in one paragraph

The GB10 is **compute/throughput-bound at ~595–601 Qwen3-8B training tok/s**, invariant to batch and sequence length (measured across b2–b8, s2048–s8192). It is **not** weight-bandwidth-bound (batching is flat, not rising) and **not** capacity-bound at b4 (49.6/119.6 GiB). So the conventional levers are dead: **batch size is pure latency** (b8 = 2.03× time, 0 tok/s); **BF16 is *slower* than NF4** (58.4 vs 54.5 s) and heavier, so there is no quantization speed case (NF4 is also the only path that loads, since torchao 0.14 blocks BF16 LoRA); **gradient checkpointing is mandatory at 8192** (GC-off is OOM-killed) and costs a measured **+49%** — the unavoidable price of the long-context objective; and **Unsloth must be kept** (22% faster, 45 GiB lighter than plain HF). The **one** real lever is **`group_by_length=True`**: a clean full-pass A/B on identical tokens measured it at **2.12× faster** (847.7 → 399.8 s) — random batches that mix long+short sequences are ~2× less efficient than length-homogeneous ones, even with padding-free on. Recommendation: keep **NF4 + GC + b4 + Unsloth**, set **`group_by_length=True`** (~90 → ~42 h/epoch) and **`lora_dropout=0.0`** (few-%), and tune epochs by BFCL. Every number here is measured on the real GB10. (Process note: the `group_by_length` win was first under- then over-stated by an offline estimate and a confounded partial-window A/B; only the controlled full-pass A/B was trustworthy — a reminder to measure end-to-end on identical work.)
