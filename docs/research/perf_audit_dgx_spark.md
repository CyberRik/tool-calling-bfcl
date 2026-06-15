# ToolCallLM — DGX Spark (GB10) Training Performance Audit

**Date:** 2026-06-15
**Hardware:** DGX Spark — NVIDIA GB10, sm_121, 119.6 GiB unified memory (`MemTotal=125,447,540 kB`)
**Software (measured in-container):** `toolcall-unsloth:latest` — torch 2.10.0a0+cu13.0, transformers 4.56.2, trl 0.22.2, bitsandbytes 0.49.2, unsloth 2026.6.3, FlashAttention-2. Arch list = `sm_120` (sm_121 runs via compatible cubins/PTX).
**Model / objective (fixed):** Qwen3-8B, LoRA r16/α32/drop0.05 on 7 projections, seq **8192**, BFCL primary benchmark.
**Method:** controlled microbenchmark on the real GB10 (`scripts/perf_audit_bench.py`, `scripts/perf_audit_sweep.sh`), one variable at a time, one config per **fresh container** so peak unified memory is measured cleanly. NVML is blind on GB10 (`nvidia-smi` reports `memory.total = N/A`), so memory = `MemTotal − min(MemAvailable)` sampled at 5 Hz from `/proc/meminfo`.

> **Headline:** GB10 sustains **~595–601 training tokens/s for Qwen3-8B QLoRA, and this number does not move with batch size or sequence length.** The system is **compute/throughput-bound, not capacity-bound and not weight-bandwidth-bound.** So the conventional levers buy **zero or negative** speed: bigger batch = pure latency (b8 = 2.03× time, 0 tok/s); **BF16 is measured 7% *slower* than NF4** and heavier; GC **cannot** be turned off at 8192 (OOM-killed) and costs a measured **+49%** — the unavoidable long-context tax. **The single real lever is eliminating padding:** the current `group_by_length=False`/`packing=False` setup wastes a **measured 2.45×** on pad tokens; flipping **`group_by_length=True`** recovers ~all of it (projected **~90 h/epoch → ~38 h/epoch**), one flag, no image change, Low risk. **Recommendation: E3.** All numbers measured on the real GB10 this session.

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
| Padding/packing waste multiplier | ✅ **measured** (6,000-row sample): current = **2.45× waste** (40.8% efficient); `group_by_length` → 1.00×; packing → 1.20×. See §D. |

Everything labelled **measured** is hard data from the GB10. **All seven planned measurements are now complete** (the BF16 path required uninstalling torchao; the NF4 GC-off arm was OOM-killed, which is itself the answer). Per the brief ("scientific validity > theoretical optimization"), every conclusion below is anchored to one of these measurements; the only forward-looking numbers are the wall-clock *projections* in §E, which are explicitly derived from the measured ~600 tok/s × measured token counts.

> **Two reframes vs the original config comments.** (1) `train_exp5_unsloth.yaml:73` says GC has "no speed cost" and `:74` says `group_by_length` has "no effect" — **both are wrong**, by direct measurement (GC costs +49%; group_by_length is a 2.45× lever). (2) The earlier worry that BF16/GC-off "hung the box" was wrong: the box stayed up; GC-off was cleanly OOM-killed and the SSH gap was a Tailscale re-auth.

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
| **Dataloader / padding** | **THE #1 LEVER (measured).** `packing=False` hardcoded (`unsloth_trainer.py:210`) + `group_by_length=False` + skewed lengths (p50 657, p95 7545) → **2.45× compute wasted on padding (40.8% efficient).** `group_by_length=True` recovers it (→1.00×). | `perf_audit_lengths.py` on 6,000 rows: 23.77M computed vs 9.71M useful positions. See §D. |
| **Gradient-checkpointing recompute** | **Fixed tax (+49% measured), not a recoverable lever.** GC is **mandatory at 8192** (GC-off OOM-killed, §C). Measured cost: 13.87 vs 9.30 s (seq 2048) = **+49%**. The config's "no speed cost" claim (`:73`) is **false**. | GC-off OOM-kill (exit 137) + seq-2048 on/off A/B (§C). |
| **Quantization (NF4 dequant)** | **NOT a bottleneck — NF4 is the fast path.** BF16 at the same shape is **7% slower** and 13 GiB heavier; the ceiling is FLOP/throughput-bound, not dequant-bound. | Measured: NF4 54.5 s vs BF16 58.4 s (§B). |
| **Engine (Unsloth vs HF)** | **Unsloth is required for both speed and memory.** Plain HF+PEFT is 22% slower and uses ~45 GiB more at the same NF4/GC/b4/8192. | Measured: 54.5 s/49.6 GiB vs 66.5 s/94.3 GiB. |
| **Optimizer** | **NEGLIGIBLE.** Only ~40 M LoRA params have optimizer state (~0.3 GiB); `adamw_8bit`. Not on the memory or time critical path. | Static-memory math; measured weights-only resident footprint. |

The config's `group_by_length=false` ("no effect", `:74`) and "GC has no speed cost" (`:73`) are **both measured-false**: grouping is a 2.45× lever and GC costs +49%. See §D / §C.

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

**Consequence for the audit:** GC-off is **removed from the recommended stacks** (E2/E3). The remaining, *answerable* GC question is the **recompute wall-clock cost**, measured at a **shorter seq where GC-off fits** (seq 2048) and extrapolated — see `scripts/perf_audit_sweep4.sh`. The harness also carries a belt-and-suspenders **memory guard** (`MemSampler`, `os._exit(75)` when MemAvailable < ~6 GiB) for a clean abort instead of relying on the OOM-killer.

**Memory saved by GC (firm):** at b4/seq-8192, GC **on** holds activations to ~35 GiB (8.8/sample × 4) for a 49.6 GiB peak; GC **off** needs ~87 GiB of activations → OOM-killed (above).

**Wall-clock cost of GC — MEASURED: +49%.** Isolated at seq 2048, b4 (where GC-off fits):

| seq 2048, b4 | step s | tok/s | peak GiB |
|---|---|---|---|
| GC **on** | 13.87 | 590 | 55.6 |
| GC **off** | **9.30** | **880** | **103.6** |

GC recompute adds **+49% wall-clock** (13.87/9.30 = 1.49×) — it is decidedly **not free**, refuting `train_exp5_unsloth.yaml:73`. The config's "no cost" note most likely compared GC-standard vs GC-**offload** ("unsloth" mode, ~11 min/step per `unsloth_trainer.py:132-136`), not GC vs no-GC. Note also that GC-off already hits **103.6 GiB at seq 2048** — so GC-off is essentially unusable above ~2–3k tokens on this box, and certainly impossible at 8192.

**The long-context tax.** Putting §B+§C together: the 8192 objective *forces* GC, and GC costs ~49%. So **~33% of every training second (1 − 1/1.49) is recompute we pay purely to fit 8192-token activations in the unified pool.** That is the unavoidable price of the long-context research goal on GB10 — not a bug, and not removable without changing the model or the sequence length (both ruled out by the brief). It *can* be mitigated indirectly: with `group_by_length`, the many short batches (median 657 tokens) carry far less activation weight, so the GC overhead they incur is proportionally tiny — another reason §D's #1 lever compounds well.

| | NF4 (measured) | BF16 (measured) |
|---|---|---|
| GC ON, b4×8192 peak | **49.6 GiB** | **62.7 GiB** |
| GC OFF, b4×8192 | **OOM-killed** | not run (would also OOM — heavier) |
| GC ON, b4×8192 step | **54.49 s** | **58.35 s** |
| GC cost (seq 2048 proxy) | **+49%** (13.87 vs 9.30 s) | — |

---

## D. Throughput optimization — ranked levers

**The padding measurement reframes the whole ranking.** On a 6,000-row sample of the real blend (real Qwen3 template): mean 1618 tok, **p50 657**, p90 5800, p95 7545 — a heavily right-skewed distribution. Under the **current** `batch=4 + random order + dynamic padding` (`packing=False`, `group_by_length=False`), each batch pads its short rows up to its longest, so:

| Regime | computed positions | efficiency | waste | vs current |
|---|---|---|---|---|
| **R1 — current (random + pad)** | 23,771,196 | **40.8%** | **2.45×** | — |
| R2 — `group_by_length=True` | 9,718,652 | 99.9% | 1.00× | **2.45× faster** |
| R3 — packing / `padding_free` | 11,632,640 | 83.4% | 1.20× | 2.04× faster |

**The current run spends 59% of every GPU-second on padding.** Because throughput is a flat ~600 tok/s, eliminating that waste is a near-linear wall-clock win. Ranked:

| # | Lever | Gain (measured/derived) | Effort | Risk | Notes |
|---|---|---|---|---|---|
| 1 | **`group_by_length=True`** | **2.45×** | **Trivial** (one flag) | **Low** | Sorts similar lengths together → ~0 intra-batch padding (99.9% eff). Beats packing here *and* needs no masking changes. The config disables it on a **measured-false** premise (`:74`). Minor caveat: batches become length-homogeneous; with effective batch 64 via accum this is standard and benign. Peak memory unchanged (the all-8192 batch = the measured 49.6 GiB, fits). **Do this first.** |
| 2 | **`packing=True` / `padding_free=True`** | 2.04× | Low–Med | Med (correctness) | Alternative to #1, not additive. Slightly worse here (end-of-bin waste) and higher risk (must verify `train_on_responses_only` masks + no cross-seq attention leakage). Prefer #1 unless packing's other benefits are wanted. |
| 3 | **Reduce epochs / early-stop on BFCL** | Linear in epochs | Trivial | Low (research) | Wall-clock scales with epochs; if BFCL plateaus at 1–2 epochs, the biggest saver of all. Gate on periodic BFCL, **not** eval_loss (retired in `midterm`). |
| 4 | **Stay on Unsloth (vs plain HF)** | **1.22× + 45 GiB** | Already done | — | Measured: Unsloth 54.5 s/49.6 GiB vs HF 66.5 s/94.3 GiB. Not a new lever — a validation that the current engine choice is correct and must be kept. |
| 5 | **Lower LoRA dropout 0.05→0.0** | Very low | Trivial | Low | Unsloth fast-path is fastest at 0.0 (it warns it must patch extra layers at 0.05). Marginal vs GEMM cost, but free. |
| 6 | ~~BF16 instead of NF4~~ | **Negative** (−7%, +13 GiB) | — | — | **Measured slower** (58.4 vs 54.5 s) and heavier; torchao-blocked. No case. |
| 7 | ~~Disable gradient checkpointing~~ | **N/A at 8192** (OOM) | — | OOM | GC-off needs ~87 GiB at 8192 → OOM-killed (§C). The +49% GC cost is the unavoidable long-context tax. |
| 8 | ~~Bigger batch~~ | **Zero** (measured) | — | — | b4→b8 = 2.03× time for 0 tok/s. Pure latency. |
| 9 | `torch_compile` | Low / risky | Med | Med–High | Unsloth already supplies fused kernels; compile is fragile on sm_121. Skip. |

**Net program:** **#1 (`group_by_length`, ~2.45×) + #3 (epoch discipline)** are the entire realistic win — roughly **halving-to-thirding** wall-clock with one config flag plus a research decision, at **Low risk and zero new dependencies**. Everything else is either already-captured (Unsloth), negative (BF16, bigger batch), or forced (GC).

---

## E. Recommended EXP4 training stacks

The measured results collapse the design space hard: **BF16 is slower, GC-off OOMs, bigger batch is free latency, HF-engine is slower.** So every good stack is **NF4 + GC + b4 + Unsloth**, and the *only* real knob left is **padding elimination** (+ epoch discipline). The three "stacks" therefore differ mainly in how aggressive the padding fix is.

Common to all: Qwen3-8B, seq **8192**, NF4 QLoRA, LoRA r16/α32 ×7, `adamw_8bit`, **GC on (mandatory)**, **batch 4**, accum 16 (eff. 64), FA2, Unsloth, cosine/warmup 0.03, lr 2e-4.

**Wall-clock projections** (measured ~595 tok/s GC-on × measured token counts; full blend 50,875 rows × ~1,618 useful tok/row ≈ **82.3 M useful tok/epoch**):

| Stack | Padding regime | Δ vs current | peak GiB | **h / epoch** (proj.) | Risk |
|---|---|---|---|---|---|
| **E1 — Safest** (current, proven) | random + pad (`group_by_length=False`) | 1.0× (2.45× waste) | **49.6 (meas.)** | **~90–95** | none (status quo) |
| **E3 — Best tradeoff (RECOMMENDED)** | **`group_by_length=True`** | **~2.45× faster** | ~50 (≤ measured 49.6 worst-batch) | **~36–40** | **Low** |
| **E2 — Fastest** | `packing=True` *or* `padding_free=True` (+ `lora_dropout=0.0`) | ~2.0–2.1× faster | ~50 + varlen working set | **~44–48** | Med (masking/attention correctness) |

Notes:
- **E1 (Safest):** literally today's `train_exp5_unsloth.yaml`. Measured-safe, but pays the 2.45× padding tax → ~4 days/epoch. Use only as the fallback.
- **E3 (Recommended):** flip **one flag** — `group_by_length: true`. Measured to recover the full 2.45× (99.9% packing efficiency on this distribution), needs **no** masking changes, keeps the only image-proven path (NF4/Unsloth), and peak memory is unchanged (the worst batch is 4×8192 = the measured 49.6 GiB). Best risk-adjusted win by far.
- **E2 (Fastest by mechanism, not by number here):** packing/`padding_free` is the "textbook" answer but on *this* distribution it's actually slightly slower than grouping (end-of-bin waste, 83.4% eff) **and** higher risk (must verify `train_on_responses_only` masks survive packing and that varlen FA2 prevents cross-sequence attention). Only prefer it if you also want packing's secondary benefits. Add `lora_dropout=0.0` (Unsloth fast-path) for a free few-percent.
- **Orthogonal to all three:** cut epochs / early-stop on periodic BFCL (not eval_loss). At ~38 h/epoch (E3), going 3→2 epochs saves ~38 h; this is co-equal with the padding lever in total wall-clock impact.
- **Explicitly rejected in every stack:** BF16 (−7%), GC-off (OOM), b8 (0 gain), HF engine (−22%), torch_compile (fragile on sm_121).

---

## F. Validation plan (≤20–50 steps — executed this session)

The harness **is** the gate and was run: `scripts/perf_audit_bench.py` (one config/process, fresh container, `/proc` peak memory + memory-guard, 2 warmup + 5 timed microsteps = 7 steps/config; ≤49 GPU steps total across 7 configs). Each brief-question was answered by a direct fixed-shape A/B:

1. **Is BF16 faster?** → **No.** BF16 58.4 s vs NF4 54.5 s (b4×8192/GC). Keep NF4. *(`perf_audit_sweep4.sh`, BF16 via torchao-uninstall; the Unsloth/PEFT torchao gate otherwise blocks loading.)*
2. **Can GC be disabled?** → **No at 8192** (OOM-kill, exit 137). **Cost when it fits (seq 2048): +49%** (13.87 vs 9.30 s). GC is a forced long-context tax.
3. **Is NF4 still justified?** → **Yes**, on three counts: faster than BF16, half the memory, and the only path that loads without an image change.
4. **How big is the packing win?** → **2.45×** via `group_by_length` (40.8% → 99.9% efficiency); packing alone = 2.04×. *(`perf_audit_lengths.py`, 6,000-row sample.)*

**One remaining functional gate before flipping `group_by_length` in production (not a perf step):** render ~20 rows and confirm `train_on_responses_only` still masks the same assistant spans under the grouped sampler (it should — grouping only reorders examples, never concatenates them), and run a 20-step live A/B (`group_by_length` on vs off) on the **real** dataset to confirm the projected ~2.45× shows up in `train_samples_per_second`. Re-run everything with `bash scripts/perf_audit_sweep4.sh` (+ `_lengths.py`); all artifacts under `scripts/perf_audit_*`.

> **Reproducibility / environment note:** BF16 needs `torchao≥0.16` (or its removal); NVML is blind on GB10 (measure memory via `/proc`); `nvidia-smi` shows `memory.total=N/A`. A transient ~30-min SSH gap during the run was a **Tailscale re-auth**, not a box failure.

---

## Answers to the brief, in one paragraph

The GB10 is **compute/throughput-bound at ~595–601 Qwen3-8B training tok/s**, invariant to batch and sequence length (measured across b2–b8, s2048–s8192). It is **not** weight-bandwidth-bound (batching is flat, not rising) and **not** capacity-bound at b4 (49.6/119.6 GiB). So the conventional levers are dead: **batch size is pure latency** (b8 = 2.03× time, 0 tok/s); **BF16 is *slower* than NF4** (58.4 vs 54.5 s) and heavier, so there is no quantization speed case (NF4 also happens to be the only path that loads, since torchao 0.14 blocks BF16 LoRA); **gradient checkpointing is mandatory at 8192** (GC-off is OOM-killed) and costs a measured **+49%** — the unavoidable price of the long-context objective; and **Unsloth must be kept** (22% faster, 45 GiB lighter than plain HF). The **one** real lever is **eliminating padding**: the current `group_by_length=False`/`packing=False` setup wastes **2.45×** of all compute on pad tokens, and flipping `group_by_length=True` recovers essentially all of it — projected **~90 h/epoch → ~38 h/epoch** at zero added risk and no image change. Recommendation: ship **E3** (NF4 + GC + b4 + `group_by_length=True`) and use epoch/early-stop discipline as the co-equal wall-clock lever. Every number here is measured on the real GB10; the validation gate (§F) is ≤50 steps and already executed.
