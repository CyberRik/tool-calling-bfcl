# Is `max_seq_length = 8192` Earning Its Cost? — Evidence-Based Audit

**Date:** 2026-06-15  **Model:** Qwen3-8B NF4 QLoRA (Unsloth) **Box:** DGX Spark GB10
**Scripts:** `scripts/analyze_seqlen_value.py`, `scripts/analyze_toolmind_behavior.py`,
`scripts/bucket_toolmind.py` **Related:** `perf_audit_dgx_spark.md`,
`EXP5_MULTITURN_AUDIT.md`, `dataset_mix_v2.md`

---

## TL;DR (this corrects an earlier draft)

- **8192 is justified — but only because ToolMind is genuinely deep recovery data, not despite it.** ToolMind is ~20% of rows but **~70% of training tokens and ~95% of attention compute**, and it forces the +49% gradient-checkpointing tax. The earlier instinct was to **cap to 4096** to reclaim ~31% wall-clock. **That was wrong.** Direct inspection of the 10k rows shows ToolMind is **100% multi-turn, p50=6 tool calls, and after a tool error the assistant re-calls a corrected tool 72% of the time** — i.e. it teaches the *exact* execution-recovery skill `EXP5_MULTITURN_AUDIT` flagged as missing. Capping to 4096 would truncate **83% of ToolMind rows**, shredding precisely the long recovery context that is the asset.
- **The right lever is PRUNE, not TRUNCATE.** ~**24.7% of ToolMind (2,474 rows) is poison**: 1,444 degenerate/loopy rows (calls>30 or ≥3 identical repeats; max 247 calls) and 1,030 "error-never-recovered" give-up rows. These both (a) sit in the long tail that drives the 8192 cost and (b) teach the loop / narrate-on-error failure modes we see at eval. Cutting them removes the bad behavior **and** trims the expensive tail **without** sacrificing recovery context.
- **Keep 8192. Keep `group_by_length=True` (measured 2.12×).** Recover time by pruning the 2,474 bad rows (see `dataset_mix_v2.md`), not by lowering the cap.

---

## 1. Where the training time actually goes

Per-source token lengths (real Qwen3 chat template, `enable_thinking=False`),
`scripts/analyze_seqlen_value.py`:

| source | rows | p50 | mean | max | **% of all tokens (≈time)** | % of attn (ΣL²) | %>8192 | %>4096 |
|---|---|---|---|---|---|---|---|---|
| **ToolMind** | 10,000 | **6,039** | **6,807** | 30,574 | **~70%** | **~95%** | 23.0% | 83.4% |
| base (xLAM) | 30,000 | ~500 | ~650 | 4,931 | ~20% | ~4% | 0% | <1% |
| clarify/abstain/stoploop | ~10,900 | ~970 | ~990 | 2,022 | ~10% | ~1% | 0% | 0% |

Whole blend (50,893 rows): p50=657, p95=8,160, p99=13,506, max=30,574, mean=1,870.

**Cap sensitivity over the blend** (token-weighted ≈ wall-clock saved):

| cap | rows truncated | tokens saved | attention saved |
|---|---|---|---|
| 6144 | 9.9% | 16.7% | 49.2% |
| 4096 | 16.7% | 31.1% | 71.1% |
| 2048 | 20.4% | 52.1% | 90.4% |

The entire long-context cost is ToolMind. The question is therefore **not** "is 8192
worth it in the abstract" but "is ToolMind's length buying us the skill we need?"

## 2. What ToolMind actually teaches (the reversal)

`scripts/analyze_toolmind_behavior.py` over all 10k rows:

- **100% multi-turn**, user-turns p50=6 (max 24); **tool calls/traj p50=6, mean 7.5, p90=13, max 247**. This is **deep**, not the "1–2 call shallow verbosity" an earlier audit assumed.
- **99.8% of tool results are structured JSON/dict** (raw `{"...": ...}`), not NL prose. **100% of trajectories contain `<think>`**.
- **12.0% of tool results look like errors**; after such an error the next assistant message is:
  - **recover (new tool call): 71.8%**
  - other text: 17.2%
  - narrate-error (text): 11.0%

Eyeballed examples confirm genuine recovery, e.g. result
`{"error":"Invalid parameter name 'materiakType'… Correct is 'materialType'"}` →
assistant immediately re-calls `findCompatibleMaterials(... materialType ...)`.
**This is the execution-recovery protocol `EXP5_MULTITURN_AUDIT` said was absent.**

> **Reconciliation with the prior audit.** The EXP5 audit's "26% recovery / teaches
> narrate-give-up" was **eval-time behavior of the trained model**, then mis-attributed
> to the ToolMind *data*. The data teaches recovery 72% of the time. The likely reason
> the skill didn't surface at eval: the ~25% poison subset (below) trains the opposite
> behavior and partially cancels the signal; secondary suspects are tool-result shape
> inconsistency across sources (ToolMind JSON-dict vs xLAM array-wrapped vs synth NL-prose)
> and `<think>` handling. These are testable — see `dataset_mix_v2.md §Validation`.

## 3. Signal vs poison inside ToolMind (`scripts/bucket_toolmind.py`)

| bucket | rows | % | verdict |
|---|---|---|---|
| deep multi-call, no error | 4,425 | 44.2% | **KEEP** |
| **teaches error-RECOVERY (gold)** | 2,216 | 22.2% | **KEEP** |
| shallow multi-turn (2–3 calls) | 885 | 8.8% | KEEP |
| **degenerate/loopy** (calls>30 or ≥3 identical repeats) | 1,444 | 14.4% | **CUT** |
| **error never recovered (give-up)** | 1,030 | 10.3% | **CUT** |
| | | | **KEEP 75.3% / CUT 24.7%** |

The two CUT buckets are exactly the failure modes we fight elsewhere: the loopy rows
teach the repetition that `synthetic_multiturn_stop_loop` exists to suppress; the
give-up rows teach narrate-on-error. They also concentrate in the long tail (the
247-call monsters are the most expensive rows), so cutting them reclaims time too.

## 4. Verdict & recommendation

1. **Keep `max_seq_length = 8192`.** It is paying for genuinely deep, recovery-bearing
   multi-turn data — the target capability. Do **not** cap to 4096/6144: that truncates
   83% / 24% of ToolMind and destroys recovery context for a one-time speed bump.
2. **Reclaim time by pruning, not truncating.** Drop the 2,474 poison rows. This removes
   bad behavior and trims the expensive long tail simultaneously. Exact token/time
   saving to be measured after the prune (estimate ~15–20% of total tokens, since the
   loopy rows skew longest); confirm with a re-run of `analyze_seqlen_value.py` on the
   pruned blend.
3. **Keep `group_by_length=True`** (measured 2.12×, `perf_audit_dgx_spark.md`). This is
   the real throughput lever and is orthogonal to the cap.
4. **Then** invest in *adding* recovery-dense data (not lengthening ToolMind) per
   `dataset_mix_v2.md`; that is what makes the 8192 budget compound.

**Net:** 8192 stays; the win is a cleaner ToolMind (−24.7% rows of poison) + `group_by_length`,
not a shorter cap. The earlier "cap to 4096" recommendation is **withdrawn** — it would
have thrown away the one dataset that teaches the skill we are missing.
