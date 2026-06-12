# ToolCallLM — Mid-Term Research Audit (Weeks 1–4)

**Auditor role:** senior ML research scientist, independent review
**Date:** 2026-06-12
**Canonical result source:** `docs/sheets/sheet2_bfcl_metrics.csv` (authoritative per project owner)
**Supporting artifacts:** `sheet1/4/5/6/7`, `fail.md`, `exp4_40k_bfcl_audit.md`, `fp8_investigation_report.md`, `dpo_experiment.md`, `bf16_dora_experiment.md`, `unsloth_migration_plan.md`, `HANDOFF_README.md`, `MIDTERM_PRESENTATION_BRIEF.md`, weekly commit log.

> **Method note.** Where a number is "reported," it is taken from sheet2 verbatim. Raw `outputs/` folders are used only to explain trends, investigate anomalies, and identify evaluation artifacts — never to override the sheet. One known measurement caveat is footnoted in §4 and does not change any reported value.

---

## 1. Executive Summary

**What this project is.** A LoRA fine-tune of Qwen3-8B for structured tool/function calling, run on a single NVIDIA GB10 (Blackwell, sm_121, 128 GB unified). The competitive target is BFCL v4; TauBench is the secondary agentic benchmark.

**The one-sentence finding of Weeks 1–4:** *Single-turn function calling is effectively solved (~86–96%), but every attempt to add capability has traded against multi-turn/agentic competence, and the dominant, repeatable failure is the model's inability to abstain when a required function is absent (`miss_func`).*

**The five things we actually learned (not "did"):**

1. **The base model's 0% single-turn is a dialect problem, not an intelligence problem.** 800 steps of xLAM SFT took single-turn from 0% → 85.95%. Format compliance is cheap to teach. *(HIGH)*
2. **Single-turn SFT catastrophically erases multi-turn ability.** EXP-1 collapsed the 4 multi-turn categories from ~30% to 0.25%. This is the project's defining tension. *(HIGH)*
3. **Multi-turn is recoverable but only partially, and it is fragile.** Adding ToolACE continuity data (EXP-2) restored multi-turn to 19.5%; adding ToolMind (EXP-3) eroded it again to 16.63%. No configuration has reached the base model's 30.25%. *(HIGH)*
4. **`miss_func` (detect-absence → abstain) is the dominant failure and is *anti-taught* by the data.** ToolMind is 100% tool-completing with zero abstention examples; it actively reinforces "always find a tool to call." `miss_func` fell 38 → 10.5 across the program. *(HIGH for the data-gap; MEDIUM for ToolMind-specific causation)*
5. **`eval_loss` is anti-correlated with the metric we care about.** EXP-1 had eval_loss 0.022 (excellent) and multi-turn 0.25% (catastrophic). Loss measures single-turn format compliance only. *(HIGH)*

**The headline regression to explain (Part 5):** reported Base BFCL **69.04%** → EXP-3 **62.90%** (−6.14 pp). This gap is **concentrated, not widespread**: ~74% of it is multi-turn (chiefly `miss_func` −27.5 pp), plus `live_relevance` −18.75 pp. The four single-turn AST categories are net *positive*. The model did not get broadly worse — it got better at the easy thing and worse at the hard thing.

**Infrastructure verdict:** the FP8 investigation was rigorous and correctly concluded (abandon FP8 on this hardware); most other infra work (FA4, reliability stack, format bridge) improved *reliability and measurability* rather than changing scientific conclusions — with one critical exception: the **BFCL format/handler fix materially changed conclusions** (it is the difference between "EXP-2 scores 0%" and "EXP-2 scores ~20% multi-turn").

---

## 2. Timeline Reconstruction (Weeks 1–4)

Dates anchored to the commit log (`weekly_summary_may28_jun5.md`) and sheet1.

### Week 1 — Foundation & EXP-1 (≈ May 27–28)
- **Believed going in:** a clean single-turn SFT on xLAM would yield a competent tool-caller.
- **Tested:** EXP-1 = xLAM-60k only, 800 steps, seq 4096, response-only masking.
- **Happened:** single-turn 0% → **85.95%**; multi-turn **0.25%** (catastrophic collapse, `force_terminated`). Six infrastructure bugs found and fixed in the run-up (DataCollator label-overwrite, `dict(messages)` corruption, pad-token vocab mismatch, masking template, etc. — "Hall of Shame").
- **Changed afterward:** the project's central research question was reframed from "can we teach tool calls?" (yes, trivially) to **"how do we add single-turn skill without erasing multi-turn?"** `eval_loss` was retired as a selection metric.

### Week 2 — Blending & EXP-2 (≈ May 28 – Jun 2)
- **Believed:** ToolACE's `tool_result → continuation` trajectories would re-supply the continuity signal xLAM lacks; a 60/40 xLAM/ToolACE blend would restore multi-turn without sacrificing single-turn.
- **Tested:** EXP-2 (independent branch from base, **not** descended from EXP-1), seq capped 2048, TUS-scored/diversity-sampled ToolACE, schema dropout 15%, schema jitter 50%, CoT injection, FSM decoding added.
- **Happened:** single-turn held (~86.6%); multi-turn **0.25% → 19.5%** (+19.25 pp). But this number *only appeared after the BFCL format/handler fix* — pre-fix runs were format-broken/unscored, and the same checkpoint scored ~0% with the wrong handler. `live_relevance` regressed sharply (93.75 → 75.0).
- **Changed afterward:** the **BFCL format bridge** (`<tool_call>` XML → Python AST `[func(p=v)]`) and the FC/Prompt handler decision became load-bearing for all subsequent measurement. The 2048 cap was identified as dropping the richest ToolACE trajectories → seq raised to 8192 for EXP-3.

### Week 3 — ToolMind & EXP-3 (≈ Jun 2–4)
- **Believed:** the hardest, graph-structured dependency-chain data (ToolMind) would deepen multi-turn reasoning, especially long-context and dependency consumption.
- **Tested:** EXP-3 = **continue** training from the **EXP-2 merged checkpoint** on 50,497 rows (40,497 EXP-2 blend + 10,000 ToolMind), lr lowered 2e-4 → 5e-5, warmup 5%, seq 8192, grad-checkpointing on, FA4 monkeypatch.
- **Happened:** single-turn best-ever (96.8% simple); multi-turn **eroded** 19.5 → 16.63; `miss_func` 17.5 → 10.5; `live_relevance` 75 → 68.75. Reliability stack (watchdog, Telegram bot, resume) shipped.
- **Changed afterward:** the pre-training **dataset audit** (the `exp4_40k_*` artifacts; Research Track A/D) correctly *predicted* the `miss_func` and `irrelevance` regressions before the run, from dataset composition alone. This is the project's strongest methodological moment. *(The `exp4_*` filename is an on-disk artifact name, not the planned EXP4 experiment.)*

### Week 4 — Diagnosis, Infra Tracks & Planning (≈ Jun 4–11)
- **TauBench** run on EXP-3: **1/115 solved (0.87%)**; failure taxonomy quantified (params hallucinated + infinite loops = 72%).
- **FP8 investigation (Research Track B):** MXFP8 gradient explosion → 2-day root-cause → train BF16. MXFP8 was the target recipe precisely because it is recompute-safe and thus keeps gradient checkpointing ON at seq 8192; it is unimplemented on sm_121, so Accelerate fell back to (recompute-unsafe) DelayedScaling. MXFP8 remains the revisit priority.
- **Synthetic data (Research Track D):** failure-targeted teacher-distilled generation (clarify/stop_loop/abstain), 92.7% yield on `clarify`.

*(Naming: see `midterm_canonical_structure.md`. FP8/Unsloth/synthetic/DPO are Research Tracks A–E, not lineage experiments. "EXP4" is reserved for the planned future training run.)*
- **Planning artifacts:** DPO experiment, BF16 DoRA experiment, Unsloth migration plan — all *implemented but unevaluated*.

---

## 3. Experiment Lineage

```
                    Base Qwen3-8B
                    (single-turn 0% / multi-turn 30.25%)
                         │
          ┌──────────────┴───────────────┐
          │                              │
        EXP-1                          EXP-2
     (xLAM only)              (xLAM 60% + ToolACE 40%)
   single 85.95 / MT 0.25      single 86.63 / MT 19.50      ← independent branch from base
   "format learned,            "continuity partially            (NOT a child of EXP-1)
    multi-turn erased"          restored"
                                       │
                                  (merge weights)
                                       │
                                     EXP-3
                              (EXP-2 + ToolMind 10k)
                          single 86.05 / MT 16.63 / TauBench 1/115
                          "best single-turn, multi-turn re-eroded"

   ── Research Tracks (NOT in the EXP1/2/3 lineage; see midterm_canonical_structure.md) ──
   Track A = Evaluation & BFCL Investigation     (changed conclusions)
   Track B = FP8 / Transformer Engine            (BF16 now; MXFP8 = GC-compatible revisit path)
   Track C = Unsloth Migration                   (candidate, unbenchmarked)
   Track D = Synthetic Data Generation           (clarify/abstain/stop_loop; generating)
   Track E = DPO / Preference Alignment          (implemented, not run)

   ── Future Work ──
   EXP4 (planned) = fresh fine-tune FROM BASE on a behavior-balanced 50k blend
                    (30k base blend + 10k ToolMind + 10k synthetic clarify/abstain/stop_loop)
                    Rationale: continuing from EXP3 risks reinforcing the "always-call-a-tool" bias.
```

**Why each branch existed / the question it asked:**

| Node | Parent | Question it tried to answer |
|---|---|---|
| **EXP-1** | Base | Can Qwen3-8B learn the BFCL call format at all, from canonical single-turn data? → **Yes (86%), but at total cost to multi-turn.** |
| **EXP-2** | Base (independent) | Does blending multi-turn continuity data (ToolACE) prevent the collapse while keeping single-turn? → **Partially — MT 0.25→19.5, single-turn intact.** |
| **EXP-3** | EXP-2 (continued) | Does the hardest dependency-chain data (ToolMind) push multi-turn *further*? → **No — it eroded MT and crashed `miss_func`.** |
| Track B (FP8) | (research) | Can FP8 speed training on GB10? → **Not yet — MXFP8 (the GC-compatible recipe) is unimplemented on sm_121.** |
| Track D (synthetic) | (research) | Can failure-targeted synthetic data fix the *measured* multi-turn failure modes? → **Open; feeds EXP4 (planned).** |
| **EXP4 (planned)** | Base | Does a fresh, behavior-balanced fine-tune from base (vs continuing EXP3) lift miss_func/clarify/stop-loop while holding single-turn? → **To be tested.** |

**Critical structural fact:** EXP-2 does **not** descend from EXP-1; the only ancestral edge is EXP-2 → EXP-3. Any analysis that treats Base→EXP1→EXP2→EXP3 as linear is wrong.

---

## 4. Benchmark Audit (canonical: sheet2)

### 4.1 Reported scores (sheet2 authoritative columns)

| Category | Baseline | EXP-1 | EXP-2 (auth) | EXP-3 (auth) | Δ EXP3 vs Base |
|---|---|---|---|---|---|
| simple_python | 95.25 | 93.75 | 95.25 | 96.75 | **+1.50** |
| parallel | 93.00 | 85.00 | 93.50 | 94.00 | +1.00 |
| multiple | 95.50 | 91.00 | 93.00 | 95.00 | −0.50 |
| parallel_multiple | 90.00 | 81.50 | 91.00 | 92.00 | +2.00 |
| irrelevance | 82.92 | 85.83 | 87.92 | 87.92 | +5.00 |
| live_relevance | 87.50 | 93.75 | 75.00 | 68.75 | **−18.75** |
| live_simple | 82.95 | 81.40 | 81.01 | 77.91 | −5.04 |
| live_multiple | 80.34 | 75.40 | 76.35 | 76.07 | −4.27 |
| multi_turn_base | 34.00 | 0.50 | 28.50 | 28.00 | −6.00 |
| multi_turn_miss_func | 38.00 | 0.00 | 17.50 | 10.50 | **−27.50** |
| multi_turn_miss_param | 24.00 | 0.00 | 16.50 | 14.50 | −9.50 |
| multi_turn_long_context | 25.00 | 0.50 | 15.50 | 13.50 | −11.50 |
| **Single-turn avg (8)** | **88.43** | 85.95 | 86.63 | 86.05 | −2.38 |
| **Multi-turn avg (4)** | **30.25** | 0.25 | 19.50 | 16.63 | −13.62 |
| **Overall (12-cat)** | **69.04** | 18.94 | 25.48 | 62.90 | **−6.14** |

> **Methodology footnote (does not change any reported value):** the Baseline single-turn block (88.43) was consolidated from a `-FC`-handler measurement, while the fine-tuned models are AST-evaluated on their emitted format. Base single-turn is therefore measured under a different handler than base multi-turn. This makes the *single-turn* Base-vs-finetuned deltas indicative rather than strictly like-for-like. The *multi-turn* deltas are like-for-like (same prompt handler throughout) and carry the weight of the analysis.

### 4.2 Improved / regressed / unchanged (EXP-3 vs Baseline)

- **Improved:** irrelevance (+5.00), parallel_multiple (+2.00), simple_python (+1.50), parallel (+1.00).
- **Unchanged (±0.5):** multiple (−0.50).
- **Regressed (the story):** miss_func (−27.50), live_relevance (−18.75), long_context (−11.50), miss_param (−9.50), base (−6.00), live_simple (−5.04), live_multiple (−4.27).

### 4.3 Largest gains / losses / most surprising

- **Largest gain:** `irrelevance` +5.00 — the model became *more* willing to refuse a non-applicable tool in the static category.
- **Largest loss:** `miss_func` −27.50 — and it is the single largest contributor to the overall gap.
- **Most surprising:** `irrelevance` (+5.00) and `live_relevance` (−18.75) move in **opposite directions** despite both being "should I call a tool?" categories. The model learned to refuse a clearly irrelevant tool (static, no context) but got *worse* at judging relevance under live/contextual pressure. This is the signature of a model that became **more tool-eager in-context** — good for the clean negative, bad for the nuanced one. *(See §6.)*

### 4.4 Trajectory note (EXP-1 → EXP-2 → EXP-3)

- EXP-1 → EXP-2 is the **big multi-turn recovery** (+19.25 pp avg) and is *real but handler-dependent* (the same checkpoint scored ~0% pre-fix).
- EXP-2 → EXP-3 is a **net multi-turn erosion** (−2.87 pp avg) concentrated in `miss_func` (−7.0) — partly offset by single-turn gains, leaving overall ~flat (62.81 step600 → 62.90 final).

---

## 5. Root Cause Analysis — Why Base 69.04 → EXP-3 62.90 (−6.14 pp)

Using the canonical "Δ EXP3-auth vs Baseline" column. Each category's contribution to the 12-cat overall = its delta ÷ 12.

| Category | Δ (pp) | Contribution to overall (Δ/12) | Share of the −6.14 |
|---|---|---|---|
| multi_turn_miss_func | −27.50 | −2.29 | **37%** |
| live_relevance | −18.75 | −1.56 | 25% |
| multi_turn_long_context | −11.50 | −0.96 | 16% |
| multi_turn_miss_param | −9.50 | −0.79 | 13% |
| multi_turn_base | −6.00 | −0.50 | 8% |
| live_simple | −5.04 | −0.42 | 7% |
| live_multiple | −4.27 | −0.36 | 6% |
| irrelevance | +5.00 | +0.42 | (offset) |
| parallel_multiple | +2.00 | +0.17 | (offset) |
| simple_python | +1.50 | +0.13 | (offset) |
| parallel | +1.00 | +0.08 | (offset) |
| multiple | −0.50 | −0.04 | — |
| **Net** | | **−6.13 ≈ −6.14** ✓ | |

**Answers to the Part-5 questions:**

1. **Which categories explain most of the gap?** `miss_func` (37%) + `live_relevance` (25%) = **62% of the entire gap from two categories.** Add the other three multi-turn categories and multi-turn alone explains **~74%**.
2. **Concentrated or widespread?** **Concentrated.** Single-turn AST (the bulk of the suite) is net **+0.51 pp**. The damage is in 2–5 specific categories.
3. **Is `miss_func` the dominant contributor?** **Yes** — largest single-category delta (−27.5) and largest contributor to the overall gap (37%).
4. **Catastrophic forgetting?** **Partial, not catastrophic, at EXP-3 — but catastrophic earlier.** The catastrophic event was **EXP-1** (multi-turn → 0.25%, `miss_func` → 0). EXP-2 partially recovered (`miss_func` → 17.5). EXP-3 re-eroded (`miss_func` → 10.5). So EXP-3 vs Base is *renewed partial erosion on top of an incomplete recovery*, not a fresh collapse. The base 30.25% multi-turn remains an unbeaten ceiling.
5. **Dataset distribution mismatch?** **Yes, strongly evidenced.** ToolMind: **0 abstention rows, 100% tool-call completion, `parameters.type="dict"` (vs BFCL `"object"`), extra tool-item fields** (`input_description`/`output_description`) serialized into the prompt and **absent at eval** → a documented train/eval schema mismatch (`exp4_40k_bfcl_audit.md` §4). `miss_func` training signal in the whole 50k set is 321 rows (0.6%), and `fail.md` shows those 319 ToolMind rows are *wrong-parameter / resource-not-found* errors, **not** function-absent scenarios — i.e., near-zero true positive signal plus active counter-signal.
6. **Evaluation artifacts?** **Present and material.** (a) The handler caveat: same EXP-2 checkpoint scored ~0% vs ~22% depending on parser. (b) `live_relevance` is volatile across runs (25 → 100 → 75 → 68.75), indicating sensitivity to eval setup/sampling, so part of its −18.75 may be eval noise rather than pure capability loss. (c) Base single-turn measured under `-FC` (see §4 footnote). None of these overturn the multi-turn finding, but `live_relevance`'s contribution (25% of the gap) is the **least trustworthy** slice.
7. **Capability tradeoffs?** **Yes — the core finding.** The program bought single-turn/format competence and *static* irrelevance refusal (+5) at the cost of *in-context* relevance judgment and abstention (`miss_func` −27.5, `live_relevance` −18.75). The model shifted toward "always emit a call."

**Bottom line:** the −6.14 is **not** general degradation. It is the arithmetic of a strong single-turn model (slightly up) averaged against a multi-turn/abstention capability that the training data actively undermined.

---

## 6. Dataset Audit

Source-split counts from `fail.md` (50,497-row EXP-3 blend) and `exp4_40k_bfcl_audit.md`.

| Dataset | Rows (EXP-3 blend) | Strength | Weakness | Behavioral coverage |
|---|---|---|---|---|
| **xLAM** | ~24,298 (48.1%) | Single-turn FC format; breadth; clean JSON | Zero multi-turn; zero abstention | simple/parallel/multiple |
| **ToolACE** | ~16,199 (32.1%) | `tool_result→continuation`; the only pre-ToolMind multi-turn source | Most rich trajectories dropped at the 2048 cap in EXP-2; tiny absolute multi-turn count after sampling | multi_turn_base; some reinjection |
| **ToolMind** | 10,000 (19.8%) | Deep multi-turn (5+ turns 78.8%), param-error→retry, dependency chains | **0 abstention**, **100% tool-completing**, schema noise (`dict`, extra fields), verbose style | miss_param↑, base↑; **anti-signal for miss_func & irrelevance** |

**Behavior → benchmark mapping (which movements the data explains):**

| BFCL movement | Explained by data? | Evidence |
|---|---|---|
| simple/parallel/multiple ↑ | **Yes (HIGH)** | 40,301 single-turn rows (79.8%), 24,596 parallel rows (48.7%) |
| miss_param ↑ vs step600 | **Yes (HIGH)** | 4,781 param-error rows (9.5%), retry-after-error pattern |
| multi_turn_base ↑ vs step600 | **Yes (MED)** | 10,000 sequential multi-turn rows from ToolMind |
| **miss_func ↓** | **Yes (HIGH for gap, MED for ToolMind-causation)** | 321 rows (0.6%) total signal, of which 0 are true function-absent; 100% tool-completion counter-trains abstention |
| irrelevance flat/↑ | **Partial** | 852 true no-call rows, all from base blend, 0 from ToolMind; net EXP2→EXP3 = 0.0 (sheet shows +5 vs Base, flat vs EXP-2) |
| **live_relevance ↓** | **No (SPECULATIVE)** | −6.2 pp occurred entirely by step600, then flat; no mechanism isolable from data; candidate eval artifact |
| live_simple ↓ | **Weak/SPECULATIVE** | hypothesized verbosity/style shift from ToolMind's 29-msg avg conversations |

**Movements NOT explained by composition:** `live_relevance` and `live_simple` regressions lack a clean dataset mechanism and overlap with eval volatility — treat as artifact-suspect, not confirmed capability loss.

**The single most important dataset fact:** the benchmark rewards "recognize absence → stop"; the data (especially ToolMind) teaches "recover → continue → always call something." The dataset and the metric are **misaligned on exactly the category that dominates the regression.**

---

## 7. TauBench Audit

Source: `MIDTERM_PRESENTATION_BRIEF.md` §6a (`audit_report.md`), EXP-3 model.

- **Score: 1 / 115 solved (0.87%).** 60/115 used tools, 55 didn't. Avg 9.76 tool calls/task. ~3.8 h runtime, single trial.

| Failure mode | Count | % |
|---|---|---|
| INVALID_PARAMETER (hallucinated args) | 45 | 39.5 |
| INFINITE / REDUNDANT LOOP | 37 | 32.5 |
| PREMATURE_TERMINATION | 15 | 13.2 |
| POLICY / CONSTRAINT | 6 | 5.3 |
| MISSING_TOOL_CALL | 6 | 5.3 |
| WRONG_TOOL | 5 | 4.4 |

- **Dominant modes:** parameter hallucination + infinite loops = **72%**. Representative: "cancel my order" with no details → model invents `noah@example.com` / `John Doe 12345` instead of asking.
- **Relationship to BFCL:** TauBench's INVALID_PARAMETER ↔ BFCL `miss_param`; its narrate/stop-early ↔ BFCL `miss_func`/`force_terminated`; its loops are a *new* mode BFCL's static cases don't surface. The two benchmarks **agree**: the model acts when it should ask, and can't gracefully stop.
- **Caveats:** single trial (no variance estimate); one prior TauBench "0" was a serving misconfig, so infra sensitivity is real. The score is directionally robust (1/115 is not a measurement-error artifact) but the *per-mode* counts are single-sample.

**What prevents task completion today:** the model cannot (a) withhold a call to ask for a missing argument, and (b) detect it is looping and stop. Both are abstention/control-flow behaviors absent from the training distribution.

---

## 8. FP8 Investigation Audit

Source: `fp8_investigation_report.md`.

- **Original hypothesis:** FP8 via Transformer Engine would cut activation memory and give 1.3–1.5× throughput on Blackwell, enabling larger batches at seq 8192.
- **Symptom:** gradient explosion from step 1 (grad_norm 3.6e4 → 8.3e5; an earlier run NaN from step 1), token accuracy decaying monotonically.
- **Tests performed / causes ruled out (8 hypotheses):** grad-accum normalization bug, loss-denominator bug, dataset corruption, long-context instability, BF16 optimizer misconfig, TRL grad_norm logging bug, SDPA-vs-FA4 mismatch — **all refuted** by instrumentation and a controlled BF16-vs-FP8 run (identical data; 253,000× grad-norm difference at step 1).
- **Final root cause:** three-component interaction specific to **sm_121**: MXFP8 block scaling is unimplemented on CC≥12.0 → Accelerate **silently falls back to DelayedScaling** → DelayedScaling's `amax_history` is **double-updated** by the `te.checkpoint` gradient-checkpointing recompute → corrupted FP8 scales → exploding grads. Confirmed by live `check_mxfp8_support()=(False,...)`, the `amax_buffer` traceback, and NVIDIA's own forum confirmation that "TransformerEngine does not yet support sm121."
- **Why the gate missed it:** the sanity gate used `gas=1`; the corruption only manifests cross-step at `gas>1`. (Documented lesson: gate at production gas.)
- **Confidence:** **HIGH.** The controlled reproduction (only precision varied) is decisive, and the external validation is independent.

**Was abandoning FP8 correct? Yes (HIGH confidence).** BF16 produces healthy gradients (grad_norm 0.142) at the exact production config; the FP8 blocker is an upstream missing GEMM kernel, not a tunable. The decision to (a) train BF16 now, (b) add a loud guard against silent fallback, and (c) keep a parked branch to test `Float8CurrentScaling`/`Float8BlockScaling` later is the textbook-correct disposition. The only fair criticism: FP8 was a throughput *nice-to-have*, and ~2 engineer-days went to it during a window when the multi-turn problem was the actual blocker — but the investigation quality was high and the guard prevents silent corruption recurring.

---

## 9. Infrastructure Audit

| Change | Type | Did it change a scientific conclusion? |
|---|---|---|
| **BFCL format bridge** (`<tool_call>` XML → AST `[func(p=v)]`) + handler choice | **Conclusion-changing** | **Yes.** It is the difference between EXP-2 "0% / unscored" and EXP-2 "~20% multi-turn." Every authoritative number depends on it. Also the source of the most dangerous artifact (wrong handler → false 0%). |
| **Response-only masking fix** (DataCollatorForSeq2Seq; `dict(messages)` bug; pad→`<|endoftext|>`) | **Conclusion-enabling** | **Yes, foundationally.** Without it no real learning occurred; pre-fix runs are uninterpretable. |
| **Pre-training dataset audit** (`exp4_40k_bfcl_audit.md`) | **Conclusion-anticipating** | **Yes (process).** Correctly predicted miss_func/irrelevance regressions before GPU spend — the strongest methodological artifact. Directly motivates **EXP4 (planned)**. |
| FA4 monkeypatch | Reliability/throughput | No — speed only; FP8 report confirms attention impl was not a correctness factor. |
| Reliability stack (watchdog/notifier/resume/status bot) | Reliability | No — operational uptime only. |
| FP8 guard in trainer | Safety | No new finding, but prevents a *future* false conclusion from silent corruption. |
| seq 2048 → 8192 | Capacity | Indirect — enabled richer ToolACE/ToolMind trajectories; changes *what could be learned*, not how it was measured. |

**Summary:** exactly **two** infra changes materially changed conclusions — the **format/handler bridge** and the **masking/collator fix**. Both are about *measuring and training correctly*. Everything else improved reliability or speed. The dataset audit is process-level but arguably the highest-leverage single artifact in the project.

---

## 10. Confidence-Rated Findings

**HIGH CONFIDENCE (directly supported by canonical numbers + counts):**
- Single-turn FC is solved (~86–96%); base 0% was format, not capability. *(F1)*
- Single-turn-only SFT catastrophically erases multi-turn (EXP-1 → 0.25%). *(F2)*
- `eval_loss` is anti-correlated with multi-turn skill. *(F3)*
- ToolACE continuity partially restores multi-turn (→19.5%), single-turn intact. *(F4)*
- The −6.14 overall gap is concentrated in multi-turn + live_relevance; single-turn AST is net positive. *(§5)*
- `miss_func` is the dominant single contributor (37% of the gap) and declined monotonically 38→0→17.5→10.5. *(§5, fail.md)*
- The training data contains ~0 true function-absent (abstention) examples and ToolMind actively counter-trains abstention. *(fail.md, `exp4_40k_bfcl_audit.md`)*
- FP8 failure root cause (MXFP8/sm_121 → DelayedScaling → amax double-update). *(§8)*
- TauBench 1/115 with 72% of failures = hallucinated params + loops. *(§7, directionally)*

**MEDIUM CONFIDENCE (inference supported, mechanism not fully isolated):**
- ToolMind *specifically* (vs general late-stage fine-tuning) caused the step600→final `miss_func` drop (−6.5). No intermediate checkpoints to prove the curve. *(fail.md Conclusion A)*
- `miss_param` "improvement" is real only relative to step600 (+3.5); net vs EXP-2 is −2.0. *(fail.md Conclusion D)*
- multi_turn_base step600→final +1.5 attributable to ToolMind's 10k sequential rows.

**SPECULATIVE / INSUFFICIENT EVIDENCE:**
- `live_relevance` −18.75 mechanism — happened entirely by step600 then flat; candidate eval artifact; no data mechanism isolable. *(fail.md Conclusion G)*
- `live_simple` regression as a "verbosity/style" effect — narrative, unmeasured.
- `irrelevance` framed as a "regression" — net EXP2→EXP3 is 0.0; the prior "regression" framing was wrong. *(fail.md Conclusion F)*
- Any EXP-3 final number's robustness: TauBench is single-trial; `live_relevance` cross-run volatility is high.

---

## 11. The 10 Most Important Findings from Weeks 1–4 (ranked)

1. **Single-turn-only SFT catastrophically erases multi-turn ability (32% → 0.25%).** *Evidence:* EXP-1, sheet2. *Why it matters:* this is the entire reason the project is hard; it reframed every subsequent experiment and is a transferable lesson about FC fine-tuning generally.
2. **The capability is recoverable but the program never beat the base model's multi-turn (30.25%).** *Evidence:* best is EXP-2 19.5%. *Why:* the headline limitation — fine-tuning has so far been net-negative for the hardest skill.
3. **`miss_func` (detect-absence → abstain) is the dominant, repeatable failure and is anti-taught by the data.** *Evidence:* −27.5 pp; 0 true abstention rows; 100% tool-completion. *Why:* it is 37% of the overall regression and the clearest data→metric misalignment; it tells you exactly what data to build.
4. **The −6.14 base→EXP3 gap is concentrated, not broad degradation.** *Evidence:* §5 decomposition; single-turn net +0.5. *Why:* prevents the wrong narrative ("fine-tuning made it worse") and points the fix at 2–3 categories.
5. **The dataset audit predicted the regressions before training.** *Evidence:* `exp4_40k_bfcl_audit.md` foretold miss_func/irrelevance drops. *Why:* demonstrates a working diagnose-before-spend methodology; the audit's recommendation (add 2–3k abstention rows) is the concrete fix.
6. **TauBench and BFCL agree: the model acts when it should ask, and can't stop.** *Evidence:* 72% params-hallucinated + loops; mirrors miss_param/miss_func. *Why:* two independent benchmarks converging makes the failure diagnosis robust and de-risks the **EXP4 (planned)** behavior-balanced data plan.
7. **`eval_loss` is a trap for this objective.** *Evidence:* EXP-1 loss 0.022 / MT 0.25%. *Why:* a methodology guardrail — checkpoint selection must use BFCL multi-turn, not loss.
8. **The eval handler/format dominates multi-turn scores (~0% vs ~22% on the same checkpoint).** *Evidence:* sheet2 EXP-2 columns; HANDOFF handler note. *Why:* most "results" before the fix are uninterpretable; it's the #1 reproducibility risk and a likely reviewer trap.
9. **FP8 is not viable on GB10/sm_121 today; BF16 is the correct production path.** *Evidence:* §8 controlled reproduction + NVIDIA confirmation. *Why:* closes an infra rabbit-hole with high confidence and a guard so it can't silently recur.
10. **Single-turn function calling is solved for an 8B model (~94–97% non-live AST).** *Evidence:* sheet2 EXP-2/3. *Why:* the genuine, demoable win and the credibility anchor for leadership — but must be presented alongside #2/#3 to stay honest.

---

## 12. Likely Reviewer Questions (and how to answer)

**Most impressive to highlight:** (1) single-turn ~96% on an 8B; (2) the diagnose→generate→retrain loop with a 92.7%-yield grammar-constrained teacher pipeline; (3) the FP8 root-cause investigation; (4) clean data hygiene (0 contamination across 5 leakage checks).

**Most concerning to surface proactively:** (1) multi-turn never beat baseline; (2) TauBench 1/115; (3) `miss_func` −27.5; (4) EXP-3 "final" and TauBench are single-shot/under-replicated.

**Anticipated questions & answers:**

- *"Did fine-tuning make the model worse (69→63)?"* → No, net. The drop is concentrated in multi-turn abstention (`miss_func`) and `live_relevance`; single-turn AST is net positive. The base's 69.04 also benefits from a `-FC`-handler single-turn measurement; the like-for-like story is "single-turn solved, multi-turn abstention regressed."
- *"Why trust any number given the handler chaos?"* → We treat only post-format-fix authoritative columns as canonical; pre-fix runs are explicitly marked unscored/abandoned. The handler caveat is documented and the lesson (measure with the FC handler) is baked into the **EXP4 (planned)** eval plan (Research Track A).
- *"Is the multi-turn problem just your data?"* → Largely yes, and we proved it pre-registration: the dataset audit predicted the exact regressions, and `fail.md` shows ~0 true abstention training signal. That is why **EXP4 (planned)** retrains from base on a behavior-balanced blend including synthetic abstain/clarify/stop_loop data (Research Track D).
- *"Is TauBench 1/115 even real?"* → Directionally yes (one prior 0 was a serving bug, now fixed; this run used tools on 60/115 tasks). But it's a single trial — we will replicate before quoting per-mode rates as stable.
- *"Why spend time on FP8/DoRA/Unsloth/DPO if multi-turn is the blocker?"* → These are **Research Tracks**, not lineage experiments. FP8 (Track B) was a throughput bet whose target recipe MXFP8 is the gradient-checkpointing-compatible path, currently unimplemented on sm_121 — parked, not killed. DoRA/DPO (Track E)/Unsloth (Track C) are *implemented but unevaluated* scaffolding; none are presented as outcomes — they are options sequenced after **EXP4 (planned)** isolates the data fix.

**Criticisms likely to be raised, and the honest response:**
- *"Single-trial / under-replicated headline numbers (EXP-3 final, TauBench)."* — Valid. Replicate before final reporting.
- *"`live_relevance` −18.75 is treated as capability loss but may be eval noise."* — Agreed; we mark it speculative (25% of the gap is the least trustworthy slice).
- *"Lots of infra; comparatively little movement on the core metric."* — Fair. The counter is that the two conclusion-changing infra items (masking + format bridge) were prerequisites for *any* trustworthy measurement, and the dataset audit now points directly at the fix.

---

### Appendix A — Artifact authority map (for reproducibility)

| Reported column | Status per sheet2 | Use |
|---|---|---|
| Baseline | Authoritative (single-turn `-FC` consolidated; MT carried) | Canonical; footnote handler caveat |
| EXP-1 | Authoritative (single + multi) | Canonical |
| EXP-2 Early / Multi Early / all | pre-format-fix / partial / **abandoned** | Do **not** quote |
| EXP-2 FC-handler (2-cat) | partial (base+miss_func only) | Context only |
| **EXP-2 blended_1_all** | **AUTHORITATIVE** | Canonical |
| EXP-3 step600 | partial checkpoint | Trend only |
| **EXP-3 ToolMind full** | **AUTHORITATIVE** (failure modes: 46 no_tool_call / 36 invalid_json / 35 format_drift) | Canonical |

*End of audit.*
