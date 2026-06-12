# ToolCallLM — Mid-Term Narrative Audit (Weeks 1–4)

**Type:** Second-pass narrative reconstruction (the research *story*, not a task log)
**Canonical results:** `docs/sheets/sheet2_bfcl_metrics.csv`
**Supporting evidence:** raw `outputs/`, git history, weekly reports, dataset audits, FP8 report, migration/DPO/DoRA notes, HANDOFF.
**Scope note:** TauBench is treated as contextual only. Its available runs were affected by format/serving issues and are **not** used for any project-level conclusion.

---

## Section 1 — Project Overview

**Original objective.** Build a small (8B-parameter) open model that reliably turns natural language into correct, structured tool/API calls — competitive with much larger models on tool use, runnable on a single workstation GPU. The competitive yardstick is the Berkeley Function-Calling Leaderboard (BFCL v4).

**The model and method.** Fine-tune `Qwen/Qwen3-8B` with LoRA (rank 16, α 32, all seven attention+MLP projections; ~0.5% trainable). Base weights stay frozen; only adapters train. This keeps each experiment cheap and reversible, and makes "what data did we add?" the dominant experimental variable rather than "what architecture did we change?"

**Constraints.**
- *Format, not just correctness.* BFCL's `-FC` mode requires syntactically and semantically exact calls. The base model "knows" tools but emits free-text, scoring 0% on single-turn until taught the dialect.
- *Single GPU, one big job at a time.* No data-parallel scaling; experiments are sequential, so each run must be worth its wall-clock.
- *Bleeding-edge hardware.* The stack runs ahead of upstream library support (see §7), which itself became a research cost.

**Hardware.** One NVIDIA GB10 (Blackwell, compute capability sm_121, 128 GB unified CPU+GPU memory, CUDA 13, ARM64 host). The large unified memory removes classic OOM worries for an 8B model but the new architecture lacks mature kernel support in several libraries.

**Benchmarks.**
- **BFCL v4** — 12 categories across single-turn (simple/parallel/multiple/parallel_multiple, plus live and irrelevance variants) and multi-turn (base, miss_func, miss_param, long_context). This is the canonical metric.
- **TauBench** — full multi-step agent tasks. Used here only as qualitative context because its runs had evaluation/serving issues.

**Success criteria (as set at project start, per HANDOFF "North Star").**
- Single-turn average > 90%.
- Multi-turn average > 30%.
- Live-simple > 85%, irrelevance > 90%.

By mid-term, single-turn is at/near target (~86–96%), while multi-turn is the open frontier (best ~19.5%, below the untrained model's ~30%). The gap between these two outcomes *is* the project's story.

---

## Section 2 — Week-by-Week Reconstruction

### Week 1 — Establish a clean single-turn signal (≈ May 27–28)

- **Known before:** Qwen3-8B scores ~0% single-turn on BFCL out of the box — believed (correctly) to be a formatting mismatch, not a reasoning deficit.
- **Question asked:** can canonical single-turn supervision (xLAM) teach the call format, and how good can an 8B get?
- **Experiments / milestones:** EXP-1 (xLAM-60k only, 800 steps, seq 4096, response-only masking). Before it could learn at all, six infrastructure defects were found and fixed — most importantly a data collator that silently overwrote the loss mask, and a `dict(messages)` cast that corrupted jittered rows.
- **Evidence gathered:** single-turn 0% → **85.95%**; multi-turn → **0.25%** (the model answers once and stops). `eval_loss` was an excellent 0.022 while multi-turn was near zero.
- **What changed afterward / decisions:** the project's central question was rewritten from "can we teach tool calls?" (yes, easily) to **"how do we add single-turn skill without reducing multi-turn ability?"** `eval_loss` was retired as a checkpoint-selection signal. The need for multi-turn supervision data became the driving requirement.

### Week 2 — Restore multi-turn via blending; fix the measurement (≈ May 28 – Jun 2)

- **Known before:** single-turn-only training removes pre-existing multi-turn ability. ToolACE contains the `tool_result → continuation` turns xLAM lacks.
- **Questions asked:** does a 60/40 xLAM/ToolACE blend restore multi-turn while preserving single-turn? And are our benchmark numbers even trustworthy?
- **Experiments / milestones:** EXP-2 (independent branch from base, **not** from EXP-1), seq 2048, TUS-scored diversity sampling of ToolACE, schema dropout/jitter, CoT injection, FSM decoding. In parallel, the **BFCL format bridge** was built — converting the model's `<tool_call>` XML into the Python-AST `[func(p=v)]` form the evaluator parses — plus contamination-aware train/eval splitting.
- **Evidence gathered:** single-turn held (~86.6%); multi-turn **0.25% → 19.5%** (+19.25 pp). Crucially, this number only appeared *after* the format/handler fix; the same checkpoint scored ~0% with the wrong handler. `live_relevance` dropped (93.75 → 75.0). The 2048-token cap was found to drop the richest ToolACE trajectories.
- **What changed afterward / decisions:** the format/handler decision became load-bearing for all future measurement. Sequence length was raised to 8192 for the next experiment to retain long trajectories. The team committed to the blending strategy and to ToolMind as the next data source.

### Week 3 — Add the hardest data; ToolMind (≈ Jun 2–4)

- **Known before:** blending recovers multi-turn partially. ToolACE alone may be too shallow for dependency-chain reasoning.
- **Question asked:** does adding graph-structured, multi-step dependency data (ToolMind) push multi-turn further, especially long-context and dependency consumption?
- **Experiments / milestones:** EXP-3 = **continue** training from the **EXP-2 merged checkpoint** on 50,497 rows (40,497 EXP-2 blend + 10,000 ToolMind), learning rate lowered 2e-4 → 5e-5 (to protect prior learning), warmup 5%, seq 8192, gradient checkpointing, FA4 attention. The reliability stack (watchdog, Telegram status bot, auto-resume) shipped this week.
- **Evidence gathered:** single-turn best-ever (96.8% simple); multi-turn **eroded** 19.5 → 16.63; `miss_func` 17.5 → 10.5; `live_relevance` 75 → 68.75.
- **What changed afterward / decisions:** the most important methodological moment of the project — a **pre-training dataset audit** correctly predicted the `miss_func` and `irrelevance` reductions *before* the GPU run, from dataset composition alone. This shifted the team from "add more data and measure" to "diagnose the data against the benchmark first."

### Week 4 — Diagnose deeply; open infra/data tracks; plan the next phase (≈ Jun 4–11)

- **Known before:** more/harder data did not lift multi-turn; the regression concentrates in abstention-style categories.
- **Questions asked:** *why* exactly does multi-turn behave this way, and what would actually fix it? Separately: can we train faster (FP8), and is there a better training stack (Unsloth)?
- **Experiments / milestones:**
  - A row-level dataset analysis (`fail.md`) quantified that the training set contains essentially **zero true "function-absent → abstain" examples** and that ToolMind is 100% tool-completing.
  - **FP8 investigation** (Research Track B): root-caused a gradient instability to an sm_121/Transformer-Engine limitation — MXFP8 (the recompute-safe recipe that keeps gradient checkpointing ON at seq 8192) is unimplemented on sm_121, so Accelerate fell back to recompute-unsafe DelayedScaling. Decision: train BF16; MXFP8 stays the revisit priority.
  - **Failure-targeted synthetic data** (Research Track D): a 72B teacher generates `clarify`/`stop_loop`/`abstain` examples with grammar-constrained decoding (92.7% yield on `clarify`).
  - **Planning artifacts** drafted but unevaluated: DPO preference alignment, BF16 DoRA, Unsloth migration.
- **What changed afterward / decisions:** the roadmap crystallized into **EXP4 (planned)** — a *fresh fine-tune from base* on a behavior-balanced ~50k blend (30k base blend + 10k ToolMind + 10k synthetic clarify/abstain/stop_loop), rather than continuing from EXP3. The reasoning: continuing from EXP3 would build on top of its "always complete via a tool" bias, whereas restarting from base lets the Weeks 1–4 lessons shape the data distribution from the start. Training-stack question resolved as: BF16 now; Unsloth a benchmarked candidate (Track C); FP8/MXFP8 parked pending sm_121 support (Track B).

---

## Section 3 — Experiment Evolution

```
                    Base Qwen3-8B
                    single-turn 0% (format) · multi-turn 30.25%
                         │
          ┌──────────────┴───────────────┐
        EXP1 (xLAM)                    EXP2 (xLAM + ToolACE)   ← both branch from base; EXP2 ≠ child of EXP1
                                            │  (merge)
                                          EXP3 (EXP2 + ToolMind)
```

### EXP-1 — xLAM only
- **Hypothesis:** canonical single-turn FC data teaches the call format and yields a competent single-turn caller.
- **Recipe:** xLAM-60k @ 100%, 800 steps, seq 4096, LoRA r16/α32, response-only masking.
- **Expected:** strong single-turn; multi-turn neutral or mildly affected.
- **Actual (canonical):** single-turn **85.95%**; multi-turn **0.25%** (base 0.5 / miss_func 0 / miss_param 0 / long_context 0.5).
- **Lesson:** single-turn-only supervision removes the pre-trained multi-turn behavior almost entirely; the two capabilities share representational space.
- **Decision triggered:** add multi-turn continuity data; stop trusting `eval_loss`; reframe the project around the trade-off.

### EXP-2 — xLAM + ToolACE blend
- **Hypothesis:** ToolACE's tool-result-reinjection turns re-supply continuity supervision and partially restore multi-turn without sacrificing single-turn.
- **Recipe:** 60% xLAM / 40% ToolACE (diversity/TUS sampling), seq 2048, schema dropout 15% + jitter 50%, format bridge applied at eval.
- **Expected:** single-turn preserved; meaningful multi-turn recovery.
- **Actual (canonical):** single-turn **86.63%**; multi-turn **19.50%** (+19.25 pp vs EXP-1). `live_relevance` 93.75 → 75.0.
- **Lesson:** multi-turn is recoverable but only partially (still below the base's 30.25%), and the recovery is only visible with the correct eval handler.
- **Decision triggered:** raise seq to 8192 (the 2048 cap dropped the richest trajectories); proceed to ToolMind for harder dependency data.

### EXP-3 — EXP-2 + ToolMind (continued)
- **Hypothesis:** the hardest graph-structured dependency data deepens multi-turn reasoning, especially long-context and dependency consumption.
- **Recipe:** continue from EXP-2 merged weights; +10k ToolMind (50,497 total); lr 5e-5; warmup 5%; seq 8192; gradient checkpointing; FA4.
- **Expected:** multi-turn improves further; single-turn holds.
- **Actual (canonical):** single-turn **86.05%** (best individual single-turn categories); multi-turn **16.63%** (down from 19.5). `miss_func` 17.5 → 10.5; `miss_param` 16.5 → 14.5; `long_context` 15.5 → 13.5; `live_relevance` 75 → 68.75.
- **Lesson:** adding more multi-turn *volume* does not help if the data's behavior is misaligned with the benchmark's behavior. ToolMind teaches "recover and continue / always complete via a tool"; several BFCL categories reward "recognize absence and stop."
- **Decision triggered:** stop adding generic multi-turn data; build *failure-targeted* data for the specific categories that regressed (abstain/clarify/stop) — Research Track D, feeding **EXP4 (planned)**.

*(Naming, authoritative: `midterm_canonical_structure.md`. The EXP1/2/3 lineage is the only benchmarked model lineage. FP8, Unsloth, synthetic data, and DPO are **Research Tracks A–E**, not lineage experiments. **EXP4** is reserved for the planned future training run — a fresh fine-tune from base on a behavior-balanced blend.)*

---

## Section 4 — Research Findings (ranked, with confidence)

### HIGH CONFIDENCE
1. **Single-turn FC is solved for an 8B (~86–96%); the base's 0% was format, not capability.** *Evidence:* EXP-1 0→85.95; EXP-3 96.8 simple. *Impact:* the credibility anchor and the demoable win.
2. **Single-turn-only SFT removes multi-turn ability (30.25 → 0.25).** *Evidence:* EXP-1. *Impact:* defined the entire research program.
3. **Multi-turn is partially recoverable but has not beaten the untrained baseline (best 19.5 vs 30.25).** *Evidence:* EXP-2/EXP-3. *Impact:* the honest open problem.
4. **The reported Base→EXP-3 reduction (−6.14 pp) is concentrated, not broad.** *Evidence:* §category deltas — single-turn AST net positive; ~74% of the gap is multi-turn. *Impact:* prevents a false "fine-tuning made it worse" narrative.
5. **`miss_func` (abstain when a function is absent) is the dominant reduced category and is under-supplied by the data.** *Evidence:* 38→0→17.5→10.5; ~0 true abstention rows in 50k; ToolMind 100% tool-completing. *Impact:* names the exact data fix.
6. **`eval_loss` is anti-correlated with multi-turn skill.** *Evidence:* EXP-1 loss 0.022 / MT 0.25. *Impact:* methodology guardrail for checkpoint selection.
7. **The eval handler/format dominates multi-turn scores.** *Evidence:* same EXP-2 checkpoint ~0% vs ~20% by handler. *Impact:* most pre-fix numbers are uninterpretable; reproducibility priority.
8. **FP8 is not viable on this GPU today; BF16 is correct.** *Evidence:* controlled BF16-vs-FP8 reproduction + NVIDIA confirmation (see §7). *Impact:* closed an infra question with a guard.

### MEDIUM CONFIDENCE
9. **ToolMind *specifically* (vs general late-stage training) drove the step600→final `miss_func` reduction (−6.5).** *Evidence:* correlation + zero corrective signal; *but* no intermediate checkpoints to prove the curve.
10. **`miss_param` "improvement" is only relative to step600 (+3.5); net vs EXP-2 is −2.0.** *Evidence:* sheet2 + fail.md.
11. **The dataset audit's predictive value is real.** *Evidence:* it forecast the miss_func/irrelevance reductions pre-run; one instance, so "method works" is medium until repeated.

### SPECULATIVE
12. **`live_relevance` −18.75 as capability loss.** *Evidence against pure-capability reading:* it dropped entirely by step600 then stayed flat, and is volatile across runs (25→100→75→68.75) — partly an eval-setup sensitivity. It is 25% of the reported gap and the least trustworthy slice.
13. **`live_simple` reduction as a verbosity/style effect of ToolMind's long conversations.** Narrative only.
14. **"irrelevance regressed."** *Corrected:* net EXP-2→EXP-3 is 0.0; the earlier "regression" framing was wrong.

---

## Section 5 — Failed Hypotheses

1. **"Single-turn skill will transfer to / coexist with multi-turn."**
   - *Believed:* teaching the call format would leave pre-trained conversational ability intact.
   - *Contradicted by:* EXP-1 multi-turn 30.25 → 0.25.
   - *Learned:* the capabilities compete in the same adapter space; you must supervise multi-turn explicitly to retain it.

2. **"More and harder multi-turn data monotonically improves multi-turn."**
   - *Believed:* ToolMind's deeper trajectories would push multi-turn up.
   - *Contradicted by:* EXP-3 multi-turn 19.5 → 16.63; `miss_func` 17.5 → 10.5.
   - *Learned:* *behavioral alignment* between data and benchmark matters more than volume or difficulty. ToolMind's "always complete via a tool" pattern is misaligned with abstention categories.

3. **"Dataset composition mostly affects the categories it directly targets."**
   - *Believed:* adding multi-turn data is broadly positive.
   - *Contradicted by:* a 25%-of-the-set ToolMind addition with 0 abstention rows *reduced* an abstention category by 7 pp while barely moving its target categories net-positive.
   - *Learned:* missing behaviors are as influential as present ones; the *absence* of abstention examples actively counter-trains the skill.

4. **"FP8 will give a cheap throughput win on Blackwell."**
   - *Believed:* Transformer-Engine FP8 → 1.3–1.5× speed, lower memory.
   - *Contradicted by:* gradient instability from step 1; root-caused to MXFP8 being unimplemented on sm_121, causing a silent fallback whose scale history is corrupted by gradient-checkpointing recompute.
   - *Learned:* on new hardware, the absence of an error is not proof a feature works; gate precision changes at production settings, not at a simplified config.

5. **"`eval_loss` is a reasonable proxy for model quality here."**
   - *Believed:* lower eval loss → better model.
   - *Contradicted by:* EXP-1's 0.022 loss with 0.25% multi-turn.
   - *Learned:* loss measures single-turn format compliance; multi-turn must be selected on BFCL multi-turn directly.

---

## Section 6 — Successful Hypotheses

1. **"The base model's 0% single-turn is a format problem, fixable with light SFT."** Supported: 800 steps → 85.95%. *Why:* the capability pre-existed; only the output dialect needed alignment.
2. **"ToolACE continuity data restores multi-turn that xLAM removed."** Supported: 0.25 → 19.5. *Why:* ToolACE supplies the `tool_result → continuation` turns that are the literal supervision signal for multi-turn behavior.
3. **"A format/handler bridge will recover apparent multi-turn performance."** Supported: same checkpoint ~0% → ~20% with the correct handler. *Why:* the model was producing valid calls in a representation the evaluator wasn't parsing.
4. **"We can predict benchmark regressions from dataset composition before training."** Supported: the pre-training dataset audit (`exp4_40k_bfcl_audit.md`) forecast the miss_func/irrelevance reductions. *Why:* category performance tracks the presence/absence of matching behavioral patterns in the data. *(Filename `exp4_*` is an on-disk artifact, not the planned EXP4 experiment.)*
5. **"BF16 LoRA is a stable, sufficient production recipe on this GPU."** Supported: healthy gradients at the exact production config where FP8 failed. *Why:* BF16 is fully supported on sm_121; the model is small enough that the unified memory pool removes the need for FP8.

---

## Section 7 — Infrastructure & Methodology Lessons

- **Masking / collator.** The earliest blocker was a data collator that overwrote the loss mask, plus a message-cast bug that corrupted augmented rows. *Lesson:* verify that response-only labels survive collation end-to-end before trusting any training run; add a row-count/label-integrity assertion to the pipeline.
- **Evaluation handler & format.** BFCL scores are dominated by the tool-call parser. The same checkpoint can read as ~0% or ~20% multi-turn depending on handler/format. *Lesson:* fix the eval contract first; mark every pre-fix run explicitly as non-canonical (the sheet already does this). Always evaluate with the FC handler and the trained format.
- **Format bridge.** Converting `<tool_call>` XML to the evaluator's Python-AST form removed a large class of false negatives. *Lesson:* train and evaluate in byte-identical formats; a format mismatch looks exactly like a capability deficit.
- **FP8 investigation.** A rigorous, hypothesis-elimination process (eight alternatives refuted) isolated the cause to an sm_121 Transformer-Engine gap (MXFP8 unimplemented → silent DelayedScaling fallback → amax history corrupted by checkpoint recompute). Outcome: train BF16, add a loud guard, keep a parked branch to test recompute-safe FP8 recipes later. *Lesson:* controlled single-variable reproductions are the ground truth; sanity gates must match production accumulation settings.
- **Migration decisions (Unsloth).** A thorough plan exists to move to a 4-bit Unsloth path for VRAM headroom and possible throughput, but it implies a library downgrade and is explicitly framed as a *candidate to benchmark*, not an adopted decision. *Lesson:* on novel hardware, treat throughput claims as hypotheses to measure, and keep the validated BF16/FP8 branches until a head-to-head exists.
- **Reliability stack.** Watchdog, notifier, status bot, and auto-resume improved uptime on multi-day runs but did not change any scientific conclusion. *Lesson:* separate "changed a result" infra (masking, format bridge) from "improved operations" infra when reporting.

---

## Section 8 — The Project's Current Mental Model (for a new engineer)

If you joined tomorrow, internalize these:

- **Tool-calling has two regimes.** *Single-turn* (read a request, emit one or more correct calls) is largely solved here. *Multi-turn / agentic* (consume tool results, ask for missing info, know when to stop or abstain) is the open frontier.
- **BFCL is the canonical metric, and it is handler-sensitive.** Twelve categories; the multi-turn four are where the work is. Never quote a number without knowing the handler and format it was produced under; only post-format-fix "authoritative" columns count.
- **Datasets, by role:** xLAM = single-turn format breadth; ToolACE = multi-turn continuity (tool-result reinjection); ToolMind = deep dependency chains *but* 100% tool-completing with no abstention and some schema noise (`type:"dict"`, extra fields). The blend is ~48% xLAM / ~32% ToolACE / ~20% ToolMind.
- **Dataset composition predicts category performance.** A category improves when matching behavior is present and declines when it's absent or counter-exemplified. The most important *absence* is "function-absent → abstain": ~0 true examples in 50k.
- **Multi-turn behavior is a trade-off, not a free add.** Each capability added so far has moved single-turn up and one or more multi-turn/abstention categories down. The untrained model's 30.25% multi-turn remains the bar to beat.
- **Evaluation methodology is part of the science.** `eval_loss` does not predict multi-turn; checkpoint selection uses BFCL multi-turn. Gate precision/throughput changes at production settings. Verify masking and format before spending GPU hours.

---

## Section 9 — Leadership Narrative (neutral language)

**Where we started.** Our goal is a compact, deployable 8-billion-parameter model that turns plain-language requests into correct software/API calls — the kind of capability that lets an assistant actually *do* things (look something up, file a request, automate a step), not just describe them. We measure this on a public industry benchmark (BFCL).

**The first discovery.** Out of the box, the base model understands tools but writes them in the wrong format, so it scores near zero on individual calls. A short round of fine-tuning fixed this completely: single-turn tool calling rose to roughly 86–96%, which is at or near the best published results for a model this size. For the most common, highest-value pattern — "understand the request, make the right call" — the model is now strong, and we can demonstrate it live, including several tools called in parallel.

**The central research insight.** As we taught the model to be excellent at individual calls, we observed that its ability to handle longer, back-and-forth conversations declined. We studied this carefully and learned two things: first, that single-skill training reduces a different, pre-existing skill; and second — more usefully — that we can *predict* exactly which conversational skills will move, up or down, from the composition of the training data. In one case we forecast a specific reduction before training and the result matched.

**What we learned about the data.** Multi-turn ability depends on the *kinds of behavior* present in the training examples, not the sheer amount. Our richest multi-turn dataset teaches the model to keep working until it completes a task with a tool — a good behavior in most cases, but it under-represents an important complementary behavior: recognizing when no available tool fits, and pausing to ask or to decline. That specific behavior is where most of the remaining gap sits. This is a precise, addressable finding, not a mystery.

**Decisions this produced.** We shifted from "add more general data and re-measure" to "diagnose the data against the benchmark, then generate data for the exact behaviors we're missing." We built a pipeline where a larger teacher model generates high-quality examples of the missing behaviors (asking for a missing detail, stopping cleanly, declining gracefully), with a 93% acceptance rate and reliable formatting.

**On the engineering side.** We hardened how we measure results (a benchmark-format bridge that removed a class of false negatives), improved training reliability (automatic recovery and remote monitoring for multi-day runs), and investigated a faster training mode (FP8). The FP8 study reached a clear, well-evidenced conclusion: it is not yet supported on our specific GPU generation, so we train in the fully supported mode and have flagged the path for revisiting when vendor support arrives.

**Where we are and where we're going.** Single-turn tool calling is in strong shape. Multi-turn is the active frontier, and we now understand it well enough to target it directly with purpose-built data, followed by preference-based refinement. The next phase tests whether the behavior-specific data closes the measured gaps.

---

## Section 10 — Presentation Recommendations (structure only)

**Recommended 12-slide arc:**

1. **Title + mission** — one line: reliable tool-calling in a compact, deployable model.
2. **The problem, plainly** — talking vs. *doing*; why correct calls are hard; the two benchmarks (BFCL primary).
3. **Live demo / recording** — open with the hook: plain English → correct calls, including parallel. *(Strongest impression; lead with it.)*
4. **The journey (one timeline slide)** — Base → EXP-1 → EXP-2 → EXP-3, with the one-line question each asked.
5. **Result: single-turn — the win** — bar chart, big "~96%," "at/near best-in-class for 8B."
6. **The central insight** — single-skill training trades against multi-turn; *and* we can predict it from data composition.
7. **Why multi-turn moves** — the "complete-via-tool vs. recognize-absence-and-pause" framing; name `miss_func` as the specific gap. *(Most important conceptual slide.)*
8. **From diagnosis to data** — the diagnose → generate → retrain loop; teacher pipeline at 93% yield, reliable formatting. *(Methodology "wow.")*
9. **Engineering hardening** — measurement bridge, reliability stack, FP8 conclusion (one line each).
10. **Data hygiene** — clean train/eval separation, contamination checks. *(Credibility.)*
11. **Roadmap** — **EXP4 (planned): retrain from base on a behavior-balanced blend** (30k base + 10k ToolMind + 10k synthetic clarify/abstain/stop_loop) → re-measure multi-turn with the correct handler → preference refinement (DPO). Footnote the supporting Research Tracks (BF16 now; Unsloth a benchmarked candidate; MXFP8/FP8 parked pending sm_121).
12. **Closing** — "single-turn is strong; multi-turn is the frontier, and we now know precisely how to attack it."

**Key messages (in priority order):** (1) single-turn solved; (2) we understand the multi-turn trade-off and its specific cause; (3) we can predict category outcomes from data; (4) we have a targeted method to close the gap.

**Supporting evidence to show:** canonical single-turn and multi-turn tables from sheet2; the predicted-vs-actual dataset-audit example; the teacher-pipeline yield.

**Visuals worth showing:** the branching experiment tree; a single-turn bar chart with a large number; a simple "data behavior ↔ benchmark category" mapping; the diagnose→generate→retrain loop diagram.

**Emphasize:** single-turn result; the predictive dataset-audit story; the targeted-data method.

**Keep in backup slides:** per-category multi-turn deltas; the FP8 root-cause detail; handler/format history; TauBench (mention only if asked, with the reliability caveat); DPO/DoRA/Unsloth specifics (planned, unevaluated). `live_relevance` should be presented carefully or held back — part of its movement is evaluation sensitivity, not confirmed capability change.

---

## Final — The Three Most Important Things This Project Taught Us After Four Weeks

1. **Format competence is cheap; conversational competence is the real problem.** An 8B model learns near-state-of-the-art single-turn tool calling in a few hundred steps, but the valuable, hard skill is multi-step interaction — and single-skill training reduces it. The frontier is multi-turn, and we can now state that precisely.

2. **What the data *does* — and what it *omits* — predicts benchmark behavior more than how much data there is.** Category performance tracks the presence or absence of matching behaviors in the training set. The single most consequential omission is "recognize that no tool fits, and pause or decline," which is essentially absent from our data and is where most of the remaining gap lives. This converts a vague "multi-turn is weak" into a specific, buildable fix.

3. **Measurement is part of the experiment.** The benchmark handler/format, the loss-vs-task-metric distinction, and precision-mode validation each changed whether a result was real. The durable methodology lessons — fix the eval contract first, never select on `eval_loss` for multi-turn, gate hardware features at production settings, and diagnose data against the benchmark before spending GPU time — are as valuable as any single model checkpoint.

*End of narrative audit.*
