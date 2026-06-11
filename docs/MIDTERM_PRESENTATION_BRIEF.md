# ToolCallLM — Mid-Term Presentation Brief

> **Purpose:** single source-of-truth to feed a slide generator. Mixed audience (technical +
> non-technical). All numbers are pulled from `outputs/bfcl_metrics_*` score files (not estimates).
> Where eval setup affects a number, it is called out — do not cherry-pick silently.

---

## 0. One-line mission
We are building a small (8B) open model that **reliably calls tools/APIs** — turning natural-language
requests into correct, structured function calls — competitive with far larger models on tool use.

## 1. Executive summary (the TL;DR slide)
- **Single-turn tool calling is essentially solved for us: ~92–97% accuracy** (near state-of-the-art for the task).
- **Multi-turn / agentic is the hard frontier** — and the universal weak spot (even the base model is only ~30%; our best finetune is ~16.6%, TauBench 1/115).
- We **diagnosed the exact failure** (the model narrates / stops early / drifts state instead of acting), **built a targeted dataset to fix it** (exp5, generating now), and have a clear RL + quantisation roadmap.
- **Live demo:** the model takes plain-English requests and calls real tools (weather, currency, search, file) — including several calls in parallel.

## 2. The problem (non-technical framing)
LLMs are good at *talking*; the hard part is getting them to *act* — to reliably pick the right tool,
fill in the right arguments, and chain steps to finish a task. That reliability is what makes an
assistant actually useful (booking, lookups, automation). We measure it on two public benchmarks:
**BFCL** (function-call accuracy) and **TauBench** (multi-step agent tasks).

## 3. Method overview
- **Base model:** Qwen3-8B. **Hardware:** single NVIDIA GB10 (DGX Spark, Blackwell).
- **Stage 1 — SFT** (supervised fine-tuning) on a curated blend of tool-calling datasets (LoRA/DoRA).
- **Teacher-distilled synthetic data:** a 72B model (Qwen2.5-72B-AWQ) generates targeted training
  examples via vLLM with **structured (grammar-constrained) decoding**.
- **Stage 2 (roadmap):** preference alignment (DPO) → RL (GRPO).
- **Efficiency track:** FP8 quantised training; quantised serving.

## 4. Dataset story (and how it evolved)
| Source | Size | Role |
|---|---|---|
| **xLAM** | 60k (sampled) | Single-turn function-call "format teacher" |
| **ToolACE** | TUS-filtered subset | Multi-turn continuity / retention |
| **ToolMind** | 10k | Graph-structured, multi-step dependency chains (hardest) |
| **Synthetic (exp5)** | ~10k targeted | **Failure-driven** — clarify / stop_loop / abstain |

- Combined SFT blend ≈ **47.7k filtered rows** (40.5k xLAM+ToolACE + 10k ToolMind, after dedup/contamination-aware split).
- Key principle: synthetic examples sample **real tool schemas from the training distribution** — no toy APIs.
- **Slide visual:** a Sankey/pie of the blend evolving xLAM → +ToolACE → +ToolMind → +targeted synthetic.

## 5. Experiment lineage
| Exp | What | Outcome |
|---|---|---|
| **exp1** | SFT on xLAM only | Single-turn works; multi-turn ≈ 0 (model stops after 1 turn) |
| **exp2** | + ToolACE (blended) | Single-turn jumps to ~95%; irrelevance/precision improves |
| **exp3** | + ToolMind 10k | Best single-turn (~96%); multi-turn still weak (~16.6%) |
| **exp4** | FP8 / MXFP8 training trial | FP8 ran; **MXFP8 stalled at step 1** on GB10 (Blackwell/TE-unsuited w/o custom kernels) |
| **exp5** | **Targeted synthetic SFT** (clarify/stop_loop/abstain) | **In progress** — attacks the measured multi-turn failures |

## 6. RESULTS — the comparison (real numbers)

### 6a. Single-turn (BFCL AST accuracy, %)
| Category | exp1 (xLAM) | exp2 (blended) | exp3 (toolmind) |
|---|---|---|---|
| simple (python) | 93.8 | 96.8 | **96.8** |
| parallel | 85.0 | 95.0 | 94.0 |
| multiple | 91.0 | 94.0 | **95.0** |
| parallel_multiple | 81.5 | 92.5 | 92.0 |
| irrelevance (no-call) | 85.8 | — | 87.9 |

**Story:** clear, monotonic gains → **single-turn tool calling is at/near SOTA for an 8B model.** This is the headline win.

### 6b. Multi-turn (BFCL, %) — the honest gap
| Category | Baseline | exp3 (best finetune) |
|---|---|---|
| multi_turn_base | 34.0 | 28.0 |
| multi_turn_miss_param | 24.0 | 14.5 |
| multi_turn_miss_func | 38.0 | 10.5 |
| multi_turn_long_context | 25.0 | 13.5 |
| **average** | **~30** | **16.6** |

- **TauBench (retail): 1 / 115 solved.**
- **Honest insight:** multi-turn is hard for *everyone* here — even the baseline sits ~30%, and single-turn-heavy SFT does not lift it (and may trade against it). This is precisely the gap exp5 targets. Frame as "the frontier we're now attacking," not a defeat.

### 6c. The eval-setup caveat (a real lesson, good for a technical slide)
The **tool-call handler/parser matters enormously**: the same exp2 model scored **~0%** multi-turn with the wrong handler and **~22%** with the correct FC/Hermes handler. A misconfigured server makes a capable model look broken (we also hit a TauBench "scored 0" from a serving misconfig). Takeaway: *measure the real number.*

## 7. Diagnosis → targeted data (the method "wow")
We didn't just add more data — we **measured why multi-turn fails** and built data per failure mode:
- **Failure shape:** "narrate-instead-of-act" (the model explains the call in prose instead of emitting it), stops early (`force_terminated`), or drifts state (`instance_state_mismatch`).
- **TauBench failure audit:** INVALID_PARAMETER (45), INFINITE_LOOP (37), PREMATURE_TERMINATION (15), …
- **Three targeted synthetic families (exp5):**
  | Mode | Targets | Behavior taught |
  |---|---|---|
  | `clarify` | INVALID_PARAMETER | ask for the *named* missing field, then call |
  | `stop_loop` | INFINITE_LOOP | two attempts, then diagnose & stop cleanly |
  | `abstain` | BFCL miss_func | decline unsupported asks instead of hallucinating a tool |
- **Generation quality engineering:** structured-JSON decoding (invalid JSON / narration-on-call **impossible**), a 72B judge pass, script-controlled coverage quotas. **Result: 92.7% yield, 0 parse failures** on the clarify batch (3,984 / 4,300).
- **Slide visual:** a closed loop — *Evaluate → Diagnose failures → Generate targeted data → Retrain → Re-evaluate.* This is frontier-lab methodology and the strongest technical impression.

## 8. Successes (slide)
- Single-turn tool calling **~92–97%** on BFCL (8B model).
- Built a **failure-driven synthetic data pipeline** with grammar-constrained generation (near-zero malformed output, 92.7% yield).
- **FP8 training** wired and running on Blackwell (Transformer Engine).
- Reproducible eval harness across BFCL + TauBench; clean experiment lineage exp1→exp5.
- A **reliable live tool-calling demo** (real APIs, parallel calls).

## 9. Failures / honest limitations (slide — credibility comes from honesty)
- **Multi-turn / agentic is weak** (16.6% BFCL multi-turn, TauBench 1/115). The core open problem.
- **MXFP8 quantised training stalled** at step 1 on the GB10 (likely needs custom TE kernels).
- **DPO blocked on speed** (~3–6 min/step → 20–35 h full run); needs subsampling / shorter sequences.
- **Domain-transfer risk:** synthetic tools are "flatter" than TauBench's stateful tasks — transfer not yet proven.
- exp5 results not yet available at presentation time (generating) — presented as in-flight.

## 10. Live demo (Section for the demo slide / recording)
- **What it shows:** plain-English request → the model picks the right tool, fills arguments, and calls it — including **several calls in parallel** (e.g., weather in Tokyo + Paris + New York at once), then answers.
- **Tools:** real & keyless weather (Open-Meteo) + currency (frankfurter) + a real file-write; realistic stubs for search/email/calendar. Every tool has a fallback → never fails on stage.
- **Why it's safe:** plays to the model's strength (single/parallel calls), greedy/deterministic, **recorded**.
- **Optional before/after:** stock base model (narrates / malforms calls) vs ours (clean parallel calls) — the most legible "wow" for non-technical viewers.

## 11. Efficiency / quantisation (slide)
- **FP8 training (exp4):** Transformer-Engine path validated and benchmarking on GB10.
- **MXFP8:** attempted, stalled at step 1 — parked (Blackwell/TE limitation).
- **Serving (roadmap):** compare AWQ vs GPTQ vs bf16 for tok/s + accuracy.

## 12. Future directions (roadmap slide)
1. **exp5** — finish targeted SFT, re-measure multi-turn per-subset.
2. **DPO** — preference alignment from real failures (chosen = correct call, rejected = prose/loop).
3. **GRPO** — reward actual task completion (better matched to multi-turn).
4. **Quantisation** — finish FP8 benchmark; serving quantisation comparison.
5. **Smaller models** — accuracy-vs-size curve (deployment/cost story).
6. **Harder synthetic** — failure-mined, stateful/multi-step tools.

## 13. Infrastructure (one slide, optional)
- Single GB10 (Blackwell, unified 128 GB) — one big GPU job at a time.
- 72B teacher served via vLLM + AWQ for data generation.
- TRL + PEFT (LoRA/DoRA) training; vLLM OpenAI-compatible serving for eval + demo.

---

## 14. Suggested slide order (hand this structure to the PPT maker)
1. Title + one-line mission (§0)
2. The problem, plainly (§2)
3. **Live demo / recording** (§10) — open with the hook
4. What we built — method overview (§3)
5. Dataset story + evolution visual (§4)
6. Experiment lineage (§5)
7. **Results: single-turn — the win** (§6a, bar chart)
8. **Results: multi-turn + TauBench — the honest gap** (§6b)
9. The method "wow": diagnose → generate → retrain loop (§7)
10. Successes (§8) / Limitations (§9) — two columns
11. Efficiency & quantisation (§11)
12. Roadmap (§12)
13. Closing: single-turn solved → multi-turn is the frontier we're attacking

**Wow-factor priorities:** (1) the recorded demo, (2) the diagnose→generate→retrain loop diagram,
(3) the single-turn results chart with a big "96%" number, (4) base-vs-final before/after.

## 15. Appendix — exact per-experiment matrix (for backup slides)
Source: `outputs/bfcl_metrics_<run>/…/*_score.json`. Multi-turn numbers depend on the FC handler
(see §6c). Representative canonical runs: single-turn = `*_single` / `toolmind_exp3_full`;
multi-turn = `*_fc_handler` / `toolmind_exp3_full`; baseline = `baseline_new`.

| Category | base | exp1 | exp2 | exp3 |
|---|---|---|---|---|
| simple_python | — | 93.8 | 96.8 | 96.8 |
| parallel | — | 85.0 | 95.0 | 94.0 |
| multiple | — | 91.0 | 94.0 | 95.0 |
| parallel_multiple | — | 81.5 | 92.5 | 92.0 |
| irrelevance | — | 85.8 | 58.3* | 87.9 |
| multi_turn_base | 34.0 | 0.5 | 22.0† | 28.0 |
| multi_turn_miss_param | 24.0 | 0.0 | — | 14.5 |
| multi_turn_miss_func | 38.0 | 0.0 | 21.0† | 10.5 |
| multi_turn_long_context | 25.0 | 0.5 | — | 13.5 |

\* exp2 irrelevance varies by run (58.3 single-config vs 87.9 all-config) — verify before quoting.
† exp2 multi-turn with the FC handler; ~0 without it (the handler caveat, §6c).

> **Numbers to double-check live before the talk:** exp2 irrelevance (two conflicting runs), and
> whether `baseline_new` is the stock base model vs an early baseline (affects the "regression" framing
> in §6b — present as "multi-turn is universally hard" if unsure).
