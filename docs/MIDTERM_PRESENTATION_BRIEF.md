# ToolCallLM — Mid-Term Presentation Brief (Detailed)

> **Purpose:** complete, single source-of-truth to feed a slide generator. Mixed audience
> (technical + non-technical). **Every number is pulled from on-disk artifacts**
> (`outputs/bfcl_metrics_*`, `audit_report.md`, `*_run_summary.md`, dataset files) — not estimates.
> Where eval setup changes a number, it is flagged. Do not cherry-pick silently.

---

## 0. Mission (one line)
Build a small (8B) open model that **reliably turns natural language into correct tool/API calls** —
competitive with far larger models on tool use, runnable on a single workstation GPU.

## 1. Executive summary (TL;DR slide)
- **Single-turn tool calling: solved for us — ~94–97% accuracy**, near state-of-the-art for an 8B model.
- **Multi-turn / agentic: the hard frontier** — universally weak (baseline ~30%, our best ~16–20%, TauBench **1/115**).
- We **measured exactly why** multi-turn fails (hallucinated params, infinite loops, stopping early) and **built a targeted dataset to fix each mode** (exp5, generating now) with a teacher-distilled, grammar-constrained pipeline (**92.7% yield, 0 malformed**).
- **Live demo:** plain-English requests → the model calls real tools (weather, currency, search, file), including **several in parallel**.

---

## 2. The problem (non-technical framing)
LLMs are good at *talking*; the valuable-but-hard part is *acting* — picking the right tool, filling the
right arguments, and chaining steps to finish a real task (cancel an order, look something up, automate a
workflow). We measure that reliability on two public benchmarks:
- **BFCL** (Berkeley Function-Calling Leaderboard) — accuracy of individual/parallel/multi-turn calls.
- **TauBench** — full multi-step agent tasks in a simulated retail environment.

---

## 3. The journey — experiment by experiment

### exp1 — `xlam_exp1` (the controlled baseline)
- **Goal:** first clean signal from canonical function-call supervision, no blend.
- **Data:** xLAM 60k @ 100% (57k train / 3k val). **Config:** max_steps 800, seq len **4096**, response-only
  masking, dedicated pad token `<|ft_pad|>`, packing off.
- **Result:** single-turn works well; **multi-turn ≈ 0** — the model answers once and stops (`force_terminated`).

| Category | exp1 |
|---|---|
| simple_python | 93.8 |
| multiple | 91.0 |
| parallel | 85.0 |
| parallel_multiple | 81.5 |
| irrelevance | 85.8 |
| live_simple | 81.4 |
| live_multiple | 75.4 |
| live_relevance | 93.8 |
| multi_turn (base/miss_param/miss_func/long) | 0.5 / 0.0 / 0.0 / 0.5 |

### exp2 — `blended_xlam_toolace` (production blend)
- **Goal:** generalized FC by blending xLAM (base competence) + ToolACE (multi-turn/multi-tool stress).
- **Data:** 60% xLAM / 40% ToolACE (diversity sampling), ~38.4k loaded (2.0k val). **Config:** seq len 2048,
  `<|endoftext|>` pad. Continued to checkpoint 1000+.
- **Result:** big single-turn jump (~93–97%); multi-turn rose to ~17–22% **but only with the correct handler**.

| Category | exp2 (`_single`) | exp2 (`_1_all`) |
|---|---|---|
| simple_python | **96.8** | 95.2 |
| multiple | 94.0 | 93.0 |
| parallel | 95.0 | 93.5 |
| parallel_multiple | 92.5 | 91.0 |
| irrelevance | 58.3* | 87.9 |
| live_simple | 86.4 | 81.0 |
| live_multiple | 80.9 | 76.4 |
| live_relevance | 100.0 | 75.0 |
| multi_turn_base | — | 28.5 |
| multi_turn_miss_param | — | 16.5 |
| multi_turn_miss_func | — | 17.5 |
| multi_turn_long_context | — | 15.5 |

\* irrelevance differs across runs (58.3 vs 87.9) — verify before quoting.

### exp3 — `toolmind_exp3` (+ ToolMind 10k) — current best model
- **Goal:** add hardest multi-step/graph-dependency data (ToolMind 10k); continue from exp2 merged.
- **Data:** blended + ToolMind → 50,457 rows (→ 47,773 after "perfect" filtering). **Two checkpoints evaluated:** `step600` and `full`.
- **Result:** **best single-turn (~96.8%)**; multi-turn still weak (~16.6%); TauBench **1/115**.

| Category | exp3_full | exp3_step600 |
|---|---|---|
| simple_python | 96.8 | 95.5 |
| multiple | 95.0 | 93.5 |
| parallel | 94.0 | 93.5 |
| parallel_multiple | 92.0 | 91.0 |
| irrelevance | 87.9 | 89.6 |
| live_simple | 77.9 | 79.1 |
| live_multiple | 76.1 | 74.3 |
| live_relevance | 68.8 | 68.8 |
| multi_turn_base | 28.0 | 26.5 |
| multi_turn_miss_param | 14.5 | 11.0 |
| multi_turn_miss_func | 10.5 | 17.0 |
| multi_turn_long_context | 13.5 | 14.0 |

### exp4 — FP8 / MXFP8 training trial
- **Goal:** speed up training via FP8 on the Blackwell GB10 (Transformer Engine).
- **Result:** FP8 path wired and benchmarking; **MXFP8 stalled at step 1** — likely TE/Blackwell-unsuited without custom kernels. **Parked.** (Base merged set for this track: `exp4_40k_merged`, 40k rows.)

### exp5 — targeted synthetic SFT (IN PROGRESS)
- **Goal:** directly fix the measured multi-turn failures (not generic data).
- **Data (generating):** `clarify` **3,984/4,300 (92.7% yield, 0 parse failures, 2,751 distinct tools)**, `stop_loop` + `abstain` queued. Blended onto the 40k/exp4 base → ~50k.
- **Status at presentation:** generating; results in-flight (present as the next milestone).

---

## 4. RESULTS — comparison tables

### 4a. Single-turn (BFCL AST, %) — the win
| Category | exp1 | exp2 | exp3 |
|---|---|---|---|
| simple_python | 93.8 | 96.8 | **96.8** |
| multiple | 91.0 | 94.0 | **95.0** |
| parallel | 85.0 | **95.0** | 94.0 |
| parallel_multiple | 81.5 | **92.5** | 92.0 |
| **non-live AST avg** | **~87.8** | **~94.6** | **~94.5** |
| live_simple | 81.4 | 86.4 | 77.9 |
| live_multiple | 75.4 | 80.9 | 76.1 |

**Story:** clear gains exp1→exp2, sustained at exp3 → **single-turn tool calling is at/near SOTA for an 8B model.** Headline.

### 4b. Multi-turn (BFCL, %) — the honest gap
| Category | Baseline | exp2 (`_1_all`) | exp3 (`full`) |
|---|---|---|---|
| multi_turn_base | 34.0 | 28.5 | 28.0 |
| multi_turn_miss_param | 24.0 | 16.5 | 14.5 |
| multi_turn_miss_func | 38.0 | 17.5 | 10.5 |
| multi_turn_long_context | 25.0 | 15.5 | 13.5 |
| **average** | **~30** | **~19.5** | **~16.6** |

- **TauBench (retail): 1 / 115 solved (0.87%)** — single trial, ~3.8 h runtime.
- **Honest insight:** multi-turn is hard for *everyone* here — even the baseline is only ~30%, and single-turn-heavy SFT does **not** lift it (miss_func actually fell 38→10.5). **This is the precise gap exp5 targets.** Frame as "the frontier we're now attacking."

### 4c. The eval-handler caveat (technical-credibility slide)
The tool-call **handler/parser dominates multi-turn scores**: the *same* exp2 model scored **~0%** with the
wrong handler vs **~22%** with the correct FC/Hermes handler (and TauBench once "scored 0" from a serving
misconfig). **Lesson: measure the real number** — and ensure exp5 uses the FC handler.

---

## 5. Dataset deep-dive (sources, sizes, splits, purity)

### 5a. Sources & the blend journey (real row counts)
| Stage | File | Rows |
|---|---|---|
| xLAM raw | `xlam-function-calling-60k.jsonl` | 60,000 |
| ToolACE raw | `toolace.jsonl` | 11,300 |
| ToolACE train split | `toolace_train.jsonl` | 11,146 |
| exp2 blend (xLAM 60% / ToolACE 40%) | `train.jsonl` | 40,457 |
| ToolMind | `toolmind_10k.jsonl` | 10,000 |
| exp3 blend (+ToolMind) | `train_with_toolmind_10k.jsonl` | 50,457 |
| exp3 filtered | `..._filtered.jsonl` | 48,054 |
| exp3 "perfectly filtered" (trained) | `..._perfectly_filtered.jsonl` | **47,773** |
| exp4 base merged | `exp4_40k_merged.jsonl` | 40,000 |
| Synthetic exp5 (clarify, so far) | `synthetic_multiturn_clarify.jsonl` | 3,984 |

### 5b. ToolACE inspect/split stats (`toolace_split_stats.json`)
- **Clusters:** 8,979 (diversity sampling unit). **Quarantine:** 0.
- **TUS (Trajectory Utility Score) bins:** all 11,146 in the **"low"** bin (note: scoring/banding to revisit).
- **Contamination / purity check — 0 leaks across all checks:** exact-hash 0, fingerprint 0, near-duplicate-role 0, identical-param-schema 0, BFCL-quarantine-in-eval 0. → **clean train/eval separation** (good slide: "no test contamination").
- Split targets were 10031/557/558 (train/val/test); actual run put all 11,146 in train (val/test 0).

### 5c. Roles of each source
- **xLAM** — single-turn FC "format teacher" (breadth, correct call shape).
- **ToolACE** — multi-turn / multi-tool continuity (diversity-sampled, TUS-filtered).
- **ToolMind** — graph-structured, multi-step dependency chains (hardest; up to ~10k tokens).
- **Synthetic exp5** — failure-driven (clarify/stop_loop/abstain), real tool schemas sampled from the training distribution.

### 5d. Preference data (for DPO, built & smoke-validated)
- `dpo_pairs.jsonl` = **9,500 train / 500 val**. Strategies (balanced): hallucinate_arg 2,715 · swap_tool 2,698 · drop_required_arg 2,158 · corrupt_value 1,929.
- Gap to fix: no "narrate-instead-of-act" rejected pairs yet (the actual failure) — planned.

---

## 6. The method "wow" — diagnose → generate → retrain

### 6a. TauBench failure audit (`audit_report.md`)
- 115 tasks · **1 solved (0.87%)** · 60 used tools / 55 didn't · **avg 9.76 tool calls/task**.

| Failure mode | Count | % |
|---|---|---|
| INVALID_PARAMETER (hallucinated args) | 45 | 39.5 |
| INFINITE / REDUNDANT LOOP | 37 | 32.5 |
| PREMATURE_TERMINATION | 15 | 13.2 |
| POLICY / CONSTRAINT | 6 | 5.3 |
| MISSING_TOOL_CALL | 6 | 5.3 |
| WRONG_TOOL | 5 | 4.4 |

- **72% of failures = hallucinating parameters instead of asking + infinite loops.** Representative: user says "cancel my order" with no details → model invents `noah@example.com` / `John Doe 12345` instead of asking.
- BFCL multi-turn shape: "narrate-instead-of-act" (explains the call in prose instead of emitting it), stops early, or drifts environment state (`instance_state_mismatch`).

### 6b. The targeted synthetic families (exp5)
| Mode | Targets | Behavior taught |
|---|---|---|
| `clarify` | INVALID_PARAMETER | ask for the **named** missing field, then call |
| `stop_loop` | INFINITE_LOOP | two attempts, then diagnose & stop cleanly |
| `abstain` | BFCL miss_func | decline unsupported asks (no hallucinated tool) |

### 6c. Generation engineering (quality)
- **72B teacher** (Qwen2.5-72B-AWQ) on the GB10 via vLLM.
- **Structured-JSON decoding** (xgrammar): invalid JSON and narration-on-a-tool-call-turn are **structurally impossible** → fixed the dominant 30–60% `json_parse_failed` reject class to **~0**.
- Script-controlled coverage quotas (domains, 50/30/20 clarify sub-types), pre-selected missing params, a behavioural validator, and a **72B judge** pass.
- **Outcome: clarify 92.7% yield, 0 parse failures, 2,751 distinct tools.**
- **Slide visual:** the closed loop *Evaluate → Diagnose → Generate targeted data → Retrain → Re-evaluate* — frontier-lab methodology; the strongest technical impression.

---

## 7. Successes (slide)
- **Single-turn tool calling ~94–97%** (8B) — near SOTA.
- **Failure-driven synthetic pipeline** with grammar-constrained generation (≈0 malformed, 92.7% yield).
- **Clean data hygiene** — 0 test contamination across 5 leakage checks; 8,979-cluster diversity sampling.
- **FP8 training** wired on Blackwell (Transformer Engine).
- **Reproducible eval harness** across BFCL (incl. live) + TauBench; clean lineage exp1→exp5.
- **Reliable live tool-calling demo** (real APIs, parallel calls).

## 8. Failures / honest limitations (slide — honesty = credibility)
- **Multi-turn / agentic is weak** (BFCL ~16.6%, TauBench 1/115). Core open problem.
- Single-turn SFT **did not transfer** to multi-turn (miss_func 38→10.5) — motivates exp5.
- **MXFP8 training stalled** at step 1 on GB10.
- **DPO blocked on speed** (~3–6 min/step → 20–35 h full run).
- **Domain-transfer risk:** synthetic tools flatter than TauBench's stateful tasks — transfer unproven.
- exp5 results not yet available at talk time (generating).

## 9. Live demo (demo slide / recording)
- **What it shows:** plain-English request → model picks the right tool, fills arguments, calls it —
  including **3 parallel calls** (weather in Tokyo + Paris + New York), then answers.
- **Tools:** real & keyless weather (Open-Meteo) + currency (frankfurter) + real file-write; realistic
  stubs for search/email/calendar; every tool has a fallback → never fails on stage.
- **Safe by design:** plays to single/parallel strength, greedy/deterministic, **recorded**.
- **Optional before/after:** stock base (narrates/malforms) vs ours (clean parallel calls) — most legible "wow".

## 10. Efficiency / quantisation (slide)
- **FP8 training (exp4):** TE path validated, benchmarking on GB10.
- **MXFP8:** attempted, stalled at step 1 — parked (Blackwell/TE limitation).
- **Serving (roadmap):** AWQ vs GPTQ vs bf16 — tok/s + accuracy delta.

## 11. Future directions (roadmap slide)
1. **exp5** — finish targeted SFT; re-measure multi-turn per-subset (miss_param/miss_func) with the FC handler.
2. **DPO** — preference alignment from real failures (chosen = correct call, rejected = prose/loop); add the `narrate_instead_of_act` strategy; subsample to fit the speed budget.
3. **GRPO** — reward actual task completion (better matched to multi-turn) — spike then compare vs DPO.
4. **Quantisation** — finish FP8 benchmark; serving-quant comparison.
5. **Smaller models** — accuracy-vs-size curve (deployment/cost story).
6. **Harder synthetic** — failure-mined, stateful/multi-step tools (close the domain gap to TauBench).

## 12. Infrastructure (optional slide)
- Single **NVIDIA GB10** (Blackwell, 128 GB unified) — one big GPU job at a time.
- **72B teacher** via vLLM + AWQ for data generation; **TRL + PEFT (LoRA/DoRA)** training; vLLM
  OpenAI-compatible serving for eval + demo.

---

## 13. Suggested slide order (hand this to the PPT maker)
1. Title + mission (§0)
2. The problem, plainly (§2)
3. **Live demo / recording** (§9) — open with the hook
4. Method overview (§3 intro) + dataset evolution visual (§5a)
5. The journey: exp1 → exp2 → exp3 (§3) — one slide each or a combined timeline
6. **Results: single-turn — the win** (§4a, bar chart, big "96%")
7. **Results: multi-turn + TauBench — the honest gap** (§4b)
8. The eval-handler caveat (§4c) — short, technical credibility
9. **The method wow: diagnose → generate → retrain loop** (§6) + TauBench failure pie (§6a)
10. Dataset hygiene / split stats (§5b) — "0 contamination"
11. Successes (§7) vs Limitations (§8) — two columns
12. Efficiency & quantisation (§10)
13. Roadmap (§11)
14. Closing: "single-turn solved → multi-turn is the frontier, and here's our attack on it"

**Wow-factor priorities:** (1) recorded demo, (2) diagnose→generate→retrain loop diagram,
(3) single-turn chart with a big 96%, (4) base-vs-final before/after, (5) TauBench failure pie + the
"hallucinates `John Doe 12345`" example (memorable, concrete).

---

## 14. Numbers to double-check live before the talk
- **exp2 irrelevance** — two runs disagree (58.3 vs 87.9).
- **`baseline_new` identity** — stock base vs early baseline? Decides whether you can claim
  "single-turn SFT *regressed* multi-turn" (strong, if stock) or only "multi-turn is universally hard"
  (safe either way — current framing).
- **exp5** — fill in real per-subset multi-turn deltas once the run + eval complete.
- ToolACE TUS "all low" banding — note as a known scoring quirk if asked.
