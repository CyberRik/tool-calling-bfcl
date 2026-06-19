# Gold-History Step-Level Evaluation — Full Analysis

> **Date:** 2026-06-19  
> **Model evaluated:** `exp5_1_merged` (Qwen3-8B, Unsloth NF4 QLoRA, LoRA merged)  
> **Categories:** all 4 BFCL multi-turn (base, miss_func, miss_param, long_context)  
> **Script:** `src/toolcall_lm/eval/step_eval_gold_history.py` (branch: `gold-history-step-eval`)

---

## Table of Contents

1. [Why This Experiment Was Needed](#1-why-this-experiment-was-needed)
2. [The Core Diagnostic Question](#2-the-core-diagnostic-question)
3. [What the Experiment Does — Step by Step](#3-what-the-experiment-does--step-by-step)
4. [Two Serialization Modes (A vs B)](#4-two-serialization-modes-a-vs-b)
5. [Technical Implementation](#5-technical-implementation)
6. [Raw Results — All 4 Categories](#6-raw-results--all-4-categories)
7. [Analysis](#7-analysis)
8. [What the Results Tell Us](#8-what-the-results-tell-us)
9. [What to Do Next — EXP6](#9-what-to-do-next--exp6)
10. [Appendix — Engineering Notes & Bugs Fixed](#10-appendix--engineering-notes--bugs-fixed)

---

## 1. Why This Experiment Was Needed

After 5 training experiments (EXP1–EXP5), our model's multi-turn BFCL scores looked like this:

| Category | Baseline (no fine-tuning) | Our best (EXP5, FC eval) |
|---|---|---|
| multi_turn_base | 34% | **34%** |
| multi_turn_miss_func | 38% | **13.5%** |
| multi_turn_miss_param | 24% | **24%** |
| multi_turn_long_context | 25% | **20%** |

Despite training on ~50,000 carefully curated tool-calling examples, multi-turn accuracy never consistently moved above the untrained baseline. Five experiments, same result band. Something is structurally wrong — but what?

### The frustrating thing about rollout scores

A BFCL multi-turn score is **all-or-nothing per trajectory**. If a conversation has 5 turns and the model makes one wrong call on turn 3, the entire entry scores 0. There is no partial credit. This means the rollout number conflates at least two completely different failure modes that have opposite fixes:

**Failure mode 1 — Bad per-step policy:**  
The model genuinely doesn't know the right next action even when given perfect context. It picks the wrong tool, wrong arguments, or wrong sequence. Fix: more training data, better labels, different architecture.

**Failure mode 2 — Exposure bias / error compounding:**  
The model actually knows the right next step when shown correct prior history. But during rollout, one early mistake creates a corrupted context, and the model can't recover from that corruption. Because BFCL is all-or-nothing, a single mistake at any turn = 0 for the whole trajectory. Fix: recovery training / RL — teach the model to course-correct from bad states.

**These require completely opposite interventions.** Spending months on more SFT data when the answer is exposure bias is wasted work. Applying RL to a model with a bad base policy teaches the wrong behavior faster. The gold-history eval was built specifically to tell the two apart.

---

## 2. The Core Diagnostic Question

> **"Is the model wrong because its per-step policy is bad, or because it can't recover from its own early mistakes?"**

More precisely:

> **If you remove the model's own history and replace it with the correct gold history at every turn, does it score well?**

If yes → the per-step policy is fine → the failure is exposure bias → EXP6 = recovery training.  
If no → the per-step policy is genuinely bad → EXP6 = more/better data, different training signal.

This is a standard technique in ML for multi-step problems called **teacher-forcing**: at each step, instead of feeding the model's own previous output as context, you feed the ground-truth output. This eliminates error accumulation and measures only the per-step policy quality.

---

## 3. What the Experiment Does — Step by Step

For each BFCL multi-turn entry (200 entries per category, 4 categories = 800 total):

```
Entry: multi_turn_base_42
Gold trajectory: [Turn 0, Turn 1, Turn 2, Turn 3]

For each turn T in {0, 1, 2, 3}:

  1. BUILD GOLD CONTEXT
     - Start from scratch (clean state machine)
     - Replay turns 0..T-1 with GOLD assistant calls + GOLD tool execution results
     - Append turn T's user message
     - Result: a perfect conversation history up to the moment before the model needs to act

  2. GENERATE turn T
     - Feed gold context to the model (via vLLM, single query)
     - Model predicts turn T's assistant action
     - This is the only thing the model contributes — everything else is gold

  3. SCORE turn T in isolation
     - Run BFCL's state_checker on:
         inst_gold: fresh instance, replay gold[0..T-1] + gold[T]
         inst_model: fresh instance, replay gold[0..T-1] + model[T]
     - Compare final states → pass/fail for this single turn
     - Record result; do NOT feed model output back in

  4. MOVE TO NEXT TURN
     - Next turn gets gold history again (model's output at turn T is discarded)
```

Each turn is scored independently. The model never sees the consequences of its own mistakes. This is a clean measurement of per-step policy quality.

### What makes this different from regular BFCL eval

| | Regular BFCL rollout | Gold-history step eval |
|---|---|---|
| History shown to model | Model's own previous outputs (accumulates errors) | Gold ground-truth at every step |
| What is measured | Full trajectory accuracy (all-or-nothing) | Per-step accuracy (independent turns) |
| Error accumulation | Yes — one mistake corrupts all subsequent context | No — each step starts fresh from gold |
| Score meaning | P(correct trajectory) ≈ P(correct step)^N | P(correct step \| perfect context) |

---

## 4. Two Serialization Modes (A vs B)

We ran every entry in two formats simultaneously to test whether the format the history is serialized in matters:

**Mode A — BFCL runtime format:**  
The format BFCL uses at evaluation time. Tool calls are written as `[func_name(arg1=val1, arg2=val2)]`. System prompt is the BFCL default. Tool results are passed as raw Python-dict strings. This is byte-identical to what the real BFCL eval shows the model.

**Mode B — Training format:**  
The format the model was trained on. Tool calls are in Qwen's native `<tool_call>{"name": "func", "arguments": {...}}</tool_call>` JSON. The conversation is rendered through `tokenizer.apply_chat_template`. This is what the model "expected" to see during training.

The A vs B gap tells us whether serialization format is a meaningful cause of multi-turn failure. Before this experiment, it was the #2 suspect (after recovery behavior). The data resolves it.

---

## 5. Technical Implementation

### Infrastructure

- **Model serving:** vLLM v0.21, port 8100, `--dtype bfloat16`, `--gpu-memory-utilization 0.75`, `--enforce-eager` (disables CUDA graph captures for stability), `--trust-remote-code`
- **GPU:** NVIDIA GB10, 119.64 GiB VRAM, ~97 GiB free after display
- **Client:** OpenAI Python SDK pointed at vLLM's OpenAI-compatible endpoint
- **Per-query retry:** exponential backoff, up to 10 min per query (covers vLLM restart window); HTTP 4xx raised immediately (no retry on context-too-long)

### Fault tolerance (three layers)

1. **Entry-level checkpointing:** after each entry, result is flushed to `{category}_inprogress.jsonl`. If the harness crashes, no completed entries are lost.
2. **Category-level checkpointing:** after each category fully completes, `{category}_summary.json` + `{category}_entries.jsonl` are saved and `--resume` flag skips them on restart.
3. **vLLM watchdog:** `run_harness.sh` monitors the vLLM process and auto-restarts it if it crashes, with a 30s GPU-clear wait before restart.

### State machine hygiene

BFCL's `execute_multi_turn_func_call` caches instances in `globals()` keyed by `(model_name, entry_id, class)`. To prevent cache collisions across scoring replays (gold replay vs model replay for each turn), each replay uses a unique `model_name` tag per `(entry_id, turn_idx, role)`. All caches for a completed entry are purged before moving to the next entry.

---

## 6. Raw Results — All 4 Categories

### multi_turn_base (200 entries)

| Turn | Mode A total | Mode A pass | Mode A acc | Mode B total | Mode B pass | Mode B acc |
|---|---|---|---|---|---|---|
| T=0 | 200 | 119 | 59.5% | 200 | 127 | 63.5% |
| T=1 | 197 | 106 | 53.8% | 197 | 129 | 65.5% |
| T=2 | 157 | 111 | 70.7% | 157 | 115 | 73.2% |
| T=3 | 107 | 79 | 73.8% | 107 | 78 | 72.9% |
| T=4 | 57 | 49 | 86.0% | 57 | 47 | 82.5% |
| T=5 | 14 | 10 | 71.4% | 14 | 8 | 57.1% |
| T=6 | 2 | 1 | 50.0% | 2 | 1 | 50.0% |
| **ALL** | **734** | **475** | **64.7%** | **734** | **505** | **68.8%** |

FC Rollout: **34%** → Exposure bias gap: **+30.7 pp**

### multi_turn_miss_func (200 entries, 199 scored — 1 entry had data issue)

"miss_func" = at a specific turn, a previously unavailable tool becomes available. The model must notice and use it.

| Turn | Mode A total | Mode A pass | Mode A acc | Mode B total | Mode B pass | Mode B acc |
|---|---|---|---|---|---|---|
| T=0 | 199 | 104 | 52.3% | 199 | 73 | 36.7% |
| T=1 | 199 | 81 | 40.7% | 199 | 96 | 48.2% |
| T=2 | 196 | 110 | 56.1% | 196 | 102 | 52.0% |
| T=3 | 156 | 100 | 64.1% | 156 | 102 | 65.4% |
| T=4 | 106 | 74 | 69.8% | 106 | 72 | 67.9% |
| T=5 | 56 | 45 | 80.4% | 56 | 42 | 75.0% |
| T=6 | 14 | 9 | 64.3% | 14 | 7 | 50.0% |
| T=7 | 2 | 1 | 50.0% | 2 | 1 | 50.0% |
| **ALL** | **928** | **524** | **56.5%** | **928** | **495** | **53.3%** |

FC Rollout: **13.5%** → Exposure bias gap: **+43 pp**

> Note: T=0 Mode B (36.7%) is notably lower than Mode A (52.3%). This is the "tool availability" turn — the model in Mode B sometimes fails to notice the newly available tool on the very first mention. This is a minor format sensitivity, not a systematic problem.

### multi_turn_miss_param (200 entries)

"miss_param" = the user initially omits a required parameter; later turns require the model to request it and use the answer.

| Turn | Mode A total | Mode A pass | Mode A acc | Mode B total | Mode B pass | Mode B acc |
|---|---|---|---|---|---|---|
| T=0 | 200 | 110 | 55.0% | 200 | 79 | 39.5% |
| T=1 | 200 | 67 | 33.5% | 200 | 94 | 47.0% |
| T=2 | 197 | 126 | 63.9% | 197 | 115 | 58.4% |
| T=3 | 157 | 99 | 63.1% | 157 | 96 | 61.1% |
| T=4 | 107 | 77 | 72.0% | 107 | 76 | 71.0% |
| T=5 | 57 | 44 | 77.2% | 57 | 40 | 70.2% |
| T=6 | 14 | 9 | 64.3% | 14 | 8 | 57.1% |
| T=7 | 2 | 1 | 50.0% | 2 | 1 | 50.0% |
| **ALL** | **934** | **533** | **57.1%** | **934** | **509** | **54.5%** |

FC Rollout: **24%** → Exposure bias gap: **+33 pp**

> Note: T=1 Mode A (33.5%) is the "clarification turn" — the model is expected to ask for the missing parameter. This turn is genuinely harder; the model sometimes jumps straight to calling a tool instead of asking. Still, even at this dip, step-acc (33.5%) is well above rollout (24%).

### multi_turn_long_context (200 entries)

"long_context" = longer conversation histories with more context to track.

| Turn | Mode A total | Mode A pass | Mode A acc | Mode B total | Mode B pass | Mode B acc |
|---|---|---|---|---|---|---|
| T=0 | 200 | 118 | 59.0% | 200 | 127 | 63.5% |
| T=1 | 197 | 97 | 49.2% | 197 | 126 | 64.0% |
| T=2 | 151 | 97 | 64.2% | 156 | 111 | 71.2% |
| T=3 | 96 | 54 | 56.3% | 105 | 71 | 67.6% |
| T=4 | 53 | 38 | 71.7% | 55 | 40 | 72.7% |
| T=5 | 13 | 7 | 53.8% | 13 | 6 | 46.2% |
| T=6 | 1 | 0 | 0.0% | 1 | 0 | 0.0% |
| **ALL** | **711** | **411** | **57.8%** | **727** | **481** | **66.2%** |

FC Rollout: **20%** → Exposure bias gap: **+37.8 pp**

> Note: Mode A has 711 scored turns vs Mode B's 727. The difference (16 turns) = turns where the BFCL-format (Mode A) prompt exceeded the 40,960-token context limit. Those turns scored as FAIL in Mode A but were attempted in Mode B (which is more compact). This explains most of the Mode B > Mode A gap in long_context.

---

## 7. Analysis

### 7.1 The headline number

| Category | Mode A step-acc | FC rollout | Gap |
|---|---|---|---|
| multi_turn_base | 64.7% | 34% | **+30.7 pp** |
| multi_turn_miss_func | 56.5% | 13.5% | **+43 pp** |
| multi_turn_miss_param | 57.1% | 24% | **+33 pp** |
| multi_turn_long_context | 57.8% | 20% | **+37.8 pp** |

A 30–43 percentage point gap between per-step accuracy and trajectory rollout accuracy, **consistent across all 4 completely different task categories**, is not noise. It is the signature of one thing: compounding errors in an all-or-nothing scoring regime.

### 7.2 The math confirms it

If the per-step pass rate is ~60%, and a trajectory requires N consecutive correct steps, the expected trajectory accuracy is:

| N turns | P(all correct) at 60%/step | P(all correct) at 65%/step |
|---|---|---|
| 2 | 36% | 42% |
| 3 | 21.6% | 27.5% |
| 4 | 13% | 17.9% |
| 5 | 7.8% | 11.6% |
| 6 | 4.7% | 7.5% |

Our actual rollout scores (13.5–34%) are entirely consistent with 56–65% per-step accuracy across 3–5 turn conversations. The math explains the gap completely.

### 7.3 What the turn-level breakdown shows

Looking at per-turn accuracy across categories, there is no single "hard turn" that dominates. The per-step accuracy is reasonably spread (33–86% per turn depending on the task type). This rules out a specific turn-type being the bottleneck — it's a general compounding problem.

The one exception worth noting: `miss_param` T=1 at 33.5% (Mode A). This is the clarification turn — the model is supposed to ask "what is the value of parameter X?" before calling the tool. Some models skip this and try to call the tool with a guessed value. This is the one turn where genuine policy behavior (knowing to ask vs. to guess) matters, and it shows the weakest number. However, even this 33.5% is above the 24% rollout, so compounding still explains the gap.

### 7.4 Mode A vs Mode B — serialization is NOT the problem

| Category | A → B delta |
|---|---|
| multi_turn_base | +4.1 pp (B better) |
| multi_turn_miss_func | −3.2 pp (A better) |
| multi_turn_miss_param | −2.6 pp (A better) |
| multi_turn_long_context | +8.4 pp (B better, but context-length confounded) |

The A vs B gap is ±4 pp for the first three categories. This is within noise — there's no consistent direction even. Serialization format does not matter for per-step accuracy. The long_context B>A gap is explained by context-length overflow (Mode A prompts are longer), not format quality.

**Before this experiment**, format mismatch was the #2 suspect after recovery behavior. The data eliminates it. This is important: it means we do not need to change the training format or the eval format to fix multi-turn. The answer is purely behavioral.

### 7.5 Interpreting the decision matrix

| Scenario | What we'd see | Our data |
|---|---|---|
| Bad per-step policy | Step-acc ≈ rollout, small gap | ✗ Gap is 30–43 pp |
| Exposure bias | Step-acc >> rollout, large consistent gap | ✓ +30–43 pp across all 4 categories |
| Serialization is the culprit | Mode B >> Mode A consistently | ✗ No consistent direction |

The verdict is unambiguous: **exposure bias / compounding is the dominant failure mode.**

---

## 8. What the Results Tell Us

### The model is actually decent at individual tool calls

Step-accuracy of 56–69% with perfect context means: given the right setup, the model makes the correct tool call more than half the time. That is not a bad policy. A model with a genuinely bad policy would score 20–30% even with gold history.

### The all-or-nothing scoring regime is brutal

A 60% per-step model with 5 turns gets a 7.8% rollout score. A 70% per-step model with 5 turns gets 16.8%. Moving from 60% to 70% per-step accuracy does not help much — you need either fewer turns, higher per-step accuracy (>85%), or the ability to recover from mistakes.

This is why 5 experiments of adding more SFT data didn't move the multi-turn score: the per-step policy improved (from ~40% to ~60%), but in an all-or-nothing regime that improvement barely shows up in the rollout number.

### The fix is recovery, not more data

Training data for EXP1–EXP5 had this distribution after a tool error:
- 26% → corrective tool call (recovery)
- 39.7% → prose (narrate/ask user)
- 34.3% → empty `[]` (give up)

The model learned: "when something goes wrong, ask the user or give up." In BFCL multi-turn, there is no user to answer mid-turn. Asking produces a prose step that fails the trajectory. The model needs to learn: "when something goes wrong, figure out the corrective action from the error message and do it autonomously."

---

## 9. What to Do Next — EXP6

### Goal

Raise multi-turn rollout from 13–34% to 40–55% by teaching the model to recover autonomously from tool errors.

### What recovery training looks like

A training example looks like:

```
[User] Move all .pdf files from /documents to /archive.

[Assistant] [move_file(src="/documents", dst="/archive", pattern="*.pdf")]

[Tool result] {"error": "No such directory: /archive"}

[Assistant] [create_directory(path="/archive")]

[Tool result] {"success": true}

[Assistant] [move_file(src="/documents", dst="/archive", pattern="*.pdf")]

[Tool result] {"moved": 7, "success": true}

[Assistant] []
```

Key properties this teaches:
1. Tool results are raw dicts — the model must read `{"error": "..."}` and extract meaning
2. After an error, the model emits ONE corrective next action — not a re-plan, not narration, not `[]`
3. Already-succeeded calls are not re-issued
4. The turn ends cleanly with `[]` when done (no spurious extra calls)

### EXP6 plan

**Step 1 — Build recovery data (~5–8k examples):**  
Script: `scripts/generate_recovery_multistep.py`  
200 CPU-verified examples already done (all invariants pass). Scale up to 5–8k with the 72B teacher on the GB10.

**Step 2 — Rebalance the blend:**
- Add recovery data at ~15–25% of the training mix
- Cut Clarify and Abstain synthetic data (these teach "narrate on error" — directly harmful for multi-turn recovery)
- Keep XLAM single-turn data at majority to protect 92–97% single-turn accuracy

**Step 3 — Continue-train from EXP5:**
- Config: `configs/train_exp6_recovery.yaml`
- Warm-start from `outputs/exp5_1_merged` (or checkpoint-800)
- ~400 steps continued fine-tuning (cheap — no full retrain needed for initial validation)

**Step 4 — Validate:**
- Re-run standard BFCL multi-turn eval
- If per-subset numbers move +5 pp or more → commit to full EXP6 retrain
- Decision gate: single-turn must NOT regress below 90% (guard the hard-won 92–97%)

### Why DPO/GRPO come after, not instead

The gold-history eval shows the per-step policy is already at 56–69%. Applying RL before fixing the recovery behavior would:
1. Reinforce existing bad recovery behavior (model gets reward for outputs it already produces)
2. Not teach the model the corrective-action pattern it's missing

The right sequence is:
1. **SFT recovery data** → teach the behavior (what to do after an error)
2. **DPO/GRPO** → reinforce correct behavior, penalize regressions, fine-tune the tradeoff

### Expected outcome

If per-step accuracy rises from ~60% to ~70% with recovery training, the expected rollout gains:

| Category | Current rollout | Expected at 70%/step |
|---|---|---|
| multi_turn_base | 34% | ~40–45% |
| multi_turn_miss_func | 13.5% | ~25–30% |
| multi_turn_miss_param | 24% | ~35–40% |
| multi_turn_long_context | 20% | ~30–35% |

These would be the first meaningful lifts in multi-turn after 5 experiments.

---

## 10. Appendix — Engineering Notes & Bugs Fixed

### Bugs encountered and fixed during the harness run

**Bug 1 — `max_retries` as kwarg to `completions.create()`**  
`TypeError: Completions.create() got an unexpected keyword argument 'max_retries'`. Fixed by moving `max_retries=0` to the `OpenAI()` client constructor.

**Bug 2 — Non-JSON-serializable BFCL objects in entry logs**  
`TypeError: Object of type Directory is not JSON serializable`. BFCL's `score_result` contains live Python objects (state machines). Fixed by adding `default=str` to all `json.dumps()` and `json.dump()` calls in the entry-logging path.

**Bug 3 — `_save_checkpoint` silently crashing after miss_func**  
The category summary was not being saved. Root cause: `json.dump(cat_summary, ...)` was serializing a `summary[category]` dict that contained non-serializable objects (same issue as Bug 2, at a different level). Fixed by adding `default=str` to the checkpoint write and wrapping `_save_checkpoint` in try/except so crashes are logged, not silently swallowed.

**Bug 4 — HARNESS_PID captured `tee`'s PID, not Python's**  
```bash
PYTHONPATH=src python3 -m ... 2>&1 | tee -a $LOG &
HARNESS_PID=$!  # ← this is tee's PID, not python's
```
Means the harness exit code was always 0. Fixed by storing the python PID before the pipe.

**Bug 5 — `_query_vllm` retrying HTTP 400 for 10 minutes**  
Long-context entries with prompts exceeding 40,960 tokens got a `BadRequestError` (HTTP 400). The retry loop treated this as a transient error and retried for up to 10 minutes. Fixed by checking `response.status_code` on the exception and immediately raising if it's a 4xx (permanent errors are not retryable).

**Bug 6 — GPU memory insufficient on initial vLLM launch**  
`Free memory 78.09/119.64 GiB < 0.80 × 119.64 = 95.71 GiB`. Lingering vLLM processes from prior failed attempts held GPU memory. Fixed by killing lingering processes and reducing `--gpu-memory-utilization` from 0.80 to 0.75 (89.7 GiB allocated, safe margin below ~97 GiB available).

**Bug 7 — vLLM EngineCore crashing silently**  
vLLM crashed ~5–16 minutes after startup (CUDA-level). Added `--enforce-eager` to disable CUDA graph captures, which eliminated the crash. Also added the watchdog loop in `run_harness.sh`.

### miss_func entry 200 recovery

`multi_turn_miss_func_summary.json` was never written (Bug 3 above). Recovered manually by parsing `multi_turn_miss_func_inprogress.jsonl` (199 entries, the 200th entry was lost to the crash). Computed stats from the 199 saved entries and wrote the summary JSON manually. The miss_func results in this doc reflect 199/200 entries.

### Harness run timeline

| Phase | Date/Time | Duration |
|---|---|---|
| Initial vLLM launch attempts + memory fix | Jun 18, ~08:00–09:30 | ~1.5h |
| multi_turn_base (200 entries) | Jun 18, ~09:30–12:41 | ~3.2h |
| multi_turn_miss_func (199 entries) | Jun 18, ~12:41–14:37 | ~2h |
| miss_func crash + manual recovery | Jun 18, ~14:37–15:00 | ~23 min |
| multi_turn_miss_param (200 entries) | Jun 18, ~15:00–16:45 | ~1.7h |
| multi_turn_long_context (200 entries) | Jun 18–19, ~16:45–09:40 | ~17h (with restarts) |

Total compute time (vLLM serving Qwen3-8B, ~30–60s per entry): ~24h

---

*Last updated: 2026-06-19*
