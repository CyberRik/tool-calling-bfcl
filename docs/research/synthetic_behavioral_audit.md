# Synthetic Multi-Turn Datasets — Behavioral Audit & STOP_LOOP Repair

**Date:** 2026-06-15
**Scope:** `data/train/processed/synthetic_multiturn_{clarify,stop_loop,abstain}.jsonl`
**Goal:** Evaluate the *actual behavioral training signal* of each synthetic dataset (independent of its intended purpose), determine which best teaches BFCL multi-turn behavior and which teaches the EXP5 failure mode, and ship a repaired STOP_LOOP variant.

---

## 0. TL;DR

- **Most helpful for BFCL multi-turn → most harmful:** `CLARIFY` > `ABSTAIN` > `STOP_LOOP`.
- **CLARIFY** and **ABSTAIN** terminate **100%** of trajectories with the correct `[]` stop token.
- **STOP_LOOP** terminates **0%** with `[]` and **100%** with give-up prose ("I have tried twice… I cannot continue"). **This is the EXP5 failure mode** (narration-as-termination / failure to emit the terminator) reproduced as a clean training signal.
- **None** of the three teach tool-result consumption / chaining.
- **Fix shipped:** `synthetic_multiturn_stop_loop_repaired.jsonl` — 100% `[]` terminations, 71.5% genuine recovery → success → `[]`, 28.5% give-up → `[]`, 0% narration-as-termination.

---

## 1. Method

Each line is `{"messages":[...], "tools":[...]}`. A **tool error** is defined strictly as a tool message that is a genuine failure:

- Hard failure: content begins with `Error:`.
- Soft failure: content matches *"No results found"*, *"No data available"*, *"… not found"*, *"No festivals found"*, etc.

**Critical detection caveat (do not skip):** naive substring matching on the word "error" is wrong here. CLARIFY/ABSTAIN contain successful tool results such as *"The error has been logged successfully"* and *"No spelling errors found in the text"* — these are **successes**, not failures. Counting them as errors falsely inflates the error rate of those two datasets to ~100%. All numbers below use the strict definition above.

A `[]` (or empty-string) assistant content is the **termination / stop** token (BFCL's "no further calls" signal).

Every STOP_LOOP trajectory has the **identical shape** `user → assistant-call → tool → assistant-call → tool → assistant-text` (3984/3984, 100%). CLARIFY and ABSTAIN are similarly single-template.

---

## 2. Metric table

| Metric | CLARIFY | STOP_LOOP | ABSTAIN |
|---|---|---|---|
| Trajectories | 3,984 | 3,984 | 2,925 |
| Error events (strict) | ~0 | 7,968 | 0 |
| **Recovery-after-error** | n/a | **50.0%** | n/a |
| **Narration-after-error** | n/a | **50.0%** | n/a |
| **Empty-abstain-after-error** | n/a | **0.0%** | n/a |
| **Immediate-repeat/loop** | n/a | 0.0% | n/a |
| **Incremental-correction** (of recoveries) | n/a | **100.0%** | n/a |
| **Replan-from-scratch** | n/a | 0.0% | n/a |
| **Stop-after-success** | **100.0%** | **0.0%** | **100.0%** |
| **Over-action-after-success** | 0.0% | ~0% (artifact¹) | 0.0% |
| **Tool-result-consumption** | **0.0%** | 50.2%² | **0.0%** |
| Avg tool calls / trajectory | 1.00 | 2.00 | 1.00 |
| Avg tool turns / conversation | 1.00 | 2.00 | 1.00 |
| Avg trajectory depth | 4.01 | 5.00 | 4.00 |

¹ The 49 raw "success→more tools" hits in STOP_LOOP are false positives: they are soft-failures ("No results found") lacking the `Error:` prefix, i.e. the *same* retry-then-give-up pattern, not real over-action.
² STOP_LOOP "consumption" is an artifact — the final prose echoes the *error text* ("API request failed"), not a useful result.

---

## 3. Trajectory classification (event-level, full population)

Classified over the entire population (far exceeds the requested ≥100/dataset).

| Class | CLARIFY | STOP_LOOP | ABSTAIN |
|---|---|---|---|
| A. Agentic recovery (err → corrective call) | 0.0% | **49.7%** | 0.0% |
| B. Narration (err → prose) | 0.0% | **49.7%** | 0.0% |
| C. Give up (err → `[]`) | 0.0% | 0.0% | 0.0% |
| D. Replan from scratch | 0.0% | 0.0% | 0.0% |
| E. Correct stop (goal → `[]`) | **100.0%** | 0.0% | **100.0%** |
| F. Over-action (goal → more tools) | 0.0% | 0.6% (artifact) | 0.0% |

---

## 4. What each dataset actually teaches (one fixed template each)

### CLARIFY — `ask for missing param → ONE call → []`
```
user:  Get me the report for fixture ID 3886606?
asst:  ...what is the preferred language (locale)?
user:  EN.
asst:  CALL Fixture Report({locale:"EN", fixture_id:3886606})
tool:  Fixture report ... retrieved.
asst:  []                                    ← clean terminate
```
Signal: parameter-gathering before acting + **correct `[]` stop**. No errors, no recovery, never narrates the result.

### ABSTAIN — `refuse impossible request + redirect → ONE call → []`
```
user:  Add an item to my cart?
asst:  I'm not able to do that — no tool. But I can retrieve PDF info...
user:  Retrieve annotation '12345' from 'Product Brochure'.
asst:  CALL GetScreenAnnotation(...)
tool:  Annotation positioned at (100,200)...
asst:  []                                    ← clean terminate
```
Signal: refuse-when-no-tool + redirect, then **correct `[]` stop**. No errors, no recovery, never narrates the result.

### STOP_LOOP — `call → fail → ONE incremental retry → fail → PROSE give-up`
```
asst:  CALL Get Coin Prostring(slug:bitcoin, explorers,community,news)
tool:  Error: API request failed (network).
asst:  CALL Get Coin Prostring(...same... + repo:true)   ← cosmetic retry
tool:  Error: API request failed (network).
asst:  "I have tried twice but the API failed. I cannot continue..."  ← narrate & quit, NO []
```
Signal: retry-once-with-a-trivial-arg-change, then **terminate by narrating a give-up — never emits `[]`**. The "recovery" is cosmetic (adding `repo:true` cannot fix a network error; `5min→1min` doesn't fix "no data"). The 100% incremental-correction rate is real but the corrections are meaningless.

---

## 5. BFCL multi-turn determination

BFCL multi-turn rewards: (a) gathering missing params across turns, (b) issuing corrective tool calls on failure, (c) **terminating with `[]` when done**, (d) not over-calling after success. The grader keys on the `[]` termination token and the tool-call sequence — **not** on prose.

- **Most closely teaches BFCL multi-turn behavior: CLARIFY.** Only dataset combining genuine multi-turn structure (param elicitation across user turns) with the **correct `[]` termination** at 100%. ABSTAIN also nails the `[]` stop but its multi-turn content is a refusal/redirect, less aligned with BFCL's task-completion focus.

- **Teaches the EXP5 failure mode: STOP_LOOP.** It terminates **0%** with `[]` and **100%** with prose ("I have tried… I cannot continue"). That is exactly the narration-instead-of-terminator pattern observed in EXP5: the model learns that the way to end a turn is to *talk about giving up* rather than emit the `[]` the harness expects. Every trajectory ends this way, so the signal is undiluted. Its "agentic recovery" is a single cosmetic retry, reinforcing a try-twice-then-quit ceiling rather than true error correction.

### Ranking — most helpful → most harmful for BFCL multi-turn
1. **CLARIFY** ✅ — correct `[]` stop + genuine cross-turn param gathering. On-distribution.
2. **ABSTAIN** 🟡 — correct `[]` stop, useful refusal discipline; redirect prose is mild narration noise and the content is off-task for BFCL completion.
3. **STOP_LOOP** ⛔ — 0% `[]` termination, 100% give-up narration; teaches the EXP5 failure mode. Most harmful as-is.

---

## 6. Cross-cutting risks

- **No tool-result consumption / chaining in any dataset.** CLARIFY and ABSTAIN jump result → `[]` (0% consumption — fine for stopping, zero signal for multi-step where one call feeds the next). STOP_LOOP only echoes error text. BFCL tasks requiring call N's output in call N+1 are unsupported.
- **Extreme templating.** Each file is effectively one template repeated thousands of times (depth ≈ 4–5, 1–2 calls). High over-fit risk to surface phrasing (e.g. "I have tried… twice").
- **EXP4 blend recommendation:** include CLARIFY; **replace** raw STOP_LOOP with the repaired variant below (§7). As-is, STOP_LOOP actively trains the termination failure EXP4 aims to eliminate.

---

## 7. STOP_LOOP repair

**File:** `data/train/processed/synthetic_multiturn_stop_loop_repaired.jsonl`
**Generator:** `scripts/repair_stop_loop.py` (deterministic; 60/40 split on `md5(line) % 10 < 6`).

### Transform (shape preserved: `u-Ac-t-Ac-t-At`)
- **Recoverable (60%, 2,394 rows):** keep the first error; replace the **second tool result** with a synthesized success; final assistant emits **`[]`**.
  → trains *error → corrective retry → success → terminate with `[]`* (class A then E).
- **Unrecoverable (40%, 1,590 rows):** keep both errors; replace the final give-up **prose** with **`[]`**.
  → trains *give up = stop with `[]`* (class C), not narration-as-termination.

Synthesized success result (recoverable branch):
```
Successfully retrieved the requested data for '<primary_arg>' using <ToolName>.
The operation completed and the results are available.
```

### Before / after

| Metric | STOP_LOOP (raw) | STOP_LOOP (repaired) |
|---|---|---|
| Final `[]` terminations | 0 / 3,984 (0%) | **3,984 / 3,984 (100%)** |
| Narration-after-error | 50.0% | **0.0%** |
| Recovery-after-error | 50.0% (cosmetic) | **71.5%** (→ success) |
| Empty-abstain-after-error (give-up via `[]`) | 0.0% | **28.5%** |
| Stop-after-success | 0.0% | **98.8%** |
| Class A / C / E events | 3935 / 0 / 0 | 3954 / 1577 / 2407 |

### Caveats on the repair
- Synthesized success results are **generic** (no real payload), so the variant still does **not** teach result consumption/chaining — it fixes termination and recovery only.
- The 60/40 split is a starting point; tune toward the recovery:give-up ratio you want EXP4 to learn.
- For genuinely-unrecoverable cases, the prose explanation is dropped in favor of `[]`. If a brief explanation is desired *alongside* termination, encode it in a channel the BFCL grader ignores rather than in the function-call content.

---

## 8. Reproduce

```bash
# audit (all three)
python scripts/audit_synthetic_behavior.py

# regenerate repaired variant
python scripts/repair_stop_loop.py
```
