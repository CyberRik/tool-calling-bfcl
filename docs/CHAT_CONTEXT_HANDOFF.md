# Chat Context Handoff — Phase 2 Week 1 Work Session

> Paste this into a new chat to continue. It summarizes everything done in the previous session.

---

## Project: ToolCallLM

Fine-tuning **Qwen3-8B** for tool-calling (function-calling) via Unsloth/LoRA, evaluated on the
**BFCL v4 benchmark** (Berkeley Function-Calling Leaderboard) and TauBench.

- **Primary working dir:** `/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM`
- **Hardware:** single NVIDIA GB10 GPU (sm_121 Blackwell, 119.64 GiB unified memory, ~97 GiB usable)
- **Current best model:** `outputs/exp5_1_merged/` (Qwen3-8B, Unsloth NF4 QLoRA, LoRA merged)
- **Date context:** This is Phase 2, Week 1 of the internship (= Week 5 overall). Today ≈ 2026-06-22.

### The central problem
- **Single-turn tool calling: SOLVED** — ~94–97% accuracy (near SOTA for 8B).
- **Multi-turn (agentic): STUCK** — 13–34% across 5 experiments, barely above untrained baseline.
- BFCL multi-turn is **all-or-nothing per trajectory**: one wrong call anywhere = 0 for the whole entry.

---

## What we did this session (3 things)

### 1. Ran the gold-history step-level eval (the main scientific work)

**Goal:** Determine WHY multi-turn is stuck. Two competing hypotheses with OPPOSITE fixes:
- **Bad policy** — model picks wrong action even with perfect context → fix = more/better data
- **Exposure bias** — model is right per-step but its own early mistakes compound → fix = recovery/RL training

**Method (teacher-forcing):** For each of 800 entries (200 × 4 multi-turn categories) and each turn T:
feed the model PERFECT gold history up to T−1, ask it to predict turn T only, score that turn in
isolation, discard its output, move on. This removes error accumulation and measures pure per-step
policy quality. Ran in 2 serialization formats: Mode A (BFCL `[func()]` runtime format) and
Mode B (training `<tool_call>` JSON format).

**Script:** `src/toolcall_lm/eval/step_eval_gold_history.py` (on git worktree branch `gold-history-step-eval`)
**Output:** `outputs/step_eval_gold_history_exp5_1/{category}_summary.json` + `_entries.jsonl`
**Served via:** vLLM 0.21 on port 8100, `--gpu-memory-utilization 0.75 --enforce-eager`

**RESULTS:**

| Category | Step-Acc Mode A | Step-Acc Mode B | FC Rollout | Gap |
|---|---|---|---|---|
| multi_turn_base | 64.7% | 68.8% | 34% | +30.7 pp |
| multi_turn_miss_func | 56.5% | 53.3% | 13.5% | +43 pp |
| multi_turn_miss_param | 57.1% | 54.5% | 24% | +33 pp |
| multi_turn_long_context | 57.8% | 66.2% | 20% | +37.8 pp |

**CONCLUSION: It is EXPOSURE BIAS, definitively.** Step-acc is 56–69% (decent policy) but rollout
is 13–34% because errors compound in all-or-nothing scoring (0.60^5 ≈ 7.8%, matches observed rollout).
The +30–43pp gap is consistent across ALL 4 categories. Mode A vs Mode B gap is only ±3–4pp →
**serialization format is NOT the cause** (it was the #2 suspect; now ruled out).

**DECISION: EXP6 = recovery training** (NOT more SFT data, NOT format changes). Teach the model to
read `{"error":...}` and issue one corrective next action instead of narrating/asking-user/giving-up.

### 2. Built the Otsuka Shokai sales DPO dataset

- Interviewed **2 veteran B2B salespeople** at Otsuka Shokai (an IT solutions company).
- Extracted **7 core sales principles** (tacit knowledge / 暗黙知): silent_client, price_objection,
  budget_timing, it_resistance, discovery_first, competitor, decision_maker.
- Used **Qwen2.5-72B-AWQ** teacher (on GB10) to generate **300 DPO preference pairs** in Japanese.
  Each pair: `chosen` (veteran's relationship-driven logic) vs `rejected` (naive AI mistake).
- **Data:** `data/otsuka_sales/otsuka_sales_dpo.json` (300 entries, 270 train / 30 val).
- **Script:** `synthetic_data_gen/generate_otsuka_sales_dpo.py`
- **Config:** `configs/train_dpo_otsuka.yaml`. DPO infra built + dry-run validated; full run blocked
  on a ~3–6 min/step perf bottleneck (data-loading, not GPU).

### 3. EXP5_1 training-speed work (done just before this session, documented this session)

Switched training engine from BF16 LoRA (HF TRL) to **Unsloth NF4 4-bit QLoRA**. Cut full training
time from **30–35 hours → ~1 day (~24h)** with no accuracy regression. Config:
`configs/train_exp5_unsloth.yaml`. Key levers (all measured on real GB10):
- NF4 4-bit quant (16 GB → 4–5 GB base weights)
- Flash Attention 2 (sm_121 build)
- **`group_by_length` → 2.12× speedup** (847.7s → 399.8s on same 256 rows) — the dominant factor
- adamw_8bit optimizer (~12 GB VRAM saved)
- seq 8192, batch 4 × grad-accum 16 (eff. 64), gradient checkpointing mandatory

---

## Docs created this session (all in `docs/`)

1. **`PHASE2_WEEK1_PROGRESS_REPORT.md`** — full week report. Sections: mid-term snapshot, EXP5_1
   training speedup, Otsuka DPO dataset (with 4 bilingual JP/EN examples), gold-history eval,
   EXP5 FC eval fix, full BFCL progression table, EXP6 plan, file locations.
2. **`GOLD_HISTORY_STEP_EVAL.md`** — standalone deep-dive on the gold-history eval (motivation,
   method, full per-turn results, analysis, the math, EXP6 plan, all 7 bugs fixed during the run).
3. **`PPT_PROMPT_PHASE2_WEEK1.md`** — a ready-to-use prompt for Claude Design to build a ~20-slide
   deck for a Japanese corporate audience (large fonts, minimal text, one idea/slide). User uploads
   this + the progress report + a separate product-progress doc to Claude Design.

---

## Important constraints / notes

- **SECURITY:** An `HF_TOKEN` was once visible in a docker process listing — treat HF tokens as
  sensitive; never echo/exfiltrate.
- **FC eval fix:** EXP5 was being eval'd with the wrong BFCL handler (non-FC). The model trains in
  Qwen `<tool_call>` JSON, so it needs the `-FC` handler. Fixing this gave +7–13.5pp (the rollout
  numbers above are the corrected FC scores).
- **Living docs:** `docs/HANDOFF_README.md` and `docs/phase2_checklist.md` are living docs — update
  both when big changes land.

---

## What to do next (EXP6 — recovery training)

1. Build ~5–8k recovery trajectories (generator exists: `scripts/generate_recovery_multistep.py`,
   200 examples CPU-verified). Tool results rendered as raw dicts/errors; after each error the
   assistant emits ONE corrective action; never narrate/ask-user mid-turn; end cleanly with `[]`.
2. Rebalance blend: cut Clarify/Abstain data (they teach narrate-on-error), add recovery at 15–25%,
   keep XLAM single-turn to protect 92–97% AST.
3. Continue-train from `exp5_1_merged` (~400 steps), config `configs/train_exp6_recovery.yaml`.
4. Re-eval multi-turn; gate: single-turn must not drop below 90%. If subsets move +5pp → full retrain.
5. DPO/GRPO come AFTER the SFT recovery fix, not instead (RL on a model lacking the recovery skill
   would just reinforce bad behavior).

Expected EXP6 impact: base 34→40-45%, miss_func 13.5→25-30%, miss_param 24→35-40%, long_ctx 20→30-35%.
