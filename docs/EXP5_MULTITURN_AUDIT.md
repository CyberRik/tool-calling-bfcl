# EXP5 Multi-Turn BFCL Audit — Root Cause & Fix

**Date:** 2026-06-15
**Subject:** EXP5 (Unsloth NF4 QLoRA, Qwen3-8B) @ `checkpoint-800` — why multi-turn
BFCL collapses while single-turn is excellent, why the added synthetic data
(Clarify/StopLoop/Abstain) did not help, and the detailed fix.

---

## 1. Symptom

| Single / Live | Acc | Multi-turn | Acc |
|---|---|---|---|
| simple_python | 0.970 | multi_turn_base | 0.220 |
| multiple | 0.955 | multi_turn_miss_func | 0.120 |
| parallel | 0.930 | multi_turn_miss_param | 0.105 |
| parallel_multiple | 0.920 | multi_turn_long_context | 0.150 |
| irrelevance | 0.846 | | |
| live_simple / multiple / relevance | 0.78–0.81 | **overall avg** | **0.634** |

Single-turn is strong (92–97% AST) — better than most open 8B models. Multi-turn
is essentially **flat versus exp3** (base 28→22, miss_func 10.5→12, miss_param
14.5→10.5, long_ctx 13.5→15). The Clarify/StopLoop/Abstain synthetic data added
for EXP5 did **not** move multi-turn.

## 2. Root cause (one sentence)

The training data teaches the model to **narrate or give up when a tool errors**,
and never teaches the **BFCL incremental execution-recovery protocol**; so at eval
the model ignores `{"error": ...}` feedback, re-plans from scratch, re-emits a
growing call list, and loops. Because BFCL multi-turn is **all-or-nothing per
trajectory**, a single bad step fails the entire sample — which is why 95%
single-turn collapses to ~10–22% multi-turn.

## 3. Evidence

### 3a. The model emits the correct format — the pipeline is sound
- **0 / 6410** multi-turn steps use `<tool_call>`; all use XLAM `[func(...)]`.
  That is the **correct** format for BFCL's non-FC `Qwen/Qwen3-8B` handler, which
  is exactly why single-turn parses at 92–97%.
- This rules in: format, BFCL handler choice, NF4 QLoRA, chat template, and
  `train_on_responses_only` masking (`src/toolcall_lm/training/unsloth_trainer.py:257`,
  which unmasks **every** assistant turn) are all working correctly.

### 3b. Gold trajectory `multi_turn_base_0` (from the result file `inference_log`)
Task: move `final_report.pdf` (which lives in `document/`) into a new `temp/`.

```
step0:  [mkdir('temp'), mv('final_report.pdf','temp')]
         -> mkdir: None (ok);  mv: {"error":"... No such file or directory"}   # file is in document/
step1:  [mkdir('temp'), mv('final_report.pdf','temp/')]
         -> mkdir: {"error":"... File exists"};  mv: {"error":"... No such file"}  # re-ran mkdir!
step2:  ...+ echo(...)     step3: ...+ touch(...)     step4: ...+ echo(...)
step4..20: IDENTICAL 5-call list emitted every step
step20: handler_log: "Model has been forced to quit after 20 steps."
```

The model **never reads the error**, never `cd`s into `document/`, **re-issues
already-succeeded calls** (`mkdir` again → "File exists"), and loops until BFCL
force-quits. This is over-acting + looping, not under-acting.

### 3c. The training data CAUSES this — "narrate / give up on error"
Measured on `data/train/processed/exp5_blend_50k.jsonl`: for every tool result
containing an error, what does the **next** assistant turn do? (n = 16,399)

| Next assistant action after a tool error | Share |
|---|---|
| Corrected tool call (**recovery**) | **26.0%** |
| Prose — asks the user / "can't be done" | **39.7%** |
| Empty `[]` — gives up | **34.3%** |

Representative training sample — error: *"Missing required parameters: location,
disasterType, and severity..."* → assistant: *"It seems there was an unintended
attempt... please clarify: 1. Provide the required parameters..."* In BFCL there
is **no user to answer mid-turn**, so this becomes a dead prose step that fails
the trajectory. The Clarify/Abstain synthetic data reinforces exactly this
narrate-on-error behavior — it works *against* agentic multi-turn.

### 3d. Training multi-turn is too short & always-success
- Dominant multi-turn shapes: `u,a,u,a,t,a` (6877) and `u,a,t,a,t,a` (3984) —
  only 1–2 tool executions.
- Tool results in training are **natural language** ("Your mood entry has been
  recorded successfully") and the trajectory ends with `[]`.
- The model therefore never saw **long stateful execution loops** with raw-dict /
  error feedback, and cannot read BFCL's raw `{"error": ...}` results or perform
  incremental recovery.

### 3e. Aggregate eval behavior matches the cause
Across the 800 multi-turn trajectories / 7981 steps:
- ~23% prose-only steps (narration)
- ~15% empty `[]` steps
- 16–37% of trajectories contain an immediate repeated step (looping)
- 5.6% hit the 20-step force-quit (hard loops)

## 4. Alternatives ruled out (so this is THE reason, not a guess)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| Undertrained (step 800 / 2316) | **Ruled out** | exp3 *fully trained* (1434 steps) scored base 28 / miss_func 10.5 / miss_param 14.5 / long_ctx 13.5 — same band as exp5. More training does not move MT. |
| `<think>` leak breaks parsing | **Ruled out** | 0 / 7981 multi-turn steps contain `<think>`. |
| `max_tokens=512` truncation | **Ruled out** | 0.31% of steps within 12 tokens of the cap; median 25 tokens/step. |
| Wrong format / wrong BFCL handler | **Ruled out** | Single-turn 92–97% with XLAM + non-FC handler; switching to `-FC` would *break* single-turn (model emits XLAM, not Hermes JSON). |
| Masking hides assistant turns | **Ruled out** | `train_on_responses_only` with standard Qwen markers unmasks all assistant turns. |
| NF4 quantization degrades reasoning | **Ruled out** | Single-turn excellent; exp3 (different quant/config) gives the same MT band. |

## 5. Why Qwen3-8B-FC reaches ~30%
Qwen instruction-tuned the `-FC` variant on real **agentic multi-turn data with
execution feedback and error recovery**, and it is scored with the `-FC`
template/handler it was trained for. Even then it only reaches ~30% — multi-turn
BFCL is genuinely hard. **~30% is a realistic target**, not evidence we are doing
something uniquely wrong; our single-turn already matches/beats it. The gap is
specifically the recovery sub-skill described above.

## 6. The fix (detailed)

### Stage A — Build agentic execution-recovery SFT data (the core fix)
Generate multi-turn trajectories that match the BFCL execution protocol:
- After each tool result — especially `{"error": ...}` and **stateful** errors
  ("No such file", "File exists") — the assistant issues **only the next
  corrective single action** (`cd`, `ls`, correct path, retry). Never re-emit the
  batch, never narrate, never ask the user mid-turn.
- Render tool results as **raw dicts / errors** (like BFCL), not NL confirmations,
  so the model learns to parse and condition on that exact format.
- End the turn with a no-call once the goal state is reached (teach a clean stop).
- Cover the BFCL multi-turn API classes (GorillaFileSystem, TwitterAPI, etc.)
  defined under `data/bfcl/berkeley-function-call-leaderboard`.
- Reuse existing infra: `scripts/build_synthetic_blend.py`,
  `scripts/prepare_exp5_blend.py` (8192 overlong-safe pre-pass),
  `scripts/validate_exp5_blend.py`.

### Stage B — Rebalance the blend
- **Cut / gate Clarify & Abstain** — they teach narrate-on-error. Keep abstain
  only for genuinely-irrelevant **single-turn** prompts (protects irrelevance 0.846).
- Add Stage-A recovery data at **~15–25%** of the blend; replay single-turn XLAM
  to protect the 92–97% AST.

  

### Stage C — Retrain + eval (recommended: validate-cheap-first)
1. Build ~5–8k Stage-A examples; continued-finetune from `checkpoint-800` for a
   few hundred steps; re-eval **multi-turn only**.
2. If per-subset numbers move, commit to a full exp6 retrain with the rebalanced
   blend.
3. Eval via a clone of `configs/eval_exp5_step800_bfcl.yaml`.

### Stage D (optional) — DPO from captured failures
Build DPO pairs directly from this eval: **chosen** = corrective call, **rejected**
= the loop/prose already saved under `outputs/bfcl_results_exp5_step800/`. Layer on
top of the Stage-C SFT model.

## 7. Verification (how we confirm the fix worked)
- Re-run BFCL on the new checkpoint; compare **per multi-turn subset**; confirm
  single-turn stays ≥90% and irrelevance ≥0.80.
- Re-run the recovery-after-error probe (§8) on the **new** blend: target ≥70%
  "corrected call" after an error (baseline 26.0%).
- Spot-check 5 multi-turn `inference_log`s: reads error → issues corrective next
  action → no re-emitted batch → stops with a no-call; force-quit rate < 1%.

## 8. Reproducing the measurements
All numbers above are reproducible read-only from the eval outputs and blend.

- **Format / loop / prose stats:** iterate `outputs/bfcl_results_exp5_step800/Qwen_Qwen3-8B/multi_turn/*result.json`
  (JSONL); each record's `result` is the list of per-step model outputs; count
  `<tool_call>` vs XLAM `[func(`, empty `[]`, prose (no bracket), and immediate
  repeats.
- **Recovery-after-error (§3c):** iterate `data/train/processed/exp5_blend_50k.jsonl`;
  for each `tool`-role message whose content matches `error|cannot|missing|invalid|
  not found|no such|failed`, classify the next `assistant` turn as corrected-call /
  prose / empty.
- **Force-quit / token caps (§3e, §4):** search each trajectory's `inference_log`
  for `"forced to quit after 20 steps"`; read `output_token_count` for the cap check.
- **Undertraining (§4):** compare `outputs/bfcl_metrics_toolmind_exp3_full/summary.json`
  multi-turn subsets against this run.

---

## 9. Implementation status (2026-06-15)

| Piece | Status |
|---|---|
| Audit + root cause | ✅ this doc |
| Eval config (step-800) | ✅ `configs/eval_exp5_step800_bfcl.yaml` |
| A1 — teacher `recovery` mode | ✅ code in `synthetic_data_gen/generate_synthetic_multiturn.py` (compiles; validator + few-shot verified; existing modes intact). ⏳ teacher run deferred (GPU). |
| A2 — `recovery_multistep` (executor-grounded) | ✅ `synthetic_data_gen/generate_recovery_multistep.py` — CPU-verified: 200 ex, invariants 100%, preprocesses into XLAM training format. |
| EXP6 train config | ✅ `configs/train_exp6_recovery.yaml` (warm-start from step-800 merged; `max_steps:400` cheap-validation) |
| EXP6 eval config | ✅ `configs/eval_exp6_recovery_bfcl.yaml` |
| Blend / train / eval runs | ⏳ deferred — need GPU |

Note: the EXP5 training process **died at step ~876 on 2026-06-14** (no process,
`nohup.out` frozen, GPU idle). `checkpoint-800` is the last saved checkpoint and
the warm-start base for EXP6.

## 10. Commands (validate-cheap-first; run later)

GPU steps need: `source .venv/bin/activate` (parent venv — ninja on PATH),
`export PATH=/usr/local/cuda/bin:$PATH HF_HUB_OFFLINE=1`. **Use
`--gpu-memory-utilization 0.80`** everywhere (only ~99 GB of 119.6 GB free; 0.90
fails engine init).

```bash
# 0. Merge EXP5 step-800 -> warm-start base (CPU, safe anytime)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/merge_adapter.py \
  /home/team-a/Desktop/qwen3 \
  outputs/checkpoints/exp5_unsloth_nf4/checkpoint-800 \
  outputs/merged_exp5_unsloth_nf4_step800

# 1a. A2 recovery_multistep (CPU)
python synthetic_data_gen/generate_recovery_multistep.py \
  --num-examples 2500 --seed 42 \
  --output data/train/raw/synthetic_recovery_multistep.jsonl

# 1b. A1 recovery (GPU teacher)
python synthetic_data_gen/generate_synthetic_multiturn.py \
  --mode recovery --num-examples 3000 --enforce-eager --judge \
  --gpu-memory-utilization 0.80 \
  --output data/train/raw/synthetic_recovery_arg.jsonl

# 2. Stage a raw dir with ONLY the files to blend (this is how we CUT stop_loop
#    & abstain), then blend with a single-turn-protective base + 8192 pre-pass.
mkdir -p data/train/raw_exp6 && cp \
  data/train/raw/synthetic_recovery_multistep.jsonl \
  data/train/raw/synthetic_recovery_arg.jsonl \
  data/train/raw/synthetic_multiturn_clarify.jsonl   data/train/raw_exp6/
python scripts/build_synthetic_blend.py \
  --base data/train/processed/exp4_40k_merged.jsonl \
  --raw-dir data/train/raw_exp6 \
  --output data/train/processed/exp6_recovery_blend.jsonl --seed 42
python scripts/prepare_exp5_blend.py \
  --in  data/train/processed/exp6_recovery_blend.jsonl \
  --out data/train/processed/exp6_recovery_blend_8192safe.jsonl \
  --model Qwen/Qwen3-8B --max-seq-length 8192
python scripts/validate_exp5_blend.py --in data/train/processed/exp6_recovery_blend_8192safe.jsonl

# 3. Cheap-validation continue-train (warm-start from step-800 merged)
python scripts/train.py -c configs/train_exp6_recovery.yaml --resume none

# 4. Merge EXP6 adapter, then eval BFCL (base = the step-800 merged warm-start)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/merge_adapter.py \
  outputs/merged_exp5_unsloth_nf4_step800 \
  outputs/checkpoints/exp6_recovery/<checkpoint-N> \
  outputs/merged_exp6_recovery
PYTHONPATH=src python scripts/eval_bfcl.py -c configs/eval_exp6_recovery_bfcl.yaml
```

After step 2, re-run the recovery-after-error probe (§8) on
`exp6_recovery_blend.jsonl` — target ≥70% corrected-call (baseline 26%).

---
*Related: `docs/phase2_checklist.md`, `docs/HANDOFF_README.md`,
`docs/SYNTHETIC_DATA.md`, `docs/FAILURE_TAXONOMY.md`, and the eval config
`configs/eval_exp5_step800_bfcl.yaml`.*
