# Error-Conditioned Correction: Research Plan

**Date:** 2026-06-17 (P1/P2 run 2026-06-18)
**Status:** active — diagnosis CAUSALLY CONFIRMED (P1+P2 gate PASSED), pipeline implemented, training experiment is next
**Owner:** ToolCallLM / BFCL multi-turn track

## RESULTS — P1/P2 causal probe (2026-06-18): GATE PASSED

Ran `scripts/probe_error_blindness.py` over 60 looping contexts from EXP5_1's `multi_turn_base` log. Both models scored on the **extracted** call (strip `<think>`, 1024 tokens) so a thinking base model and a non-thinking finetune are compared on equal footing — this corrected an initial confound where base's thinking trace trivially "never repeated".

Exact-repeat rate of the failing call, by observation variant (identical contexts, identical code path):

| variant (only the tool observation differs) | **base Qwen3-8B** | **EXP5_1** |
| --- | --- | --- |
| A real-error | **1.7%** | **63.3%** |
| B success | 11.7% | 68.3% |
| C error+fix-hint | 0.0% | 100% |
| D neutral `{}` | 18.3% | 98.3% |
| changed-vs-A (B/C/D) | 88–90% | 37–68% |

**Interpretation (decisive):**
- **P2 — regression is SFT-induced.** On the *same* contexts where EXP5_1 re-emits the identical failing call 63%, base does so only 1.7%. The base model self-corrects; our fine-tuning destroyed that. Not a base-capability limit, not the prompt, not the harness.
- **P1 — EXP5_1 is error-blind in the corrective sense.** No observation variant pulls its repeat rate below the real-error baseline; handing it an explicit fix-hint makes it *worse* (100% repeat). Base shows the correct shape — repeats *more* under neutral `{}` (18%) than under a real error (1.7%), i.e. it conditions its next call on the error.
- Gate condition (P1 observation-non-correction AND P2 base ≫ finetuned) is **met**. Proceed to the smallest training experiment (§5).

**Caveat (no over-promising):** base perseverates at ~2% yet still scores only ~34% on `multi_turn_base` — so removing perseveration is expected to *recover lost ground* (toward base level), not by itself exceed it. The residual gap is broader multi-turn competence (state tracking), a separate axis.

**Direction update (2026-06-18):** primary benchmark is now **τ-bench** (general-use objective), with BFCL loop-rate demoted to a fast diagnostic. τ-bench is held out — do **not** train on APIGen-MT or any airline/retail data (it is τ-bench's own env). Correction data must be diverse/env-disjoint (BFCL envs + ToolMind-recovery). τ-bench harness had a format confound (model emits pythonic `[func(...)]`, runner used the `hermes` parser → ~0 score); fixed `taubench_runner.py` to `--tool-call-parser pythonic --reasoning-parser qwen3` to get an honest baseline. Tool-call **format migration to native JSON `<tool_call>`** is on the roadmap (general-use).

## 0. Where this comes from (evidence, not hypothesis)

Measured from EXP5_1 BFCL eval logs (`outputs/exp5_1_merged`, bf16, quantization=None — quant ruled out):


| signal (multi_turn_base, 200 traj)                               | Baseline (34%) | EXP3 (28%) | EXP5_1 (26%) |
| ---------------------------------------------------------------- | -------------- | ---------- | ------------ |
| post-error corrective-call rate                                  | 88.5%          | 83.9%      | 89.6%        |
| prose / narration rate                                           | 35.0%          | 28.2%      | 32.4%        |
| **identical-repeat loop rate** (post-error call == failing call) | **28.6%**      | 78.5%      | **80.0%**    |


The model is **not** abstaining (prose flat) and **not** failing to act (corrective-call rate flat). The single signal that tracks the score collapse is **error-blind perseveration**: after a tool error, the fine-tuned model re-emits the *identical* failing call ~80% of the time (vs 29% baseline). Concrete: `multi_turn_base_4` re-issues `[cd(folder="tmp"), ls(a=True)]` 21× to the step cap, reading `cd: 'tmp': No such file or directory` every step.

**Harness confound resolved (code-read):** `base_handler.py:309` appends execution results (incl. errors) to `inference_data["message"]` before the next step; `qwen.py:_format_prompt` (L37–47) renders `role:"tool"` as `<tool_response>{content}</tool_response>`. **The error IS in the model's context.** Perseveration is a model behavior, not a harness artifact.

APIGen-MT-5k audit (see [[project_multiturn_perseveration_rootcause]]): only 2.8% of trajectories contain an error→corrected-call→success triple; 62.7% of its errors are "missing entity → ask user" (wrong recovery style for BFCL); ~145 examples match the BFCL self-correction error type. **Rejected as the targeted fix.**

## 1. Is "error-conditioned correction" actually causal? (do NOT assume)

The data above is correlational (loop rate ↔ score across runs). Before building data, run a **training-free causal probe** that manipulates only the error observation and measures whether the model's next call responds to it.

### Experiment P1 — Counterfactual observation intervention (training-free, decisive)

Take N looping contexts from EXP5_1 logs (the step just before a repeat). Re-generate the next call under 4 context variants that differ **only** in the tool-observation content:

- **A. real-error** — the actual error string (control = reproduce the loop)
- **B. success** — replace with a plausible success observation
- **C. error+fix-hint** — error string augmented with the valid options (e.g. `... No such directory. Available: workspace, document`)
- **D. neutral** — empty/generic observation

Metric: distribution of the next emitted call across A/B/C/D, and exact-repeat rate vs variant A.

Interpretation (pre-registered):

- Next call **invariant** across A/B/C/D → model ignores observations → **error-blind; correction-data is the right lever.** (expected)
- Next call **changes on C (fix-hint) but not A** → model can read observations but cannot *infer* the fix from a bare error → needs reasoning-over-error data, not just exposure.
- Next call **changes appropriately on B (success)** → state-tracking intact; failure is specifically error-response. Narrows the fix.

**Falsification:** if the model already self-corrects on A in the probe (no loop), the log-based loop rate is a harness/sampling artifact and the whole premise is wrong — stop and re-diagnose.

### Experiment P2 — Base-vs-finetuned on identical contexts (training-free)

Run P1's variant A through **base Qwen3-8B** and **EXP5_1**. If base self-corrects where EXP5_1 loops on the *same* context, this localizes the regression to fine-tuning (not the prompt). Confirms the 29%→80% loop-rate delta is induced by our SFT.

**Gate:** proceed to data generation only if P1 shows observation-invariance (or C-only sensitivity) AND P2 shows base > finetuned on self-correction.

## 2. Minimum experiments to validate/falsify (ordered, cheapest first)

1. **P1 probe** (1 GPU session, ~50–100 contexts) — is the model error-blind? *Gates everything.*
2. **P2 base-vs-finetuned** (same session) — did we induce it?
3. **Data dry-run** (CPU, no GPU) — can we generate *real* error→correction→success triples from BFCL envs at scale with verified quality? *(implemented — §3/§4)*
4. **Smallest training ablation** (§5) — does a small, targeted correction set move the loop-rate diagnostic on a 50-entry eval subset? Only after 1–3 pass.

## 3. Synthetic data pipeline (BFCL-native, real execution)

**Principle:** reuse BFCL's own stateful env classes (`eval_checker/multi_turn_eval/func_source_code/*.py`) and the eval execution path (`execute_multi_turn_func_call`) so generated errors are **byte-identical in distribution** to what the model meets at eval. No LLM in the loop for the tool side → deterministic, free, verifiable.

**Contamination control (mandatory):** the only multi-turn data that exists is the 800 test entries. The generator therefore **fabricates its own scenarios** (randomized initial state + procedurally chosen actions) and never reads `question`/`ground_truth` of test entries. Initial-state *layouts* may resemble test configs but no task/answer overlap. A held-out check greps generated calls against test `ground_truth` and rejects collisions.

**Procedure per example:**

1. Pick an env class (MVP: `GorillaFileSystem`; extend: Ticket/Twitter/Trading/Vehicle).
2. Build a randomized `initial_config`; instantiate via `execute_multi_turn_func_call` with a **unique `test_entry_id`** (fresh cached state).
3. Replay 0–k valid setup calls to establish context.
4. **Inject one wrong call** drawn from a typed perturbation (see §4) → execute → capture the **real** error string.
5. Emit the **corrected call** → execute → capture the **real** success result.
6. Optional completion turn `[]`.
7. Run quality checks (§4); reject on any failure.

## 4. Schema, generation rules, quality checks, metrics

### Training example schema (JSONL)

```json
{
  "id": "errcorr_gfs_000123",
  "scenario": "gorilla_file_system",
  "involved_classes": ["GorillaFileSystem"],
  "error_type": "no_such_directory",
  "tools": [ ...BFCL func docs for involved classes... ],
  "messages": [
    {"role": "system", "content": "...BFCL multi-turn system prompt..."},
    {"role": "user", "content": "<fabricated task>"},
    {"role": "assistant", "content": "[cd(folder='temp')]"},
    {"role": "tool", "content": "{\"error\": \"cd: temp: No such directory\"}"},
    {"role": "assistant", "content": "[mkdir(dir_name='temp'), cd(folder='temp')]"},
    {"role": "tool", "content": "..."},
    {"role": "assistant", "content": "[]"}
  ],
  "audit": {"error_verified": true, "correction_verified": true, "differs": true,
            "targeted": true, "no_test_overlap": true}
}
```

### Perturbation taxonomy (each must produce a REAL error on execution)

- `no_such_directory` — `cd`/operate on a non-existent dir → corrected by using existing dir or `mkdir` first.
- `no_such_file` — `cat`/`mv`/`grep` a missing file → corrected with the real filename.
- `file_exists` — `mkdir`/`touch` a name that exists → corrected by skipping/renaming.
- `wrong_arg_name` / `wrong_type` — bad kwarg or string-for-int → corrected signature.
- `missing_prereq` — action before prerequisite (write before `cd`, op before `authenticate`) → corrected ordering.
- `is_a_directory` / `invalid_char` — operate on dir as file / illegal name → corrected target.

Distribution should **mirror BFCL's eval error mix** (dominantly wrong-path / wrong-state / wrong-arg — the *self-correctable* kinds), explicitly **not** APIGen-MT's "ask the user" mix.

### Quality checks (generator rejects on any failure)

1. **error_verified** — injected call's result matches an error pattern and is non-empty.
2. **correction_verified** — corrected call's result is non-error.
3. **differs** — corrected call ≠ wrong call (the core supervision signal; reject identical).
4. **targeted** — correction changes the offending argument/op, not unrelated noise (bounded edit).
5. **no_answer_leak** — error string does not literally contain the full corrected call (avoid trivial copy); flag/limit such cases.
6. **no_test_overlap** — (user_task, call sequence) not present in any test entry.
7. **length** — within seq budget (8192).
8. **format** — corrected call parses as `[func(...)]`.

### Evaluation metrics (the diagnostic dashboard — compute from eval logs)

Primary (slow): BFCL `multi_turn_{base,miss_func,miss_param,long_context}` accuracy.
Leading indicators (fast, per-eval-log, implemented in `eval_recovery_metrics.py`):

- **identical-repeat loop rate** — target ↓ from 80% toward ≤30% (baseline level).
- **post-error edit distance** — target ↑ (model changes the call).
- **mean steps-per-turn** — target ↓ (loops inflate it; cap is 20).
- **recovery-to-success rate** — error→corrected→success fraction, target ↑.
- guardrails: single-turn acc (must stay ~90%+), prose rate (must not balloon).

## 5. Smallest experiment likely to improve BFCL multi-turn

**Hypothesis to test:** a small, dense, in-domain error→correction set, mixed at high weight into a short continue-SFT, reduces the loop-rate diagnostic.

- **Data:** ~1–2k generated triples (GorillaFileSystem-heavy, error mix matched to BFCL), upsampled, + a thin slice of normal base trajectories to avoid catastrophic narrowing.
- **Train:** short LoRA continue from EXP5_1 (NOT from base) — smallest run that could move the needle; keep all [[project_perf_audit_gb10]] settings.
- **Eval:** fast 50-entry `multi_turn_base` subset, scored on the **loop-rate diagnostic first** (signal in minutes, before full BFCL). Success = loop rate drops materially with single-turn intact. Only then run full BFCL.
- **Why smallest-first:** loop rate is a leading indicator; if 1–2k targeted examples don't move it on 50 entries, a bigger blend won't either — fail fast before a multi-hour run.

**Do not** scale data, add APIGen-MT, or launch a full epoch until P1+P2 pass and the 50-entry diagnostic shows movement.

## Implementation artifacts

- `scripts/gen_error_correction.py` — BFCL-native generator (CPU, real execution, quality-gated).
- `scripts/eval_recovery_metrics.py` — loop-rate / edit-distance / recovery diagnostic over BFCL result JSONs.
- `scripts/probe_error_blindness.py` — P1/P2 counterfactual observation probe (run when GPU free).
- `data/synth/error_correction/` — generated JSONL + `report.json`.

