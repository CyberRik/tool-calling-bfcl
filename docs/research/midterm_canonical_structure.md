# ToolCallLM — Canonical Mid-Term Structure (Lineage · Research Tracks · Future Work)

**Status:** authoritative naming and narrative structure for the mid-term review. **Supersedes** any earlier use of "EXP4 = FP8" or "EXP5 = synthetic/Unsloth." Those labels were internal churn; this document is the canonical taxonomy. All other mid-term audit docs defer to this structure.

The project has **three distinct things** that must not be conflated:

1. **Experiment Lineage** — the completed model-training runs that produced benchmark results.
2. **Research Tracks (A–E)** — investigations and infrastructure that supported the experiments but are not themselves benchmarked model lineage.
3. **Future Work** — the next planned training experiment (**EXP4**) and beyond.

---

## 1. Experiment Lineage (completed, benchmark-producing)

```
Base Qwen3-8B
   → EXP1  (xLAM)                         single-turn 85.95 · multi-turn 0.25
   → EXP2  (xLAM + ToolACE)               single-turn 86.63 · multi-turn 19.50   [branch from base]
        → EXP3 (ToolMind continuation from EXP2)  single-turn 86.05 · multi-turn 16.63
```

These are the only runs that produced canonical BFCL numbers (sheet2). Lineage notes:
- **EXP1** and **EXP2** are both branches from the **base** model; EXP2 is **not** a child of EXP1.
- **EXP3** is the only continuation — trained from the **merged EXP2 checkpoint** plus 10k ToolMind.
- Nothing else is part of the lineage. FP8, Unsloth, synthetic data, and DPO are **Research Tracks**, not experiments in this lineage.

*(Canonical numbers: `docs/sheets/sheet2_bfcl_metrics.csv`. TauBench is contextual only.)*

---

## 2. Research Tracks

These ran alongside the lineage. They are investigations, infrastructure, and tooling — they did not produce a benchmarked model in the EXP1–3 lineage.

### Research Track A — Evaluation & BFCL Investigation
**What it was.** Establishing that BFCL scores are trustworthy and comparable.
**What was found / built.** The model emitted `<tool_call>` XML while BFCL's AST checker expects Python-style `[func(p=v)]`; correct calls scored ~0 for format reasons alone. The **BFCL format bridge** (`data/bfcl_format.py`) converts structured calls to AST strings, embeds tool schemas in the system prompt (so the Qwen3 template stops injecting XML), validates output (`validate_bfcl_content` flags stray XML), and teaches turn-completion via the `[]` signal. The **handler decision** (use `Qwen/Qwen3-8B`, not `-FC`) was reached after a documented reversal (`9d8c2a1` → `eed70ba`).
**Why it matters.** This track *changed conclusions*: the "ToolACE partially restores multi-turn" finding (0.25 → 19.5) exists only because the eval was fixed. Every pre-fix run remains correctly labeled unscored/abandoned in sheet2.

### Research Track B — FP8 / Transformer Engine Investigation
**Motivation.** At seq 8192, gradient checkpointing (GC) is mandatory (activation memory). FP8 via Transformer Engine promised ~1.3–1.5× throughput and headroom. **The target recipe was MXFP8 block scaling specifically, because it is recompute-safe (no `amax` history) and is therefore the FP8 recipe that lets gradient checkpointing stay ON.** That GC-compatibility is the whole reason MXFP8 mattered.
**What was built.** A first custom `FP8SFTTrainer` (later removed in favor of the Accelerate FP8 path, `024f62c`); a **TE checkpoint monkeypatch** (`utils/te_patch.py`) so TE layers save correct intermediates under GC; the `pad_to_multiple_of=16` GEMM constraint (`trainer.py:269`); and a **diagnostic probe** (`scripts/check_fp8_lora.py`) that detects whether Accelerate's `convert_model` silently swapped the rank-16 LoRA adapters to `te.Linear`.
**Root cause of the failure.** MXFP8 is **not implemented on sm_121** (`check_mxfp8_support() = False`). Accelerate then **silently falls back to DelayedScaling**, which *does* keep an `amax` history and is **not** recompute-safe; the `te.checkpoint` recompute double-updates that history → corrupted FP8 scales → exploding/NaN gradients. Confirmed by a controlled BF16-vs-FP8 reproduction (253,000× grad-norm gap at step 1) and an NVIDIA forum confirmation that TE "does not yet support sm121."
**Decision & revisit priority.** Train BF16 now (healthy grad_norm 0.142). **The FP8 revisit priority is MXFP8 — because it is the gradient-checkpointing-compatible recipe** — pending TE sm_121 kernel support; a parked branch also benchmarks the recompute-safe `Float8CurrentScaling`/`Float8BlockScaling`. *(Note: the loud safety guard against the unsafe DelayedScaling+GC combo currently lives on the FP8 branch (`eddda17`), not on master `trainer.py`.)*
**Related sub-thread:** BF16 **DoRA** — a one-field adapter variant, smoke-validated, not benchmarked; the low-risk rung before any FP8-DoRA.

### Research Track C — Unsloth Migration
**What it is.** A plan + implementation to move SFT to a 4-bit Unsloth `FastLanguageModel` path for VRAM headroom and possible throughput (`training/unsloth_trainer.py`, `unsloth_migration_plan.md`).
**Design decisions (locked).** Option B model load (`Qwen/Qwen3-8B` + `load_in_4bit=True`, not the prequantized bnb-4bit), masking via `train_on_responses_only`, seq 16384 with an overlong pre-pass, `use_gradient_checkpointing="unsloth"`.
**Status.** Implemented + smoke-test scaffolding; **not benchmarked**. Explicitly a *candidate to measure*, with BF16/FP8 branches kept intact (rollback = don't use the new script). FP8/TE is mutually exclusive with this path and stays a separate branch.

### Research Track D — Synthetic Data Generation
**What it is.** A 72B-teacher (Qwen2.5-72B-AWQ via vLLM) pipeline that generates **failure-targeted** multi-turn data (`synthetic_data_gen/generate_synthetic_multiturn.py`), with each mode mapped to a measured failure bucket:
- `clarify` → INVALID_PARAMETER (ask for the named missing field, then call)
- `stop_loop` → INFINITE_LOOP (two attempts, then diagnose & stop)
- `abstain` → BFCL `multi_turn_miss_func` (decline unsupported asks without fabricating a tool)
**Engineering.** Per-example structured-output decoding (JSON schema with a tool-name enum) makes malformed output / narration structurally impossible (≈0 parse failures); coverage quotas; behavioral validator; optional 72B judge pass. Tools sampled from the real training distribution.
**Status.** Generating. Observed yield: clarify **92.7%** (3,984/4,300, 0 parse failures, 2,751 distinct tools); `stop_loop`/`abstain` queued. Feeds **Future Work / EXP4**.

### Research Track E — DPO / Preference-Alignment Exploration
**Why.** SFT can only make correct tokens more likely; it cannot make a *specific wrong* call less likely. The dominant residual errors (hallucinated args, dropped required args, wrong tool) are contrastive — DPO's shape.
**What was built.** `data/preference_builder.py` (four applicability-gated corruption strategies; chosen/rejected rendered byte-identical to SFT format) → **9,500 train / 500 val** pairs; `training/dpo_trainer.py` with the single-model **implicit reference** (adapter-disabled), β=0.1.
**Status.** Implemented, smoke-validated, **not run** (blocked on ~3–6 min/step; planned `narrate_instead_of_act` strategy still missing). Sits after EXP4 in the roadmap.

---

## 3. Future Work

### EXP4 (planned) — retrain from base on a behavior-balanced dataset

**Starting point:** **Base Qwen3-8B** (a fresh fine-tune — **not** a continuation from EXP3).

**Dataset (≈50k, behavior-balanced):**
- **30k** validated base blend (single-turn breadth + ToolACE continuity)
- **10k** ToolMind (dependency-chain multi-turn)
- **10k** synthetic **clarify / abstain / stop_loop** data (Research Track D)

**Motivation.** The Weeks 1–4 audit indicates that **continuing from EXP3 risks reinforcing existing behavioral biases** — chiefly the "always complete via a tool / never abstain" pattern that ToolMind's composition trained in, which is exactly what suppressed `miss_func`. Restarting from base with a **behavior-balanced** mixture lets the lessons of Weeks 1–4 shape the data distribution from the start, rather than correcting a model that has already over-committed to tool-completion.

**Expected goals:**
- Maintain strong single-turn performance (don't regress the solved capability).
- Improve `multi_turn_miss_func` (the dominant gap) via real abstain/clarify signal.
- Improve clarification behavior (ask for the named missing field instead of hallucinating it).
- Improve stop-loop behavior (recognize a dead end and stop cleanly).
- Improve overall multi-turn BFCL toward / past the base model's 30.25% ceiling.

**Why from base, in one line:** you can't un-teach a bias by adding more data on top of it as cheaply as you can avoid teaching it in the first place.

### Beyond EXP4
- **DPO** (Research Track E) on EXP4's residual contrastive errors, once the data gaps are filled.
- **MXFP8 revisit** (Research Track B) when TE adds sm_121 support — the GC-compatible FP8 path.
- **Unsloth** (Research Track C) as a benchmarked training-stack candidate.
- Optional **GRPO** (reward task completion), quantization/serving comparisons, smaller-model curve.

---

## One-line mapping (for anyone editing older notes)

| Old label seen in notes | Canonical name now |
|---|---|
| "EXP4 = FP8 trial" | **Research Track B** (FP8/TE Investigation) |
| "EXP5 = synthetic data" | **Research Track D** (Synthetic Data Generation) |
| "EXP4/EXP5 = Unsloth pipeline" | **Research Track C** (Unsloth Migration) |
| `exp4_40k_bfcl_audit.md`, `merge_exp4_dataset.py` | on-disk **filenames** — keep as-is; they are dataset-audit artifacts, not "EXP-4 the experiment" |
| **EXP4** | reserved for the **planned future training experiment** (this doc, §3) |
