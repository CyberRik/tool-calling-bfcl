# ToolCallLM — Mid-Term Engineering & Research Audit (Weeks 1–4, Third Pass)

**Premise:** code, commits, and implementation artifacts are treated as **first-class evidence**, not as supporting material for the spreadsheets. Every claim below is anchored to a file/line or a commit hash.
**Canonical benchmark numbers:** `docs/sheets/sheet2_bfcl_metrics.csv` (unchanged). TauBench is contextual only.
**Method:** read of `src/toolcall_lm/**`, `synthetic_data_gen/**`, `scripts/**`, `configs/**`, and `git log --all`.

> **Headline:** the four weeks produced far more *engineering* than the benchmark tables reveal. The repository contains a complete, custom training/eval/data stack — a from-scratch response-only masking engine, a BFCL format bridge, an FP8/Transformer-Engine integration with its own checkpoint monkeypatch and a dedicated diagnostic probe, a structured-decoding synthetic-data pipeline, a DPO stage, an Unsloth migration path, and a reliability layer (watchdog/notifier/status bot). Several of these *changed what the benchmark numbers mean*. This document reconstructs that work.

---

## Q1 — What engineering was required to make the experiments possible?

The experiments are thin; the scaffolding under them is not. Concretely built (all present in `src/`):

**Training core.**
- `training/trainer.py` — the SFT entry point. Notable engineering: it injects HF `SFTConfig` kwargs **dynamically** via `inspect.signature` (so YAML keys forward safely across transformers 4.x→5.x, with a legacy `group_by_length → train_sampling_strategy` remap, `trainer.py:228–264`); it orders the FA4 monkeypatch **before** `from_pretrained` (`:165–167`); it conditionally applies the TE checkpoint patch only when gradient checkpointing is on (`:201–207`); and it uses `DataCollatorForSeq2Seq(pad_to_multiple_of=16, label_pad_token_id=-100)` with an inline comment documenting that 16 is a **Transformer-Engine FP8 GEMM constraint** (`lda % 16 == 0`, `:266–279`).
- `data/masking.py` — a **from-scratch response-only label engine** (see Q6 — this is the most load-bearing file in the repo).
- `training/lora_config.py`, `training/tokenizer_setup.py`, `training/build_phase1_dataset.py`, `training/callbacks.py` (CleanLog, OverfitSanity, Status).

**Data pipeline.**
- `data/preprocess.py`, `data/dataset.py` (masking + jitter + dropout integration), `data/schema.py` (Pydantic row validation), `data/schema_jitter.py`, `data/thought_injection.py`, `data/bfcl_format.py` (the format bridge, Q3), `data/preference_builder.py` (DPO pairs, Q5).
- `data/toolace/{analyzer,dedup,splitter,diagnostics}.py` — TUS/ESD scoring and **contamination-aware** train/val/test splitting (the "0 leaks across 5 checks" claim is implemented here, not asserted).
- `data/failure_driven_sampling.py` — recommends synthesis targets from past eval blind spots.

**Evaluation harness.**
- `eval/bfcl_runner.py` — a wrapper around the official `bfcl` CLI that (a) sets up the backend env, (b) runs `bfcl generate` then `bfcl evaluate`, (c) aggregates per-category accuracy out of BFCL v4 CSVs (`:171–241`). Deliberately thin so a BFCL CLI bump touches one file.
- `eval/failure_analysis.py` + `eval/taxonomy.py` — the failure taxonomy classifier.
- `eval/taubench_runner.py`, `scripts/run_taubench_eval.py` — vLLM-served agent eval.
- `scripts/compare_runs.py`, `scripts/_analyze_bfcl_errors.py`, `scripts/inspect_bfcl_missfunc.py` — diagnostic tooling.

**Synthetic data generation.**
- `synthetic_data_gen/generate_synthetic_multiturn.py` (Q4), `generate_synthetic_negatives_72b.py`, `tool_sampler.py`, `test_teacher.py`.

**Infrastructure / reliability.**
- `training/watchdog.py` (stall-detection daemon, two-phase `os._exit(1)` to escape CUDA deadlock — commit `f0802bd`), `utils/notifier.py` (Discord/Telegram/webhook), `utils/status_store.py` + `utils/telegram_bot.py` (`/status` long-poll bot, `03f985e`), `--resume auto` checkpoint resolution, `utils/fa4_patch.py` (FlashAttention-4, `1777b10`→`c2f32ff`→`a58cd20`), `utils/te_patch.py` (Q2), `utils/utf8_bootstrap.py` (Windows cp1252 fix), `utils/config.py` (`extends:` deep-merge).

**Serving / demo.** `api/server.py`, `inference/engine.py` (FSM/constrained decoding via `outlines`), the live demo (`07b26d6 "MADE DEMO"`).

**Takeaway:** before any experiment could yield a *trustworthy* number, the team had to build correct masking, a format bridge, a contamination-safe split, and an eval aggregator. The benchmark table is the visible 10%; this list is the 90%.

---

## Q2 — The FP8 Investigation (engineering narrative)

This was a multi-stage build-measure-debug effort, not a one-line "FP8 didn't work." Reconstructed from `utils/te_patch.py`, `scripts/check_fp8_lora.py`, `configs/*fp8*`, git history, and `docs/research/fp8_investigation_report.md`.

**Motivation.** At seq 8192 the activation memory forces gradient checkpointing (GC); FP8 via NVIDIA Transformer Engine promised ~1.3–1.5× throughput and headroom for larger batches on the Blackwell GB10. **The target recipe was MXFP8 block scaling specifically — because it is recompute-safe (no `amax` history) and is therefore the one FP8 recipe that lets gradient checkpointing stay ON.** Since GC is non-negotiable at seq 8192, MXFP8 was not an arbitrary choice; it was the *only* GC-compatible FP8 path. That is also why FP8 is parked rather than abandoned: MXFP8 is the recipe worth revisiting once sm_121 support lands.

**TE integration — what was actually built.**
1. **A custom FP8 trainer first, then deleted.** Git shows a `FP8SFTTrainer` was implemented and then removed in favor of the Accelerate FP8 path (`024f62c`/`dbaf14b` *"fp8: standardize on Accelerate path, remove dead FP8SFTTrainer"*, PR #10). This is a real architecture decision: don't hand-roll FP8 autocast; use Accelerate's `mixed_precision: fp8` wiring (`configs/accelerate_fp8_te.yaml`, backend TE, `fp8_format: HYBRID`, `use_mxfp8_block_scaling: true`).
2. **The TE checkpoint monkeypatch** (`utils/te_patch.py`). This is the crux. Standard `torch.utils.checkpoint` re-runs the forward pass during backward; TE layers then save the *wrong number of intermediate tensors* for FP8 state. The patch replaces both `torch.utils.checkpoint.checkpoint` and `transformers.modeling_utils.checkpoint` with `te.checkpoint(..., use_reentrant=False)`, guarded against double-patching and a **no-op if TE is not installed** (so BF16 runs are untouched). `trainer.py:201–207` calls it only when GC is on.
3. **The pad-to-16 constraint** was discovered and encoded: TE's FP8 GEMM requires the token dimension divisible by 16 (`trainer.py:269–273`, *"ret.lda % 16 == 0 ... Caller must pad"*). This is the kind of detail you only find by running it.
4. **A dedicated diagnostic probe** (`scripts/check_fp8_lora.py`). It runs the *exact* trainer load path under `accelerate launch`, calls `accelerator.prepare(model)`, then prints the concrete class of every `base_layer`/`lora_A`/`lora_B` to detect whether Accelerate's `convert_model` silently swapped the **rank-16 LoRA adapters** to `te.Linear` (rank 16 is divisible by 16, so it qualifies). This is sophisticated debugging tooling, purpose-built to answer "is FP8 touching the parts it shouldn't?"

**DoRA** (`bf16_dora_experiment.md`, `lora_config.py`, `smoke_test_dora.py`) is a *sibling* precision/adapter experiment, not part of FP8: a one-field (`use_dora: true`) PEFT switch, validated through a 5-test smoke run (config load → model wrap 45,047,808 trainable params → forward loss 14.45 ≈ log(vocab) → save/reload → clean merge). It is **implemented and smoke-passed, never benchmarked** — explicitly positioned as the low-risk rung before FP8-DoRA on the precision roadmap.

**Experiments performed & the gradient-norm investigation.**
- MXFP8 was made the default recipe with GC at 8192 (`29e540e`).
- Production run **vdxiixl0** (Jun 9, gas=16): grad_norm = **NaN** from step 1, model destroyed by step 2, crash at step 10 in `reduce_and_update_fp8_tensors → torch.cat(amax_buffer)`.
- A 20-step **sanity gate** (gas=1) **passed** (grad_norm 1.2–4.8) — a false negative that initially suggested "FP8 works, something about gas is wrong."
- Production run **i6uhabhc** (Jun 10, gas=8): grad_norm **3.6e4 → 8.3e5** over four steps, token accuracy decaying 0.81→0.61.
- **Hypothesis elimination (8 refuted):** grad-accum normalization, loss-denominator, dataset corruption, long-context instability, BF16 misconfig, TRL grad_norm logging, SDPA-vs-FA4 — each instrumented and ruled out. The decisive evidence was a **controlled BF16-vs-FP8 reproduction on identical data**: same token count (2.333×10⁵), but **253,000× larger grad_norm at step 1** under FP8 — before any weight update. Causation can only be the precision path.

**DelayedScaling finding (root cause).** Live `check_mxfp8_support()` returns `(False, "MXFP8 ... not supported on 12.0+ architectures yet")` on sm_121. Accelerate then **silently** falls back to `DelayedScaling`, whose `amax_history` is updated at every `autocast_exit`. The TE checkpoint recompute fires `autocast_exit` a **second** time per step → amax double-update → corrupted FP8 scales → exploding/NaN grads. `max_grad_norm=1.0` clips it, so the loop never crashes loudly — it just learns garbage. (Note the irony: the `te_patch` we built to make GC+FP8 *work* is the mechanism that triggers the corruption, because the underlying MXFP8 kernel is absent.)

**NVIDIA confirmation.** Forum thread (Nov 2025): an NVIDIA engineer states *"TransformerEngine does not yet support sm121."* TE 2.14–2.16 changelogs show no sm_121 MXFP8 fix. CUDA 13 is already latest, so it is a missing GEMM kernel, not a version gap.

**Final decision.** Train BF16 (healthy grad_norm 0.142 at the exact production config). A guard against the unsafe combination was added on the FP8 experiment branch (`eddda17 "exp: FP8 recipe benchmark + guard for unsafe DelayedScaling+GC combo"`), and a parked benchmark (`Float8CurrentScaling`/`Float8BlockScaling`, both recompute-safe and reported supported on GB10) awaits a free GPU window.

> **Code-vs-doc discrepancy (recorded for accuracy):** the FP8 report's Appendix C quotes a loud `RuntimeError` guard at `trainer.py:206–230`. In the **current master** `trainer.py`, line 206 is `apply_te_checkpoint_patch()` and `grep check_mxfp8_support` over `src/`+`scripts/` returns **nothing** — the guard lives on the FP8 branch (`eddda17`), not on master. So today, a stray `accelerate launch` with the FP8 config would **not** be loudly blocked on master. Low impact (FP8 is run via a separate, deliberate path), but the documented safety net is not where the report says it is.

**Was abandoning FP8 correct?** Yes (HIGH). The blocker is an upstream missing kernel, proven by controlled reproduction and vendor confirmation; BF16 is fully supported and the 128 GB unified pool removes the memory pressure that motivated FP8. The investigation quality was high; the only cost was the engineer-days, spent during the window when multi-turn was the real blocker.

---

## Q3 — The Evaluation-System Investigation

This is where engineering **changed the conclusions**, not just the reliability.

**Why scores looked inconsistent.** The same checkpoint produced wildly different BFCL numbers depending on two orthogonal choices: (1) the **output format** the model was trained to emit, and (2) the **handler/parser** BFCL used to read it. sheet2's EXP-2 columns are the fossil record: *pre-format-fix* runs are "UNSCORED (format-broken)"; an FC-handler 2-category partial scored base/miss_func at 22/21; the authoritative `blended_exp2_1_all` scored the full 12 only *after* the fixes.

**Format mismatch — XML vs AST.** Qwen3's chat template renders assistant tool calls as `<tool_call>{"name":...,"arguments":...}</tool_call>` XML. BFCL's AST checker expects Python-style `[func(p=v)]`. A model emitting perfectly correct calls in XML scores ~0 because the parser can't read it. This is a *measurement* failure masquerading as a *capability* failure.

**The benchmark bridge (`data/bfcl_format.py`) — what was built.**
- `format_tool_calls_as_bfcl_string()` converts structured `tool_calls` → `[func(p=v)]`, with `_normalize_func_name()` handling xLAM's API-style names (spaces, slashes, dotted `Class.method` preserved for BFCL), and value rendering that uses Python `repr()` so strings like `"Men's"` survive quoting (`:99–139`).
- `build_bfcl_system_message()` embeds the tool schemas **in the system prompt itself** and the row converter sets `tools: []` — a deliberate decision to **stop the Qwen3 template from re-injecting `<tool_call>` XML instructions** (`:142–151`, `:254–260`). This is the actual fix for the format war: own the system prompt, bypass the template's tool rendering.
- `validate_bfcl_content()` AST-parses each assistant string and explicitly flags `xml_tool_call_tag_present` — a guard that turns "silently wrong format" into a loud validation error (`:451–496`).
- `TURN_COMPLETION_SIGNAL = "[]"` plus `generate_completion_signal_rows()` teach the model to emit an empty list to yield the turn (BFCL's `is_empty_execute_response`), addressing the "narrate instead of stop" multi-turn failure at the data level (`:267–342`).

**The FC-handler discovery — and the reversal.** Git captures the back-and-forth: `9d8c2a1 "changed eval model name to -FC, improved accuracy"` (Jun 1) → then `eed70ba "fixed template mismatch to fix train and eval"` (Jun 2) reverted the eval target back to `Qwen/Qwen3-8B`. The HANDOFF codifies the resolution: use `bfcl_model_name: "Qwen/Qwen3-8B"`, **not** `-FC`, because `-FC` selects a Hermes/OpenAI parser that expects a different format than our trained one. The runner (`eval/bfcl_runner.py:101–125`) passes `bfcl_model_name` straight through and selects backend `vllm` for local adapters — the handler choice is a config decision, deliberately surfaced.

**How this changed conclusions.** Before the bridge, EXP-2 multi-turn read as ~0% (abandoned, format-broken). After it, the *same* training produced ~19.5% multi-turn. The entire "ToolACE partially restores multi-turn" finding — finding #2 of the project — **exists only because the eval was fixed**. Equally, it means every pre-fix number in the repo is uninterpretable and must stay labeled as such (sheet2 does this correctly).

---

## Q4 — The Synthetic-Data Direction

**Why ToolMind was insufficient (measured, not assumed).** The pre-training audit `exp4_40k_bfcl_audit.md` + `fail.md` quantified it: ToolMind is **100% tool-completing**, contributes **0 abstention rows**, and its 319 "missing-func-signal" rows are actually wrong-parameter / resource-not-found errors — **0 true function-absent examples**. It also carries schema noise (`parameters.type:"dict"`, extra `input_description`/`output_description` fields serialized into the prompt but absent at eval — a documented train/eval mismatch). So ToolMind deepens "recover and continue" while the benchmark's hardest categories reward "recognize absence and stop." More ToolMind ≠ better multi-turn.

**Why abstain/clarify/stop_loop became the targets.** The generator's own docstring maps each mode to a measured failure bucket (`generate_synthetic_multiturn.py:3–6`):
- `clarify` → INVALID_PARAMETER (hallucinated args): ask for the **named** missing field, then call.
- `stop_loop` → INFINITE_LOOP: two failed attempts, then a clean diagnosis/stop.
- `abstain` → BFCL `multi_turn_miss_func`: decline an unsupported ask without fabricating a tool.

These are exactly the gaps from Q3/Q6 — the data direction is *derived from the failure analysis*, closing the diagnose→generate loop.

**How the pipeline was designed (engineering).**
- **Structured-output decoding** (`_json_schema()` builds a per-example JSON schema with a **tool-name enum**, fed to vLLM structured outputs/xgrammar). This makes invalid JSON and "narration on a tool-call turn" **structurally impossible** — it eliminated the dominant 30–60% `json_parse_failed` reject class by construction (`:11–14`, `:331–335`).
- **Script-controlled spec** (`_make_spec`) with coverage quotas: clarify sub-types 50/30/20 single/multiple/invalid (`:48–49`), a pre-selected omitted parameter so the validator can check *behavior* (does the clarifying turn name the exact field? `_clarify_behaviour`, `:189–199`).
- **Few-shot exemplar per mode** + a **behavioral validator** + an optional **`--judge`** second-LLM pass that drops examples failing behavior (but, deliberately, does *not* reject placeholder IDs) + `--dump-rejects` for inspection.
- Tools are **sampled from the real training distribution** (`tool_sampler.py`) — no toy APIs.

**Why a 72B teacher.** Qwen2.5-72B-Instruct (AWQ, served via vLLM on the same GB10 from the parent venv) is large enough to produce high-quality multi-turn trajectories the 8B can't self-generate, and AWQ quantization makes it fit alongside everything else. Observed yield: **clarify 92.7% (3,984/4,300, 0 parse failures, 2,751 distinct tools)**.

**Expected benefit.** Directly lift `miss_func`/`miss_param`/`live_relevance` and reduce TauBench's param-hallucination + loop modes — the exact categories the SFT-only program could not move. This data feeds **EXP4 (planned)** — a fresh fine-tune from base on a behavior-balanced blend (30k base + 10k ToolMind + 10k synthetic). (Unproven until EXP4 is trained + evaluated with the correct handler.)

---

## Q5 — DPO and Future Alignment

**Why SFT alone may be insufficient (the structural argument, from `dpo_trainer.py` + `dpo_experiment.md`).** SFT only ever says "make the correct tokens more likely." It cannot say "make *this specific wrong* sequence less likely." The dominant failures — hallucinated args, dropped required args, wrong tool — are *contrastive*: each prompt has a right answer and a family of near-miss wrong ones. That is the exact shape DPO is built for.

**What was built.**
- `data/preference_builder.py` synthesizes preference pairs by corrupting the ground-truth call with exactly one of four strategies, chosen by **applicability** (`corrupt_tool_calls`, `:120–209`): `drop_required_arg`, `hallucinate_arg` (from a fixed pool of plausible-but-absent keys), `swap_tool` (another tool's name), `corrupt_value` (same-type value change). Crucially, `chosen`/`rejected` are rendered **byte-for-byte in the SFT output format** so the pair differs *only* in the corruption, not the formatting (`:19–31`).
- `training/dpo_trainer.py` uses the **implicit-reference trick**: `ref_model=None` + `peft_config` → TRL computes reference log-probs by **disabling the LoRA adapter**, so only one 16 GB model is resident instead of two (`:11–12`, `:144–151`). `DPOConfig` kwargs are injected dynamically (`:127–142`), mirroring the SFT trainer's pattern. β=0.1, sigmoid loss, lr 5e-5.
- Output: **9,500 train / 500 val** pairs (strategy mix: hallucinate 2,715 / swap 2,698 / drop 2,158 / corrupt 1,929).

**Where it fits the roadmap.** SFT (format + continuity) → **EXP4 (planned)**: a behavior-balanced fine-tune from base that folds in the targeted synthetic data (Research Track D) → **DPO** (Research Track E — push probability mass away from the residual contrastive errors) → optional GRPO (reward actual task completion). **Status: implemented, smoke-validated, not run** — blocked on per-step speed (~3–6 min/step → 20–35 h full run) and the open gap that the current corruptions target *format* failures, not the "narrate-instead-of-act" failure (a planned v2 strategy).

---

## Q6 — Hidden Work Not Visible in Benchmark Tables

The numbers move ±1–2 pp; these are the changes that made the numbers *real*:

1. **Response-only masking engine (`data/masking.py`).** Two independent methods with automatic fallback: the primary `{% generation %}`-marker path includes a **guard that raises if the mask is all-zeros** (so a silently-broken template can't produce a model trained on nothing, `:374–380`); the fallback is a **token-sequence search** that fixed a real bug — the earlier prefix-diff approach **overcounted trainable tokens by 4 on every non-final tool-calling turn** because Qwen3's template appends `<|im_start|>user\n<tool_response>` continuation tokens (commit `d7a77e0 "replace prefix-diff masking with token-sequence search"`). Plus **turn-aware truncation** that drops whole turns by priority (tool-results → user → assistant) to preserve JSON/EOS/label integrity rather than slicing mid-token (`:176–256`). Without correct masking, *no* result is meaningful.
2. **The collator bug class.** Pre-EXP-1, `DataCollatorWithPadding` silently overwrote the `-100` mask; the fix to `DataCollatorForSeq2Seq(label_pad_token_id=-100)` was a prerequisite for any learning. The `dict(messages)` corruption bug (`73c2ba4`) silently destroyed ~50% of jittered rows.
3. **Contamination-safe splitting (`data/toolace/splitter.py`, `data/splitter.py`).** The "0 leaks across exact-hash/fingerprint/near-dup/identical-schema/BFCL-quarantine" claim is *executed code*, protecting against train/test leakage that would inflate every score.
4. **Eval aggregation hardening (`eval/bfcl_runner.py:171–250`)** — robust extraction of accuracy across BFCL versions' shifting JSON/CSV key names.
5. **Pre-training data audits (`scripts/merge_exp4_dataset.py` → `exp4_40k_bfcl_audit.md`).** A full structural + BFCL-risk audit run *before* GPU spend, which **predicted** the miss_func/irrelevance regressions.
6. **Code architecture: dynamic kwarg forwarding** (`inspect.signature` in both SFT and DPO trainers) to survive the transformers 4.x→5.x churn without code edits per config — a quiet but high-leverage maintainability decision.
7. **Cross-platform + reproducibility plumbing** (`utils/utf8_bootstrap.py`, `utils/seed.py`, `utils/config.py` `extends:` merge, `validate_checkpoint.py`, `verify_bfcl_format_dryrun.py`, `quick_format_test.py` — a 30-minute end-to-end micro-pipeline for format hypotheses).

---

## Q7 — Research Decisions That Saved Time

- **Auditing the dataset before training (`exp4_40k_bfcl_audit.md`).** Predicted the exact miss_func/irrelevance regressions and recommended adding 2–3k abstention rows. Saved a blind "add more data" cycle and gave **EXP4 (planned)** its target. *Highest-leverage decision of the four weeks.*
- **Abandoning FP8 with proof, not vibes (`fp8_investigation_report.md`, `check_fp8_lora.py`).** The controlled BF16-vs-FP8 reproduction stopped an open-ended optimization rabbit hole and prevented silently-corrupted production runs. Decision: BF16 now, parked FP8 branch for later.
- **Fixing the eval contract early (the format bridge + handler decision).** Avoided drawing capability conclusions from format/parser artifacts — without it, EXP-2/EXP-3 would have read as failures and likely triggered wrong data changes.
- **Retiring `eval_loss` as a selection metric after EXP-1** (loss 0.022 / multi-turn 0.25%). Prevented `load_best_model_at_end` from systematically selecting the worst multi-turn checkpoint.
- **Structured-output decoding in synthetic gen.** Made malformed output structurally impossible, converting a 30–60% reject rate into ~0 and saving large amounts of teacher compute and manual filtering.
- **Unsloth as a *benchmarked candidate*, not an adopted default** (`unsloth_migration_plan.md`): keeps BF16/FP8 branches intact, rollback = "don't use the new script" — avoids a risky one-way migration.

---

## Q8 — What We Would Have Missed Without Deep Investigation

- **The format mismatch.** Surface reading: "the model can't do multi-turn (0%)." Reality: it emitted correct calls in XML that the AST parser couldn't read. Missing this would have condemned a working approach.
- **The handler mismatch.** The same checkpoint scores ~0% vs ~20% by parser choice; the `-FC` → `Qwen3-8B` reversal (`9d8c2a1`→`eed70ba`) is invisible in the tables but determines whether any multi-turn number is real.
- **The `miss_func` data gap.** Surface reading: "ToolMind hurt multi-turn." Reality: ToolMind has **0** true function-absent examples and counter-trains abstention; the regression was predictable from composition. Names the precise fix.
- **The FP8 root cause.** Surface reading: "FP8 is unstable." Reality: a three-component sm_121 interaction (MXFP8 absent → silent DelayedScaling fallback → amax double-update under the TE checkpoint recompute). Only a controlled reproduction + the `check_fp8_lora` probe could distinguish this from a hyperparameter problem.
- **The masking over-count.** The prefix-diff method trained on 4 extra tokens per tool-calling turn — a silent label-alignment error caught only by reimplementing masking as a token-sequence search.
- **The EXP4/EXP5 naming churn (now resolved).** Git shows the labels were reused: `b2db525 "Rename EXP4 Unsloth pipeline -> EXP5"`, `e62dcb1 "EXP4 Unsloth config"`, while an earlier brief called the **FP8 trial** "exp4" and the **synthetic track** "exp5." Without reading commits, an auditor would conflate three distinct tracks (FP8, 40k base, Unsloth) under one label. **Resolved in `midterm_canonical_structure.md`:** EXP1/2/3 = the benchmarked SFT lineage; FP8/Unsloth/synthetic/DPO = **Research Tracks A–E**; **EXP4 is reserved for the planned future training run** (fresh fine-tune from base on a behavior-balanced blend). On-disk filenames like `exp4_40k_bfcl_audit.md` are kept as-is and are *not* that experiment.

---

## Final — What did the team actually accomplish in four weeks?

**Built (engineering):** a complete custom tool-calling stack on bleeding-edge Blackwell hardware — a correct response-only masking engine (with a real label-alignment bugfix and an all-zeros guard), a BFCL format bridge that owns the system prompt to defeat template XML injection, a contamination-safe data-split pipeline, an FP8/Transformer-Engine integration with its own checkpoint monkeypatch and a bespoke `convert_model` diagnostic probe, a FlashAttention-4 monkeypatch for an unsupported attention backend, a structured-decoding 72B-teacher synthetic-data pipeline (0-malformed by construction), a memory-efficient DPO stage (single-model implicit reference), an Unsloth 4-bit migration path, and a reliability layer (watchdog/notifier/status bot/auto-resume).

**Learned (research):** single-turn FC is solved (~86–96%); single-skill SFT trades against multi-turn; multi-turn is partially recoverable (best 19.5%, below the 30.25% base) and fragile; the dominant residual failure is abstention (`miss_func`), which the data actively counter-trains; and — most usefully — **benchmark category outcomes are predictable from dataset composition**, demonstrated by an audit that called the regressions before the run.

**How it changed direction:** three engineering investigations (masking, format/handler, FP8) each changed what a result *meant*; one data investigation (the abstention gap) changed *what to build next*. Together they moved the project from "add data and measure" to "diagnose against the benchmark, generate for the exact gap, then align" — which is precisely why the roadmap is **EXP4 (planned): a behavior-balanced fine-tune from base** (30k base + 10k ToolMind + 10k synthetic clarify/abstain/stop_loop) → DPO → (GRPO/quantization), on a BF16 base, with Unsloth (Track C) a measured candidate and FP8/MXFP8 (Track B) parked pending sm_121 support. *(Naming per `midterm_canonical_structure.md`.)*

The benchmark table understates the four weeks. The durable output is a correct, instrumented, reproducible stack **and** a precise, evidence-backed understanding of the one capability that remains to be solved.

*End of engineering audit.*
