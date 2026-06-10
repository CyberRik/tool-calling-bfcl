# Phase 2 — Working Checklist

> Living scratchpad for in-flight ideas. Status legend:
> `[ ]` todo · `[~]` in progress · `[x]` done · `[?]` needs decision/spike

_Last updated: 2026-06-09_

---

## 1. Data

- [~] **Run synthetic-gen pipeline & measure accuracy lift**  ← multi-turn focus
  - [x] Teacher (Qwen2.5-72B-AWQ) inferences on GB10 — smoke test passed
  - [x] Negatives generator: schema correct; fixed query-diversity collapse (category rotation)
  - [x] Multiturn generator: schema correct; fixed `json_parse_failed` (object args + `--max-tokens`)
  - [x] **Multi-turn diagnosis (exp3 eval):** overall 16.6% — base 28 / miss_param 14.5 /
        miss_func 10.5 / long_ctx 13.5. Failure shape = **narrate-instead-of-act**
        (158/800 prose turns; `<think>` leak only 1/800). All-or-nothing per trajectory
        amplifies per-turn prose errors. Single-turn AST already ~95%.
  - [x] **Lever 1 built:** `--mode {recovery,miss_param,miss_func}` added to multiturn
        generator + per-mode templates + "action-turn = call-only" validator. 8/8 unit
        tests pass. Auto-outputs `synthetic_multiturn_<mode>.jsonl`.
  - [ ] Generate full batches: ~2–3k recovery, ~1.5–2k miss_param, ~1.5–2k miss_func, + negatives
  - [ ] Preprocess + blend (new MT ~10–20% of mix, replay old data to guard 95% AST)
  - [ ] Continue-train exp3 adapter; re-run BFCL multi-turn **per-subset**; AST regression guard
  - [ ] Lever 2 (parallel): DPO pairs from real failures (chosen=correct call, rejected=prose)
- [?] **"Hardgen" dataset — make the data harder / better**
  - [ ] Failure-driven generation: mine student failures, target teacher at those categories
  - [ ] Harder cases: nested JSON, multi-tool, missing/ambiguous args, long context
  - [ ] Dedup + difficulty filtering (keep high-uncertainty / high-entropy examples)

## 2. Training & RL

- [~] **RL path — does preference/RL tuning improve over SFT?**
  - [~] DPO stage (validated; full run blocked on ~3–6 min/step perf — see memory)
  - [ ] GRPO path — spike + compare vs. DPO
  - [ ] Decide: SFT-only vs. SFT→DPO vs. SFT→GRPO for Phase 2 final
- [~] **FP8 quantised training** — measure training-loop speedup  ← **CURRENT FOCUS**
  - [x] Scope how FP8 plugs into the current training path
    - Stack: TRL `SFTTrainer` + PEFT LoRA/DoRA, Qwen3-8B, bf16, single GB10.
      `trainer.py` injects `cfg.train.*`→`SFTConfig` and `cfg.model.*`→`from_pretrained`,
      so most FP8 toggles can be YAML-driven.
    - FP8 backend options on GB10 (Blackwell sm_121):
      **(a) Transformer Engine** — installed (TE 2.14.1), Blackwell-native; wire via
      `accelerate` FP8 (TE backend) / `TrainingArguments(fp8=...)`. **(b) torchao float8** —
      not installed; torch.compile-friendly. → leaning TE.
    - ⚠️ Caveat: FP8 accelerates the frozen base GEMMs, but PEFT wraps base `nn.Linear`
      as `lora.Linear(base_layer=...)`; need to confirm the FP8 conversion reaches
      `base_layer` (dims must be /16). Spike on a small run first.
    - ⚠️ **BLOCKER:** project training venv `./.venv` is missing (was present at session
      start). Can't probe libs / run a benchmark until it's restored. Parent vLLM venv has
      TE but no torchao.
  - [x] Implement FP8 in the training path (no trainer code change needed)
    - Decided: run training from the **parent venv** (TE 2.14.1); FP8 via **accelerate
      launch + TE backend** (this transformers/TRL build has no `fp8` SFTConfig arg).
    - Added `configs/accelerate_fp8_te.yaml` (mixed_precision=fp8, backend=TE, HYBRID).
      Validated under `accelerate launch`: `MIXED_PRECISION: fp8`, `FP8_BACKEND: TE`. ✓
    - Added `configs/train_fp8_bench.yaml` — shared bf16-vs-FP8 bench (plain LoRA r=16,
      sdpa pinned so FP8 is the only variable, 60 steps, bsz 2). Config merge validated. ✓
  - [ ] **Benchmark (heavy run — user launches):** bf16 baseline vs FP8 arm; compare
    `train_samples_per_second`. Validation checkpoints:
    - (a) log shows TE converting base `nn.Linear` → `te.Linear` (else no speedup);
    - (b) loss curve sane vs bf16 (no NaN/divergence);
    - (c) record step-time / samples-per-sec delta + peak memory.
  - [ ] Follow-ups: validate **DoRA+FP8** (base_layer.weight interaction); try
    `use_mxfp8_block_scaling: true` (Blackwell MXFP8); test flash_attention_4 + FP8.

## 3. Performance / Optimization

- [ ] **Squeeze more speed out of the training loop** (beyond FP8)
  - [ ] Profile current bottleneck (DPO ~3–6 min/step — likely not attention)
  - [ ] Ideas: packing/seq-len, batch/grad-accum, kernels, dataloader, vLLM-backed gen

## 4. Evaluation & Leaderboards

- [ ] **Refresh leaderboards / scores** (TauBench + others)
  - [ ] TauBench (note: exp3 model scored 0 — never called tools; investigate)
  - [ ] BFCL updated scores
  - [ ] Clean, presentable eval progression table (baseline → each milestone)

## 5. Demo

- [ ] **Live demo of our model**
  - [ ] Serve our model via OpenAI-compatible endpoint
  - [ ] Wire into **opencode** as the backing model
  - [ ] Try **LibreChat** as a UI front-end

## 6. Mid-term Presentation (Japanese 🇯🇵)

- [ ] Build slide deck in Japanese
  - [ ] Dataset description (sources, sizes, blend, synthetic additions)
  - [ ] **Evaluation progress from the start** — clean, honest progression
  - [ ] Method overview (SFT → RL → quantisation)
  - [ ] Demo screenshots / recording
  - [ ] Updated leaderboard scores

## 7. Phase 2 Planning

- [?] **Finalise the Phase 2 idea / scope** (lock direction before deep execution)

---

### Notes / open questions
- Single GB10 box → one 72B teacher at a time; sequential generation only.
- Relevant memory: synthetic-data-gen env, DPO resume state, TauBench eval state.
