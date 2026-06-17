# Phase 2 — Working Checklist

> Living scratchpad for in-flight ideas. Status legend:
> `[ ]` todo · `[~]` in progress · `[x]` done · `[?]` needs decision/spike

_Last updated: 2026-06-17_

> **2026-06-17 — MEASURE BEFORE ADDING MORE MT DATA (external diagnostic protocol, to try).**
> Strong Reddit advice that converges with our EXP5 audit. All-or-nothing scoring hides
> per-step accuracy (p^5: ~80% step acc → ~33% trajectory success), so 22% may be a
> not-terrible policy that compounds. Do these IN ORDER before any more synthetic data / RL:
>
> - [ ] **Gold-history step-level eval — HIGHEST VALUE, do first.** For each BFCL MT sample,
>       teacher-force the *correct* prior turns + tool results and score ONLY the next assistant
>       action. Separates bad-next-action-policy from exposure-bias/compounding. Our 26/40/34
>       post-error numbers are rollout+training-label based (confounded) — this is the clean
>       separator. Extends existing per-step failure-taxonomy plumbing. **This decides RL-vs-not.**
> - [ ] **Serialization parity audit.** We only ruled out format via SINGLE-turn AST (92–97%),
>       which never exercises the MT trace shape. Diff byte-for-byte how prior tool calls /
>       tool-result role / raw `{"error":...}` dicts are serialized in our training traces vs how
>       BFCL presents them at eval. Plausibly causal — audit says the model never learned to read
>       the raw error dict → corrective action.
> - [ ] **MT-only ablation** (no xLAM, low LR, small adapter, eval MT only). Can't recover
>       baseline (~32%) → it's a format/label bug. Recovers → it's mix/forgetting → fix with
>       base-behavior replay or KL-reg, NOT more synthetic data.
> - [ ] **Recovery = noisy-history / DAgger labels** (wrong args / tool error / still-missing param /
>       already-attempted call → desired next action labeled). = our EXP6 build
>       (corrective-next-action-only), BUILT but not yet trained. Gate clarify/abstain (they
>       reinforce give-up).
> - [ ] **RL/preference ONLY after the gold-history eval:** high step-acc + bad rollout → exposure
>       bias / recovery training; low step-acc → fix serialization/data first (RL would just paper
>       over it).

> **2026-06-15 — EXP5 step-800 BFCL audit landed → `docs/EXP5_MULTITURN_AUDIT.md`.**
> Multi-turn STILL ~10–22% (base 22 / miss_func 12 / miss_param 10.5 / long_ctx 15);
> Clarify/StopLoop/Abstain did **not** help. Root cause refined with hard numbers:
> the data teaches **narrate/give-up ON ERROR** (after a tool error the next asst turn
> is corrected-call 26% / prose 39.7% / empty `[]` 34.3%, n=16,399) and never the
> BFCL within-turn recovery protocol → model ignores `{"error":...}`, re-emits a
> growing call list, loops (5.6% force-quit). Single-turn 92–97% (pipeline fine).
> Clarify/Abstain are counterproductive. All other causes ruled out (undertrain,
> think-leak, truncation, format/handler, masking, NF4). See report for the fix.
>
> **FIX BUILT (EXP6, 2026-06-15):** two recovery-data generators teach autonomous
> error recovery — A1 teacher `recovery` mode in `generate_synthetic_multiturn.py`
> and A2 executor-grounded `generate_recovery_multistep.py` (real GorillaFileSystem).
> A2 CPU-verified (200 ex, invariants 100%, preprocesses to XLAM). Configs:
> `train_exp6_recovery.yaml` (warm-start from step-800 merged, `max_steps:400`),
> `eval_exp6_recovery_bfcl.yaml`. ⏳ DEFERRED (GPU): A1 teacher run + blend +
> continue-train + eval. Full runbook in `docs/EXP5_MULTITURN_AUDIT.md` §10.
> Gotcha: `--gpu-memory-utilization 0.80` (0.90 fails; only ~99 GB free).
> EXP5 training died at step ~876 (Jun-14); checkpoint-800 is the last save.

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
  - [x] **Lever 1 built + retargeted to measured failure modes (→ exp5 data):** `--mode {clarify,stop_loop,abstain}`
        (clarify→INVALID_PARAMETER, stop_loop→INFINITE_LOOP, abstain→BFCL miss_func). Hardened this
        session: **structured-JSON decoding (xgrammar)** → invalid JSON / narration-on-call-turn now
        *impossible*; **few-shot exemplar per mode**; script-controlled domain + 50/30/20 clarify
        sub-type quota + pre-selected omitted param; behavioural validator (names+fills field, ≥2
        differing stop_loop calls, id pairing, string tool-content); recalibrated judge (behaviour
        only, not placeholder-IDs); overwrite-by-default + `--append`. ⚠️ still uncommitted working tree.
  - [~] **Scale generation (RUNNING):** clarify ✅ **3984/4300 (92.7%, 0 json_parse_fail)**;
        stop_loop ⏳ running (4100); abstain ⏳ pending — likely **skip for mid-term build** (lowest
        priority, BFCL-only). NOTE: output writes only at end-of-mode (after judge) → don't kill mid-mode.
  - [ ] Blend (**isolated raw dir!**) clarify+stop_loop → base `exp4_40k_merged` → `train_with_synthetic_exp5_50k`
        (⚠️ your in-flight chained command writes `..._exp4_50k` — rename the output to `exp5` for clarity)
  - [ ] Continue-train **exp5**; re-run BFCL multi-turn **per-subset** (miss_param/miss_func); AST regression guard
  - [ ] Lever 2 (parallel): DPO pairs from real failures (chosen=correct call, rejected=prose) —
        **add `narrate_instead_of_act` corruption strategy** (current pairs are arg/tool corruption only,
        which the model already discriminates well → low headroom; see DPO memory note)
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
  - [~] **Benchmark (heavy run — user launches):** diagnostic runs executing (`diag_real_gas16`,
    gas=16); record results here. bf16 baseline vs FP8 arm; compare
    `train_samples_per_second`. Validation checkpoints:
    - (a) log shows TE converting base `nn.Linear` → `te.Linear` (else no speedup);
    - (b) loss curve sane vs bf16 (no NaN/divergence);
    - (c) record step-time / samples-per-sec delta + peak memory.
  - [x] **MXFP8 (`use_mxfp8_block_scaling`) tried in exp4 → NOT fruitful:** stalled at the first
    step on the GB10. Likely TE/Blackwell-unsuited without custom kernels (unconfirmed). Parked.
  - [ ] Follow-ups: validate **DoRA+FP8** (base_layer.weight interaction); test flash_attention_4 + FP8.
  - Note: **exp4 = this FP8/MXFP8 training trial. exp5 = the synthetic failure-targeted model** (§1).

## 3. Performance / Optimization

- [ ] **Squeeze more speed out of the training loop** (beyond FP8)
  - [ ] Profile current bottleneck (DPO ~3–6 min/step — likely not attention)
  - [ ] Ideas: packing/seq-len, batch/grad-accum, kernels, dataloader, vLLM-backed gen

## 4. Evaluation & Leaderboards

- [ ] **Refresh leaderboards / scores** (TauBench + others)
  - [ ] TauBench (note: exp3 model scored 0 — never called tools; investigate)
  - [ ] BFCL updated scores — **exp5** per-subset (miss_param/miss_func)
  - [ ] Clean, presentable eval progression table (baseline → each milestone)
  - [ ] **Multi-turn lift levers (cheap, no retrain):** exp3 MT failures are mostly genuine
        (`instance_state_mismatch`, `force_terminated`) — *not* harness bugs. Recoverable portion =
        narrate/stop-early → (a) stronger eval **system prompt** ("emit only the call, keep going
        until done"), (b) **greedy decoding** (temp 0), (c) confirm `-FC` handler + tool-call-parser
        so exp5 isn't scored a spurious 0. "Perfect" MT is NOT realistic short-term — frame honestly.

## 5. Demo

> ⚠️ Model is strong single/parallel (92–96%) but weak long-horizon agentic (MT 16.6%, TauBench 1/115).
> Demo MUST play to strengths and be **recorded** (never live-bet an 8B model in an agent loop).
> Serving needs the GPU free (busy with gen until ~done) — same window as eval.

- [~] **A. (RECOMMENDED) Custom scoped tool-calling demo, recorded — CODE BUILT + UPGRADED.** In `demo/`:
      `tools.py` (**now 10 tools**), `app.py` (Gradio chat), `gcal.py` (new), `serve_demo.sh`
      (proven vllm/hermes flags), `demo_script.md` (prompts + talking points + base-vs-final).
      - **Chatbot UX redesign (2026-06-12):** `app.py` no longer renders raw 🔧/↳ bubbles — it answers
        in **natural language** and tucks each turn's tool calls into one collapsible "🛠️ N tool call(s)"
        panel below the reply. Added an `ast`-based **XLAM fallback** (`_parse_xlam`) so `[func(args)]`
        output the hermes parser misses still executes (the real blocker that made tools silently not fire).
      - **Real `web_search`:** now hits **Tavily** when `TAVILY_API_KEY` is in `.env` (canned fallback) —
        verified live.
      - **Otsuka sales tools (new):** `search_products`, `get_product_info`, `create_quote`
        (discount + 10% tax off a 12-SKU generic IT catalog), `schedule_meeting` (**real Google Calendar**
        via `gcal.py`; `(simulated)` fallback if creds/token/network fail). System prompt injects today's
        date for relative-date resolution. **All verified offline** (smoke test passes; quote math correct).
  - [x] Deps installed into `.venv`; `requirements.txt` + `.gitignore` (creds/token) + `demo_script.md`
        updated with GCP OAuth setup. Quote/search/product/meeting tools smoke-tested standalone.
  - [ ] **Still needs GPU free / end-to-end:** `./demo/serve_demo.sh` → `python demo/app.py` → run the
        chained sales hero prompt (`search_products → create_quote → schedule_meeting`) against the live
        model; confirm XLAM path + natural-language answers + concrete dates → record.
  - [ ] **One-time user action:** Google Cloud OAuth setup (enable Calendar API, Desktop client →
        `demo/credentials.json`, pre-warm `token.json`) before any real-calendar recording.
- [ ] **B. (only if insisted) Real agent harness** (opencode/Cline) — constrain to **1–2 step**
      rehearsed tasks ("create a file with this text", "read & summarize this file"), never multi-step
      refactors. Test it actually drives our served model first. High risk: exact regime where the
      model is weakest + protocol/format fragility.
- [ ] **Base-vs-final side-by-side:** same prompts to stock base model vs our finetune — show (1)
      natural-language chat quality and (2) tool-calling (base narrates/hallucinates calls; ours emits
      clean calls). The before/after is the most legible "wow" for non-technical viewers.
- [ ] Serve via OpenAI-compatible endpoint (vLLM, correct FC parser); record a screen capture.

## 6. Mid-term Presentation (Japanese 🇯🇵)

- [ ] Build slide deck in Japanese
  - [ ] Dataset description (sources, sizes, blend, synthetic additions)
  - [ ] **Dataset analysis:** the split + how it *evolved* — xLAM 60k → +ToolACE (TUS-filtered) →
        +ToolMind 10k → + targeted synthetic (clarify/stop_loop/abstain). Composition viz
        (pie/sankey), why each source was added, dedup/filtering. Show **a real generated example**.
  - [ ] **Evaluation progress from the start** — clean, honest progression
  - [ ] Method overview (SFT → RL → quantisation)
  - [ ] Demo screenshots / recording
  - [ ] Updated leaderboard scores

  **Wow-factor candidates (pick 2–3 that land):**
  - [ ] **Live/recorded demo** (Section 5) — the single biggest hook for non-technical viewers.
  - [ ] **Base-vs-final before/after** — side-by-side chat + tool-calling; instantly legible.
  - [ ] **The "diagnose → generate → retrain" loop diagram** — shows method/rigor: we *measured* the
        failure, *built data to fix it*, retrained. (Frontier-lab-style closed loop.)
  - [ ] **Headline numbers that pop:** "96% single-turn tool accuracy", "~2,751 distinct tools",
        "~10k targeted examples auto-generated by a 72B teacher with structured decoding".
  - [ ] **Eval progression chart** (line/bar, baseline → each milestone) — the data story in one image.
  - [ ] Honest "hard problem" framing: multi-turn agentic is the frontier; here's our attack on it.

## 7. Phase 2 Planning

- [?] **Finalise the Phase 2 idea / scope** (lock direction before deep execution)

## 8. Backlog / if-time (post mid-term)

- [ ] **Benchmark with smaller models** — same data/recipe on smaller bases (e.g. Qwen3-4B/1.7B,
      Llama-3.2-3B) → accuracy-vs-size curve; find the smallest model that holds tool-calling quality
      (deployment/cost story for the deck).
- [ ] **Find a better quantisation technique** — current teacher AWQ; for *serving our model* compare
      AWQ vs GPTQ vs bf16 (and MXFP8 **only if** the exp4 step-1 stall is ever resolved — see §2);
      measure tok/s + accuracy delta on BFCL. Tie into FP8 training work (§2) — quantised train + serve.
- [ ] **Commit the synthetic generator** — still uncommitted working tree; got reverted twice already.
- [ ] **Abstain family** — finish/run later (skipped for mid-term build) for the "final final" model.
- [ ] **What's likely still left (review):**
  - [ ] End-to-end repro script (gen → blend → train → eval) so exp5 is one command.
  - [ ] Dedup / diversity audit of the synthetic set before training (n-gram/embedding).
  - [ ] Decide blend ratio (synthetic % of mix) + replay old data to guard the 95% single-turn AST.
  - [ ] Tool-sampling bias toward multi-step/stateful APIs (toolmind tools are flatter than TauBench).
  - [ ] Serving cost/latency numbers for the demo model (for the deployment slide).

---

### Notes / open questions
- Single GB10 box → one 72B teacher at a time; sequential generation only.
- Relevant memory: synthetic-data-gen env, DPO resume state, TauBench eval state.
- Output writes only at end-of-mode (after judge) → never kill a gen run mid-mode.
