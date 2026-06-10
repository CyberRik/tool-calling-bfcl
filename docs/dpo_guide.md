# DPO Preference Alignment — A Complete Guide

> **Audience:** you, learning how the Stage-2 DPO add-on works end to end.
> **Scope:** the *what*, the *why*, and a line-by-line tour of every file we wrote.
> **Companion docs:** [`docs/research/dpo_experiment.md`](research/dpo_experiment.md)
> is the short research note (motivation + decision criteria). This file is the
> deep, teaching version.

---

## 0. TL;DR

We added an **optional second training stage** on top of the SFT model. SFT
*imitates* correct tool calls; DPO additionally *pushes the model away from*
wrong tool calls (hallucinated args, missing required args, wrong tool). We do
this by:

1. Taking each ground-truth tool call as the **"chosen"** answer,
2. Programmatically **corrupting** it into a plausible-but-wrong **"rejected"** answer,
3. Training with **DPO** so the model raises the probability of *chosen* relative
   to *rejected*.

Everything lives in **new files only** — nothing in the SFT/eval path imports it,
so the whole feature can be deleted with zero impact.

---

## 1. Background: what is DPO and why use it here?

### 1.1 The problem SFT leaves behind

Supervised fine-tuning (SFT) trains the model to *reproduce* the ground-truth
assistant turn. Its loss only ever says **"make the correct token more likely."**
It never explicitly says **"make this specific wrong behavior less likely."**

Our error analysis (`docs/sheets/sheet5_key_findings.csv`, finding F5) shows the
model keeps making a few characteristic mistakes:

- **Argument hallucination** — inventing parameters the user never asked for.
- **Missing required arguments** — dropping a parameter the tool needs.
- **Wrong-tool selection** — calling a different function than the right one.

These are *contrastive* failures: for any given prompt there's a right call and a
family of nearby wrong calls. That's exactly the shape DPO is built for.

### 1.2 The DPO idea (intuition)

DPO ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)) trains on
**pairs**: a preferred response `y_w` ("win"/chosen) and a dispreferred response
`y_l` ("lose"/rejected) for the same prompt `x`. It nudges the model so that,
*relative to a frozen reference copy of itself*, the chosen response gets more
probability and the rejected gets less.

The "relative to a frozen reference" part is the trick that keeps the model from
drifting off into gibberish: it can only move so far from where SFT left it.

### 1.3 The DPO loss (the one equation worth knowing)

Define an implicit "reward" as how much more likely the **policy** `π_θ` (the
model we're training) makes a response compared to the frozen **reference**
`π_ref` (the SFT model):

```
r(x, y) = β · log( π_θ(y | x) / π_ref(y | x) )
```

DPO's loss is just a logistic (sigmoid) loss on the *difference* of rewards
between chosen and rejected:

```
L = − log σ(  r(x, y_w) − r(x, y_l) )
  = − log σ(  β·[ logπ_θ(y_w|x) − logπ_ref(y_w|x) ]
            − β·[ logπ_θ(y_l|x) − logπ_ref(y_l|x) ] )
```

Reading the metrics you'll see in the logs:

| Metric              | Meaning                                                        |
|---------------------|---------------------------------------------------------------|
| `logps/chosen`      | log-prob the model assigns to the chosen completion           |
| `logps/rejected`    | log-prob for the rejected completion                          |
| `rewards/chosen`    | `β·(logps/chosen − ref logps/chosen)` — 0 at the very start    |
| `rewards/margins`   | `rewards/chosen − rewards/rejected` — **want this to grow**    |
| `rewards/accuracies`| fraction of pairs where chosen reward > rejected reward        |
| `loss`              | starts at **ln 2 ≈ 0.6931** and should decrease               |

**Why loss starts at 0.6931:** at step 0 the policy *is* the reference (the LoRA
adapter is freshly initialized to zero effect), so both rewards are 0, the margin
is 0, and `−log σ(0) = −log(0.5) = ln 2`. Seeing exactly `0.6931` at the start is
a healthy sign that the reference wiring is correct.

- **`β` (beta):** how hard the reference leash pulls. We use `0.1`. Higher β =
  stay closer to the SFT model (safer, less movement). If the model "mode
  collapses" (format breaks, single-turn accuracy drops), raise β → 0.3.

---

## 2. Design principles (why the code looks the way it does)

1. **Removable add-on.** New files only. No edits to `trainer.py`, `dataset.py`,
   `config.py`, or any existing config. The DPO trainer loads its *own* JSONL; it
   does not touch `build_datasets()`. Delete the files → feature gone.

2. **Reuse existing infra read-only.** `load_config` / `apply_env_overrides` /
   `resolve_path`, `build_lora_config` / `build_bnb_config`, `set_seed`,
   `load_training_tokenizer`, and `merge_adapter.py`. The CLIs mirror the shape of
   `scripts/train.py`.

3. **One model in memory (the "implicit reference" trick).** See §4.2 — this is
   the single most important implementation detail.

4. **Pre-rendered data format.** We render `prompt`/`chosen`/`rejected` to strings
   *ourselves* using the model's own chat template, so TRL never re-applies a
   template. This guarantees the training strings are byte-for-byte what the SFT
   model emits. See §3.3.

---

## 3. The data pipeline — `preference_builder.py`

**File:** `src/toolcall_lm/data/preference_builder.py`
**CLI:** `scripts/build_preference_data.py`
**Runs on:** CPU only, no GPU. Fast (~a minute for 50k rows).

### 3.1 Input → output at a glance

Input is the *same* processed JSONL the model was SFT'd on
(`data/train/processed/train_with_toolmind_10k.jsonl`). Each row has a `messages`
list and a `tools` list. Output is one JSON object per line:

```json
{"prompt":   "<rendered context + 'assistant should answer now' prompt>",
 "chosen":   "<rendered ground-truth tool call + <|im_end|>>",
 "rejected": "<rendered corrupted tool call + <|im_end|>>",
 "strategy": "drop_required_arg"}
```

Build result on our data: **50,457 rows scanned → 10,000 pairs (9,500 train /
500 val)**. ~40k rows are skipped because they have no assistant tool-call turn.

### 3.2 Corruption strategies — `corrupt_tool_calls()` (lines 120–211)

For each row we take the first assistant turn that has structured `tool_calls`,
**deep-copy it**, pick one call at random, and apply **exactly one** corruption.
The four strategies map directly onto the failure modes from §1.1:

| Strategy            | What it does                                                              | Targets failure mode      |
|---------------------|--------------------------------------------------------------------------|---------------------------|
| `drop_required_arg` | removes one argument, **preferring a *required* one** (`required` set)    | missing required argument |
| `hallucinate_arg`   | adds a key that's **not** in the tool schema (`verbose`, `limit`, …)      | argument hallucination    |
| `swap_tool`         | replaces the function name with **another tool's** name                   | wrong-tool selection      |
| `corrupt_value`     | changes an argument value to a **different in-type** value                | wrong argument value      |

Two robustness details worth understanding:

- **Applicability filtering (lines 160–173).** Not every strategy fits every call.
  `drop_required_arg`/`corrupt_value` need the call to *have* arguments;
  `swap_tool` needs another name to swap to. The code builds the list of
  *applicable* strategies, shuffles it, and uses the first one that actually
  works. If none apply, it returns `None` and the row is skipped (counted in
  `skipped_no_corruption`).

- **Schema awareness (lines 63–80, `_schema_properties`).** To hallucinate a key
  that's genuinely *not* in the schema, and to prefer *required* args when
  dropping, we read the tool's parameter schema. Our data has two shapes
  (OpenAI-style `function.parameters.{properties,required}` and a ToolMind variant
  using `function.arguments`); the helper tolerates both and falls back to
  schema-free behavior if neither is present.

- **In-type value corruption (`_corrupt_value`, lines 101–111).** `bool → not v`,
  `int → v+7`, `float → v+1.5`, `str → v+"_x"`. Staying in-type keeps the rejected
  call *plausible* (a wrong value, not malformed JSON) — which is what makes it a
  useful negative.

> **Determinism.** Everything is driven by a single seeded `random.Random(seed)`
> (`seed` defaults to `data.split_seed = 1234`). Rebuilding produces identical
> pairs. The input is never mutated — we always work on a `copy.deepcopy`.

### 3.3 Rendering a row into a triple — `build_pair_from_row()` (lines 237–303)

This is where the "byte-for-byte matches SFT output" guarantee comes from:

```
prompt_msgs   = messages[:i]                      # everything before the tool call
chosen_msg    = messages[i]                        # the real tool-call turn
rejected_msg  = deepcopy(chosen_msg); .tool_calls = corrupted
```

Then we render with the **model's own tokenizer/chat template**:

```python
prompt_str   = apply_chat_template(prompt_msgs,               tools=tools, add_generation_prompt=True)
full_chosen  = apply_chat_template(prompt_msgs + [chosen_msg],   tools=tools, add_generation_prompt=False)
full_rejected= apply_chat_template(prompt_msgs + [rejected_msg], tools=tools, add_generation_prompt=False)
```

and recover the completion by **stripping the prompt prefix**:

```python
chosen_str   = full_chosen[len(prompt_str):]
rejected_str = full_rejected[len(prompt_str):]
```

Two correctness guards (lines 285–294):

- The full renders **must start with** `prompt_str` (else the prompt isn't a clean
  prefix and the slice would be wrong) → skip, count `skipped_render`.
- `chosen_str != rejected_str` and chosen isn't blank → else `skipped_identical`.

Because the tool schemas live inside the rendered `prompt` and all special tokens
(`<|im_start|>`, `<|im_end|>`, the `<think>` block the Qwen3 template injects) are
already baked in, **TRL will not re-template anything** — it just compares
strings. This is what the project calls "standard (pre-rendered) DPO format."

### 3.4 Splitting — `build_preference_dataset()` (lines 306–338)

Builds all pairs, then does a **seeded shuffle** and slices off `val_fraction`
(5%) for validation. Same seed every run → stable split. `max_rows` caps the
*input rows* scanned (used by the dry run to build a tiny slice).

### 3.5 The CLI — `scripts/build_preference_data.py`

Thin Typer wrapper. It loads the tokenizer from `cfg.model.name` (**the merged SFT
checkpoint**, so the template matches), reads the rows, calls the builder, writes
`dpo_pairs.jsonl` + `dpo_pairs_val.jsonl`, and prints a summary with per-strategy
counts and skip reasons.

```bash
python scripts/build_preference_data.py \
    --config configs/train_dpo.yaml \
    --input  data/train/processed/train_with_toolmind_10k.jsonl \
    --out    data/train/preference/dpo_pairs.jsonl
```

> ⚠️ **Gotcha we hit (now fixed):** this script calls `load_dotenv()` +
> `apply_env_overrides()`. Your `.env` had `BASE_MODEL=…/toolcallLM/qwen3`, and
> `apply_env_overrides` maps `BASE_MODEL → cfg.model.name`. That **clobbered** the
> merged-checkpoint path and made the tokenizer load fail. The fix (in both
> `build_preference_data.py` and `train_dpo.py`) is to **snapshot `cfg.model.name`
> before** `apply_env_overrides` and restore it after — DPO must use the merged
> model, never the base model. See §6.

---

## 4. The training — `dpo_trainer.py`

**File:** `src/toolcall_lm/training/dpo_trainer.py`
**CLI:** `scripts/train_dpo.py`
**Entry point:** `run_dpo_training(cfg, resume="auto") -> Path`

### 4.1 What it does, in order

1. Make the output dir, set up logging, **seed**, persist the resolved config.
2. **Load the tokenizer** from the merged checkpoint with
   `use_training_template=False` (pairs are *already* rendered — we don't want the
   `{% generation %}` training template re-applied).
3. **Load the preference JSONL** (train + optional val) via
   `datasets.load_dataset("json", …)`.
4. **Load the base model** = the merged SFT checkpoint (bf16, `device_map={"":0}`).
5. **Set the SDPA backend** (see §7.2).
6. **Build a fresh LoRA** and hand it to `DPOTrainer` as `peft_config`.
7. **Build `DPOConfig`** by filtering `cfg.train` against the real `DPOConfig`
   signature (so unknown keys are ignored with a warning instead of crashing).
8. `trainer.train()`, then save the adapter to `…/final`.

### 4.2 ⭐ The implicit-reference trick (the key memory optimization)

DPO needs **two** models: the policy `π_θ` (training) and the reference `π_ref`
(frozen). Naively that's two copies of an 8B model = ~32 GB.

Instead (lines ~106–135):

```python
lora_config = build_lora_config(...)          # a FRESH adapter
trainer = DPOTrainer(
    model=model,            # the merged SFT model
    ref_model=None,         # <-- no separate reference model
    peft_config=lora_config,
    ...
)
```

When you pass `ref_model=None` **and** a `peft_config`, TRL computes the reference
log-probs by **temporarily disabling the LoRA adapter** — i.e. the *same weights*
serve as both:

- **policy** = base model **+** adapter enabled,
- **reference** = base model **with adapter disabled**.

So only **one 16 GB model** sits in memory. On the 128 GB unified-memory GB10
this is the difference between "fits comfortably" and "OOM." (You can confirm with
`nvidia-smi` during a run — there's only one model resident.)

### 4.3 Dynamic `DPOConfig` construction (lines ~109–125)

```python
valid_keys = set(inspect.signature(DPOConfig.__init__).parameters.keys())
for k, v in cfg.train.items():
    if k in valid_keys: dpo_kwargs[k] = v
    else: log.warning("train.%s is not a valid DPOConfig parameter; ignoring.", k)
```

This is why the config can carry both Trainer args (`learning_rate`, `bf16`, …)
and DPO-specific args (`beta`, `loss_type`, `max_length`) in one `train:` block —
each is routed to `DPOConfig` only if it's a real parameter. It also means
`overfit_single_batch` / `group_by_length` (SFT-only knobs) are explicitly
skipped.

> **TRL 1.5.1 note:** `DPOConfig` has **no** `max_prompt_length`. We rely on
> `max_length` (total prompt+completion cap = 4096). Since our completions are
> tiny (~36 tokens) the cap effectively bounds the prompt.

### 4.4 The CLI — `scripts/train_dpo.py`

Typer entry point mirroring `scripts/train.py` (`--config`, `--resume`). Contains
the same `BASE_MODEL`-preservation fix described in §3.5 — **DPO ignores the
`BASE_MODEL` env override** and always uses the merged checkpoint named in the
config.

---

## 5. Configs

| File                          | Role                                                            |
|-------------------------------|-----------------------------------------------------------------|
| `configs/train_dpo.yaml`      | full run recipe (`extends: train_common.yaml`)                  |
| `configs/train_dpo_dry_run.yaml` | 20-step smoke (`extends: train_dpo.yaml`)                    |
| `configs/eval_dpo_bfcl.yaml`  | BFCL eval of the merged DPO model (`extends: eval_bfcl.yaml`)   |

Key hyperparameters (`train_dpo.yaml`) and *why*:

```yaml
model:
  name: ./outputs/merged_toolmind_exp3_step600   # merged SFT model = policy init + frozen ref
  attn_implementation: sdpa                        # FA2 not installed; avoids the FA4 monkeypatch
quantization: { mode: none }                       # full bf16, no bitsandbytes
train:
  learning_rate: 5.0e-5      # << SFT's 2e-4 — DPO needs a much smaller step
  num_train_epochs: 1
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4   # effective batch = 16
  bf16: true
  gradient_checkpointing: true
  torch_compile: false       # safer with DPO's dual forward
  # ---- DPO-specific ----
  beta: 0.1                  # KL leash; raise to 0.3 if single-turn regresses
  loss_type: sigmoid         # vanilla DPO
  max_length: 4096
```

The dry-run overrides just cap it: `max_steps: 20`, no eval/save, `report_to: []`,
and points at the tiny `dpo_pairs_dry*.jsonl`.

---

## 6. End-to-end run sequence

```bash
# 1. Build preference pairs (CPU, fast)
python scripts/build_preference_data.py --config configs/train_dpo.yaml \
    --input data/train/processed/train_with_toolmind_10k.jsonl \
    --out   data/train/preference/dpo_pairs.jsonl

# 2. 20-step smoke — verify loss≈0.6931 then drops, margins log, one model resident
python scripts/train_dpo.py --config configs/train_dpo_dry_run.yaml

# 3. Full run (1 epoch, LoRA on the frozen merged reference)
python scripts/train_dpo.py --config configs/train_dpo.yaml

# 4. Merge the DPO adapter onto the SFT model
python scripts/merge_adapter.py \
    outputs/merged_toolmind_exp3_step600 \
    outputs/checkpoints/dpo_toolmind_exp3/final \
    outputs/merged_dpo_toolmind_exp3

# 5. Evaluate vs the SFT baseline
python scripts/eval_bfcl.py --config configs/eval_dpo_bfcl.yaml
```

### Decision criteria (from the research note)

- **Win:** hallucination / irrelevance / `live_relevance` improve, **and**
  single-turn function-calling is **not** regressed by > 2 pp → keep DPO.
- **Mode collapse** (single-turn drops, format breaks): raise `beta → 0.3`, drop
  `lr → 1e-5`, rerun.
- **No movement:** revisit the corruption mix or use teacher-generated negatives.

> Reward metrics are **diagnostic only**. BFCL is the real decision metric.

---

## 7. Lessons learned & gotchas (debugging notes)

These are the real things that bit us — keep them in mind when you re-run.

### 7.1 The `BASE_MODEL` env override clobbered `model.name`
`.env` has `BASE_MODEL=…`, and `apply_env_overrides` maps it to `cfg.model.name`.
For SFT that's correct; for **DPO it's wrong** — DPO must start from the *merged*
checkpoint. Both DPO scripts now snapshot and restore `cfg.model.name` around
`apply_env_overrides`. Symptom was a confusing `HFValidationError: Repo id must be
in the form 'repo_name'…` (HF tried to treat the stale path as a hub id).

### 7.2 Attention backend on the GB10 (sm_121)
The GPU is compute capability **sm_121**, torch **2.12.0+cu130**. A micro-benchmark
of `scaled_dot_product_attention` at L=4096 showed:

| SDPA backend     | time/call | peak mem |
|------------------|-----------|----------|
| FLASH            | 8 ms      | 0.84 GB  |
| MEM_EFFICIENT    | 20 ms     | 0.84 GB  |
| MATH             | **751 ms**| **26 GB**|

The **math** fallback is ~94× slower and ~31× heavier because it materializes the
full L×L score matrix. `dpo_trainer.py` therefore disables the math backend and
prefers flash/mem-efficient when `attn_implementation == "sdpa"`. (The flash
*kernel* works on sm_121 via torch's SDPA — you do **not** need the `flash-attn`
package, which is hard to build on this bleeding-edge stack.)

### 7.3 ⚠️ OPEN: per-step speed
Even so, the dry run was slow (~3–6 min/step), which would make the full run
(~594 steps) take **20–35 h**. Disabling math SDP did **not** obviously fix it,
which suggests the bottleneck is **not** attention but the **DPO log-prob
computation over the 151 k-token vocabulary on long prompts** (p50 ≈ 1,740, p90 ≈
3,300 tokens — the system prompt embeds every tool schema). If confirmed,
flash-attn wouldn't help much; the practical levers are:
- **subsample** to ~3,000 pairs for a first overnight result, or
- reduce token throughput some other way (length filtering, smaller batch on
  fewer long examples).
This was being investigated when the session paused. See
[[dpo-stage-resume-state]] in memory.

### 7.4 Operational notes
- Use `.venv/bin/python` — there's no system `python` on PATH.
- **Don't** `pkill -f scripts/train_dpo.py` — the pattern matches the killing
  shell's own command line and kills it (exit 144). Kill by explicit PID.
- The smoke's `learning_rate: 0` at step 3 is a *dry-run artifact*: with only 41
  examples the cosine schedule thinks training is already over. The full run with
  9,500 pairs won't have this.

---

## 8. How to remove the whole feature

Delete:

```
src/toolcall_lm/data/preference_builder.py
src/toolcall_lm/training/dpo_trainer.py
scripts/build_preference_data.py
scripts/train_dpo.py
configs/train_dpo.yaml  configs/train_dpo_dry_run.yaml  configs/eval_dpo_bfcl.yaml
data/train/preference/         # generated pairs
outputs/checkpoints/dpo_*      # adapters
outputs/merged_dpo_*           # merged DPO models
docs/research/dpo_experiment.md   docs/dpo_guide.md
```

Nothing in the SFT or eval path imports any of these, so the branch can be dropped
entirely with **zero impact on `master`**.

---

## 9. File map (quick reference)

```
src/toolcall_lm/data/preference_builder.py   corruption + render → preference triples
src/toolcall_lm/training/dpo_trainer.py       run_dpo_training(): implicit-ref DPO via TRL
scripts/build_preference_data.py              CLI: build dpo_pairs.jsonl  (CPU)
scripts/train_dpo.py                          CLI: launch DPO training    (GPU)
configs/train_dpo.yaml                        full recipe (beta, lr, batch, max_length)
configs/train_dpo_dry_run.yaml                20-step smoke
configs/eval_dpo_bfcl.yaml                    BFCL eval of merged DPO model
docs/research/dpo_experiment.md               short research note (motivation, criteria)
docs/dpo_guide.md                             ← you are here (the teaching version)
```
