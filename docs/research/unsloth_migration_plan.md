# Unsloth Migration Plan — ToolCallLM (Qwen3-8B)

**Date:** 2026-06-11
**Author:** stack audit (automated)
**Scope:** Migrate the SFT training path from **TRL `SFTTrainer` + PEFT + full-BF16 base** to **Unsloth `FastLanguageModel` + `unsloth/Qwen3-8B-unsloth-bnb-4bit`** on a single DGX Spark GB10 (122 GB usable unified memory).

> **TL;DR verdict:** Migration is viable and the repo is already half-way there (the current `Dockerfile` already `pip install`s `unsloth`/`unsloth_zoo`). The real work is **swapping the model-loading + masking layer**, not the data or the infra. The primary win is **VRAM** (4-bit base → ~4–5× smaller weights), which buys larger batch/seq headroom; the throughput win on Blackwell-ARM is **real but unverified** and should be benchmarked, not assumed. The biggest risk is the **library-version downgrade** Unsloth's tested recipe implies (`transformers 5.2 → 4.56`, `trl 0.26 → 0.22`), which forces us to drop `flash_attention_4` and the custom `{% generation %}` masking in favour of Unsloth's `train_on_responses_only`.

---

## 0. Current stack — what we actually run today

Reconstructed from `src/toolcall_lm/training/trainer.py`, `configs/*.yaml`, `Dockerfile`, `env.example`.

| Dimension | Current value | Source |
|---|---|---|
| Base model | `Qwen/Qwen3-8B` (full **BF16** weights) | `configs/base.yaml` |
| Trainer | `trl.SFTTrainer` + `SFTConfig` | `trainer.py:299` |
| PEFT | `peft.get_peft_model`, LoRA r=16 α=32 drop=0.05, all 7 proj modules | `train_common.yaml`, `lora_config.py` |
| Quantization (default) | **none** (`train_lora.yaml`); `nf4`/`int8` available via bitsandbytes | `lora_config.py:81` |
| Dataset | `data/train/processed/exp4_40k_merged.jsonl` (40 000 rows, 313 MB; OpenAI `messages`+`tools`) | confirmed |
| Masking | **response-only**, explicit `-100` labels built **outside** TRL via `{% generation %}` markers in TRL's `qwen3_training.jinja`, boundary-diff fallback | `data/masking.py`, `tokenizer_setup.py` |
| Collator | `DataCollatorForSeq2Seq`, `pad_to_multiple_of=16`, `skip_prepare_dataset=True` | `trainer.py:274` |
| seq_len | **8192** (overlong → turn-aware truncation, then drop) | `base.yaml` |
| Pad token | reuse `<|endoftext|>` (no embed resize → keeps embeddings frozen, saves ~12 GB) | `tokenizer_setup.py:23` |
| Attention | `flash_attention_4` via monkeypatch (`utils/fa4_patch.py`) | `trainer.py:165` |
| FP8 path | Transformer Engine, MXFP8 block scaling + `gradient_checkpointing=true` | `utils/te_patch.py`, memory `project_fp8_production_recipe` |
| Throughput flags (BF16) | `batch=16`, `accum=1`, `torch_compile=true`, `group_by_length`, `adamw_torch_fused` | `train_lora.yaml` |
| Reliability | checkpoint resume (`--resume auto`), watchdog thread, Discord/Telegram notifier, status store | `trainer.py` |
| Data augmentation | schema jitter (Python-sig @ p=0.5), schema dropout (p=0.15), thought injection | `data/dataset.py` |
| Lib versions (image) | `transformers==5.2.0`, `trl==0.26.1`, `datasets==4.3.0`, `bitsandbytes 1.33.7-preview (aarch64)`, flash-attn 2.8.2, triton+xformers from source | `Dockerfile` |
| Container base | `nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04` (ARG `IMAGE`); `env.example` overrides to `nvcr.io/nvidia/pytorch:26.02-py3` | `Dockerfile`, `env.example` |

**Key structural fact:** the trainer reads the JSONL **directly** and feeds `row["messages"]` + `row["tools"]` to `tokenizer.apply_chat_template(...)`. There is no preprocessing pass at train time — whatever rendering the Qwen3 chat template produces from the structured `tool_calls` **is** the training target. (`data/preprocess.py` *can* convert `tool_calls` → BFCL Python string `[func(p=v)]`, but that path is not invoked by `build_datasets`; the committed `exp4_40k_merged.jsonl` still carries **structured** `tool_calls`.) This rendering must be reproduced byte-for-byte after migration — see §5.

---

## 1. Pipeline comparison: Current vs Unsloth

| Stage | Current (TRL + PEFT) | Unsloth target | Change cost |
|---|---|---|---|
| **Model load** | `AutoModelForCausalLM.from_pretrained(Qwen/Qwen3-8B, torch_dtype=bf16, device_map={"":0})` + FA4 monkeypatch | `FastLanguageModel.from_pretrained("unsloth/Qwen3-8B-unsloth-bnb-4bit", load_in_4bit=True, max_seq_length=8192)` | **Rewrite** (~20 lines) |
| **PEFT attach** | `get_peft_model(model, LoraConfig(...))` | `FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, target_modules=[...], use_gradient_checkpointing="unsloth")` | **Rewrite** (1:1 param map) |
| **Tokenizer / template** | custom: install TRL `qwen3_training.jinja` with `{% generation %}` | Unsloth ships Qwen3 template; use stock `tokenizer.apply_chat_template` | **Replace** masking source |
| **Masking** | explicit `-100` labels precomputed in `masking.py`; `skip_prepare_dataset=True` | `train_on_responses_only(trainer, instruction_part, response_part)` applied to a **text** dataset | **Rewrite** (simpler) |
| **Dataset** | pretokenized `{input_ids, attention_mask, labels}` Datasets | text dataset (`{"text": ...}`) rendered via `apply_chat_template`, then Unsloth tokenizes | **Rewrite** mapping fn |
| **Collator** | `DataCollatorForSeq2Seq(pad_to_multiple_of=16)` | Unsloth/TRL default collator (handled internally) | **Remove** |
| **Trainer** | `trl.SFTTrainer(args=SFTConfig(...))` | same `trl.SFTTrainer` — Unsloth patches it | **Keep**, adjust `SFTConfig` kwargs |
| **Attention** | FA4 monkeypatch | Unsloth's own fused attention (FA2/xformers) — **do not** force FA4 | **Remove** FA4 patch |
| **Quant** | none / nf4 / int8 | 4-bit dynamic BnB baked into the `-unsloth-bnb-4bit` model | **Simplify** (no bnb config) |
| **FP8 / TE** | TE MXFP8 + TE checkpoint patch | **Not compatible** with Unsloth path — mutually exclusive | **Park** (keep as separate BF16/TE branch) |
| **Reliability** (watchdog/notifier/resume/status) | callbacks + `trainer.train(resume_from_checkpoint=...)` | **Unchanged** — all callbacks are framework-agnostic | **Keep** |
| **Data aug** (jitter/dropout/thought) | in `build_datasets` | port into the text-rendering map fn | **Port** (logic reusable) |

**What does NOT change:** the JSONL data, the 40k composition, the LoRA hyperparameters, the reliability stack (watchdog/notifier/status/resume), the BFCL eval harness, the adapter-merge script. Roughly **80 % of the repo is untouched**; the migration is concentrated in one new trainer module + one new config.

---

## 2. VRAM estimate

GB10 has 122 GB usable **unified** memory, so "fits" is never the question here — the question is how much headroom we unlock for batch × seq. Estimates below are for **Qwen3-8B**, LoRA r=16 on all 7 projections, AdamW (LoRA params only have optimizer state).

| Component | Current BF16 LoRA | Unsloth 4-bit LoRA |
|---|---|---|
| Base weights | 8.2 B × 2 B ≈ **16.4 GB** | 8.2 B × ~0.55 B (NF4 + dynamic) ≈ **4.5–5.5 GB** |
| LoRA params (fwd/bwd) | ~40 M × 2 B ≈ 0.1 GB | ~40 M × 2 B ≈ 0.1 GB |
| Optimizer (AdamW, LoRA only) | ~40 M × 8 B ≈ 0.3 GB | ~40 M × 8 B ≈ 0.3 GB |
| Activations @ seq 8192 | dominant term; **scales with batch** | dominant term; Unsloth GC ("unsloth" mode) cuts this hard |
| **Static (weights+opt) subtotal** | **~17 GB** | **~5–6 GB** |

**Activation-bound regimes (the part that actually matters at seq 8192):**

- **Current `train_lora.yaml` (batch=16, accum=1, GC=off, seq 8192):** activations at batch 16 × 8192 are very large; this config's claimed "~22 GB peak" is the *static* figure and is **optimistic** for batch 16 with GC off. Realistic peak is well into the tens of GB — it runs only because of the 122 GB pool. This is also exactly the regime that produced the historical **silent unified-mem OOM at seq 8192 with GC off** (see memory `project_fp8_production_recipe`).
- **Unsloth 4-bit + `use_gradient_checkpointing="unsloth"`:** static drops to ~5–6 GB and activations are checkpointed. Expect:
  - **batch 2, seq 8192:** ~9–13 GB peak
  - **batch 8, seq 8192:** ~22–30 GB peak
  - **batch 16, seq 8192:** ~40–55 GB peak (comfortable on 122 GB; gives huge accum=1 batches)

**Takeaway:** Unsloth frees roughly **11–12 GB of static memory** and, more importantly, makes large-batch seq-8192 training safe by checkpointing activations by default — directly retiring the seq-8192 OOM failure class. **Numbers are estimates; confirm with a 20-step gate run** (reuse the FP8 gate methodology, target a logged peak).

---

## 3. Throughput estimate

> **Honesty flag:** Unsloth's headline "2× faster / 70 % less VRAM" benchmarks are measured on **x86 + consumer/H100 NVIDIA GPUs**. GB10 is **Blackwell + ARM (sm_121)**. Unsloth's Triton kernels need sm_121-tuned builds (the repo already builds Triton + xformers from source for exactly this reason). **Do not promise a 2× number — benchmark it.**

What we can say with confidence:

| Factor | Direction | Why |
|---|---|---|
| 4-bit base GEMMs | **+ throughput** | Less memory traffic; Unsloth fuses dequant into the matmul |
| Unsloth fused LoRA / RoPE / cross-entropy kernels | **+ throughput** | Removes Python/kernel-launch overhead per step |
| `use_gradient_checkpointing="unsloth"` | **− per-step**, **+ effective** | Recompute costs ~20 % step time but enables much larger batches → higher tokens/s overall |
| Loss of `torch_compile` + `flash_attention_4` | **− potential** | Current BF16 path is *already* compiled + FA4; Unsloth replaces these with its own kernels, so this is a **swap, not a pure gain** |
| ARM/sm_121 kernel maturity | **unknown** | Some Unsloth Triton paths may fall back to slower generic kernels on Blackwell |

**Realistic expectation:** net **throughput parity to ~1.5× tokens/s** vs the current compiled BF16 FA4 path, with the **bigger practical win being VRAM headroom** (bigger batches, no seq-8192 OOM, no TE/FP8 fragility). On a 40k-row × 3-epoch run this could translate to a meaningfully shorter wall-clock, but **the only credible number is one you measure** — run the benchmark in §10, step 6.

**Benchmark protocol:** identical seed/data slice (2000 rows), seq 8192, log `train_samples_per_second` + peak mem for: (a) current `train_lora.yaml`, (b) Unsloth batch-matched, (c) Unsloth batch-maxed. Record in `docs/research/fp8_benchmark.md` alongside the existing FP8 numbers.

---

## 4. Chat-template compatibility

**Status: compatible, with one required correctness check.**

- The current pipeline does **not** use Qwen3's *native* template for masking — it installs **TRL's `qwen3_training.jinja`** specifically because it carries `{% generation %}` markers that `return_assistant_tokens_mask=True` needs (`tokenizer_setup.py:75`). Unsloth does **not** rely on those markers; it masks via `train_on_responses_only(...)` using literal **part strings** (`instruction_part`, `response_part`). So the dependency on `qwen3_training.jinja` **goes away**.
- `unsloth/Qwen3-8B-unsloth-bnb-4bit` ships the standard Qwen3 chat template. For SFT rendering we call:
  ```python
  tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                add_generation_prompt=False, enable_thinking=False)
  ```
  - `enable_thinking=False` is required — the dataset contains **no `<think>` blocks**, and Qwen3's default thinking mode would otherwise inject reasoning scaffolding the labels don't cover.
- **Masking equivalence:** `train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")` masks everything except assistant spans across **all** turns — functionally identical to the current `response_only=True` behaviour (system, user, and `tool` results all → `-100`). ✅

**Required check (do once, blocking):** render 20 sample rows through **both** pipelines and diff the decoded trainable spans:
1. current: `tokenize_conversation(...)` → keep tokens where `label != -100`.
2. Unsloth: `apply_chat_template` → `train_on_responses_only` → keep tokens where `label != -100`.

They must cover the **same assistant text**. A 1–2 token boundary drift at `<|im_start|>assistant\n` is acceptable (the current code documents the same tolerance, `masking.py:11`); divergence in *which turns* are trained is a blocker.

---

## 5. Tool-calling format compatibility

**Status: compatible — but this is the highest-risk item; verify the rendered string, not just that it runs.**

- The dataset stores tools as OpenAI/JSON-schema function specs and assistant calls as **structured `tool_calls`** (confirmed in the JSONL). Qwen3's chat template natively accepts `tools=` and renders:
  - tool specs into a `<tools>…</tools>` block in the system turn, and
  - assistant calls as `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` XML.
- **This is the same family of rendering the current pipeline produces today** (current trainer also passes structured `tool_calls` + `tools` straight into `apply_chat_template`). So moving to Unsloth's stock Qwen3 template should keep the target format stable — **provided the Qwen3 template version matches**.

**Three concrete gotchas to verify:**

1. **Template drift across versions.** Migrating to Unsloth's tested `transformers==4.56.2` (vs current `5.2.0`) can ship a **different Qwen3 chat-template revision** → different `<tool_call>` whitespace/ordering. The model is trained on whatever you render, so this is self-consistent for training, **but it must match the BFCL eval harness's rendering** or eval scores drop for format reasons alone. → Diff the rendered tool-call string between old and new stacks.
2. **ToolMind schema noise carries through.** 10k ToolMind rows use `parameters.type="dict"` (not `"object"`) and extra tool-item fields (`input_description`, `output_description`, …). These are passed **verbatim** into the template today and will continue to be under Unsloth (same `tools=` kwarg). No regression, but no fix either — the known train/eval mismatch from `exp4_40k_bfcl_audit.md` is **unchanged** by this migration.
3. **BFCL Python-string path.** If you intended the `[func(p=v)]` format (memory `project_bfcl_format_fix`), note the committed `exp4_40k_merged.jsonl` still has **structured** `tool_calls`, so the live training format is `<tool_call>` XML. Migration does not change this — decide explicitly whether to keep XML or pre-render BFCL strings **before** training, and keep that decision identical to the eval harness.

**Verification command (blocking):** pick 5 rows incl. a parallel-call and a multi-turn-with-tool-result row; print `apply_chat_template(..., tokenize=False)` under the Unsloth image and confirm the `<tool_call>` blocks match the eval harness's expected input.

---

## 6. Minimal working training script

`scripts/train_unsloth.py` — self-contained, reuses the repo's reliability callbacks. Keeps r/α/targets/seq identical to `train_common.yaml`.

```python
"""Minimal Unsloth SFT for Qwen3-8B tool-calling.

    python scripts/train_unsloth.py \
        --data data/train/processed/exp4_40k_merged.jsonl \
        --out  outputs/checkpoints/unsloth_exp4

Reproduces the BF16-LoRA recipe on a 4-bit base. Masking = assistant-only via
train_on_responses_only (equivalent to the repo's response_only=True).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

# Unsloth MUST be imported before transformers/trl so its patches apply.
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

MAX_SEQ = 8192
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def load_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="unsloth/Qwen3-8B-unsloth-bnb-4bit")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume", default=None, help="checkpoint dir or None")
    args = ap.parse_args()

    # ---- Model + tokenizer (4-bit base) ----
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=MAX_SEQ,
        dtype=None,            # auto -> bf16 on Blackwell
        load_in_4bit=True,
        full_finetuning=False,
    )

    # ---- LoRA (matches train_common.yaml) ----
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,           # Unsloth fast-path is fastest at 0.0; 0.05 still supported
        bias="none",
        target_modules=TARGET_MODULES,
        use_gradient_checkpointing="unsloth",   # activation savings -> seq 8192 safe
        random_state=42,
        use_rslora=False,
    )

    # ---- Render dataset to text (assistant-only loss applied later) ----
    rows = load_rows(Path(args.data))

    def to_text(row: dict) -> dict:
        text = tokenizer.apply_chat_template(
            row["messages"],
            tools=row.get("tools") or None,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,        # data has no <think> spans
        )
        return {"text": text}

    ds = Dataset.from_list(rows).map(to_text, remove_columns=Dataset.from_list(rows).column_names)
    split = ds.train_test_split(test_size=0.05, seed=1234)
    train_ds, val_ds = split["train"], split["test"]
    if len(val_ds) > 500:                # mirror data.max_val_examples
        val_ds = val_ds.select(range(500))

    # ---- Trainer ----
    cfg = SFTConfig(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True, fp16=False,
        optim="adamw_8bit",              # Unsloth-friendly; was adamw_torch_fused
        logging_steps=10,
        eval_strategy="steps", eval_steps=100,
        save_strategy="steps", save_steps=200, save_total_limit=3,
        max_length=MAX_SEQ,
        dataset_text_field="text",
        packing=False,
        group_by_length=True,
        report_to=["wandb"],
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=cfg,
    )

    # ---- Assistant-only masking (== response_only=True) ----
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # OPTIONAL: attach repo reliability callbacks (framework-agnostic):
    # from toolcall_lm.training.callbacks import CleanLogCallback, StatusCallback
    # trainer.add_callback(CleanLogCallback())

    trainer.train(resume_from_checkpoint=args.resume)

    final = Path(args.out) / "final"
    model.save_pretrained(str(final))       # LoRA adapter
    tokenizer.save_pretrained(str(final))
    print(f"Saved adapter -> {final}")


if __name__ == "__main__":
    main()
```

**Notes / deltas from the current trainer:**
- `optim="adamw_8bit"` replaces `adamw_torch_fused` (Unsloth-recommended; lower optimizer memory). Keep `adamw_torch_fused` only if a 1:1 optimizer comparison is needed.
- `train_on_responses_only` replaces the entire `masking.py` + `DataCollatorForSeq2Seq` + `skip_prepare_dataset` machinery.
- Data augmentation (schema jitter/dropout/thought injection) is **omitted** in the minimal script — port it into `to_text` if you want parity (see §8, "keep").
- No `torch.set_float32_matmul_precision`, no FA4 patch, no TE patch, no bnb config — Unsloth handles precision/attention/quant internally.

---

## 7. `requirements.txt` (Unsloth-aligned)

Pin to Unsloth's **DGX-Spark-tested** versions (from `Dockerfile_DGX_Spark`), which differ from the repo's current `transformers 5.2 / trl 0.26`. **Torch is provided by the NVIDIA PyTorch base image — do NOT pip-install it.** Create `requirements-unsloth.txt`:

```text
# === Unsloth core (install with --no-deps for unsloth/unsloth_zoo) ===
unsloth
unsloth_zoo

# === Pinned to Unsloth DGX-Spark recipe (Dockerfile_DGX_Spark) ===
transformers==4.56.2
trl==0.22.2
bitsandbytes==0.48.0          # aarch64 build; see Dockerfile for the wheel
peft>=0.13.0
accelerate>=0.34.0
datasets>=2.20.0

# triton + xformers are built FROM SOURCE in the Dockerfile (sm_121) — not here.

# === Repo runtime (unchanged) ===
sentencepiece>=0.2.0
protobuf>=4.25.0
pydantic>=2.7.0
pyyaml>=6.0
jsonschema>=4.22.0
python-dotenv>=1.0.1
typer>=0.12.0
rich>=13.7.0
hf_transfer

# === Tracking / eval / serving (unchanged) ===
wandb>=0.17.0
bfcl-eval>=2025.9.0
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
sse-starlette>=2.1.0

# === Tests ===
pytest>=8.2.0
pytest-asyncio>=0.23.0
httpx>=0.27.0
```

> **Version tension to resolve before committing:** the repo's current `Dockerfile` already installs `unsloth` on top of `transformers==5.2.0` / `trl==0.26.1` (a newer, **untested-by-Unsloth** combo). Two options:
> - **(A) Conservative — recommended for first run:** build a dedicated image on `nvcr.io/nvidia/pytorch:25.11-py3` with `transformers==4.56.2 / trl==0.22.2 / bnb==0.48.0` exactly per `Dockerfile_DGX_Spark`. Lowest-risk, matches Unsloth CI.
> - **(B) Aggressive — keep current 5.2/0.26 stack:** try `unsloth` on the existing image. Saves a rebuild and keeps `flash_attention_4` available elsewhere, but is **off Unsloth's tested matrix** — expect to debug template/SFTConfig API drift. Only pursue if (A) is benchmarked first.

---

## 8. Code that can be removed / parked after migration

Assuming the Unsloth path **replaces** the BF16/QLoRA LoRA path (FP8/TE kept as a separate branch):

**Removable from the active SFT path (keep in git history; do not delete blindly):**

| File / block | Why removable under Unsloth |
|---|---|
| `data/masking.py` (`tokenize_conversation`, generation-marker + boundary-diff) | Replaced by `train_on_responses_only` |
| `training/tokenizer_setup.py` → `resolve/install_training_chat_template`, `qwen3_training.jinja` dependency | Unsloth uses stock Qwen3 template; no `{% generation %}` needed |
| `utils/fa4_patch.py` + the `flash_attention_4` block in `trainer.py:164-171` | Unsloth manages attention; FA4 must NOT be forced |
| `utils/te_patch.py` + `apply_te_checkpoint_patch()` call | TE/FP8 incompatible with the Unsloth 4-bit path |
| `DataCollatorForSeq2Seq(pad_to_multiple_of=16)` block (`trainer.py:266-279`) | Pad-to-16 was a TE-FP8 constraint; Unsloth handles padding |
| `training/lora_config.py` → `build_bnb_config` | 4-bit is baked into the `-unsloth-bnb-4bit` model |
| `skip_prepare_dataset=True` + pretokenized `{input_ids,labels}` Dataset path | Unsloth tokenizes the text dataset itself |
| `pad_token=<|endoftext|>` resize-avoidance logic | Unsloth model ships a correct pad token; no manual resize |
| `chat_template_xlam.jinja`, `tokenizer_config_xlam.json` (root-level staging) | Legacy xLAM template artifacts, not on the Unsloth path |

**Keep / port (still needed):**

| Item | Action |
|---|---|
| Reliability stack: `watchdog.py`, `notifier.py`, `status_store.py`, `callbacks.py`, `--resume` logic | **Keep** — callbacks attach to the Unsloth trainer unchanged |
| Data aug: `schema_jitter.py`, `schema_dropout` (in `dataset.py`), `thought_injection.py` | **Port** into the `to_text` map fn for parity |
| Turn-aware truncation (`truncate_to_max_length`) | **Port** if you want >8192 rows salvaged rather than dropped (Unsloth will otherwise truncate) |
| Eval: `eval/bfcl_runner.py`, `scripts/eval_bfcl.py`, `merge_adapter.py` | **Keep** — adapter format identical |
| Config system (`utils/config.py`, YAML `extends`) | **Keep** — wrap the new script in a config if desired |

**Do NOT remove yet:** the entire FP8/TE path (`train_fp8*.yaml`, `te_patch.py`, `accelerate_fp8_te.yaml`). FP8 is a *separate, validated* production recipe (memory `project_fp8_production_recipe`); Unsloth is an *alternative*, not a replacement. Keep both branches until Unsloth is benchmarked and chosen.

---

## 9. Can existing checkpoints be reused?

**Short answer: final adapters → yes for inference/continuation with caveats; mid-run trainer checkpoints → no.**

| Artifact | Reusable on Unsloth 4-bit base? | Reason |
|---|---|---|
| **Final LoRA adapter** (`final/adapter_model.safetensors`) | ⚠️ **Loadable, not numerically identical** | The adapter targets the 7 projections and (per `tokenizer_setup.py`) **no `modules_to_save` / no embedding resize**, so PEFT can attach it to the 4-bit base. **But** it was trained against **BF16** base weights; loading onto a **NF4-quantized** base changes the effective `W + BA` math → expect small accuracy drift. Fine for warm-start; not a drop-in equivalence. |
| **Mid-run `checkpoint-N`** (optimizer + `trainer_state.json`) | ❌ **No** | Optimizer/scheduler state is tied to the `transformers/trl` version and the base-weight layout. Resuming across `transformers 5.2→4.56`, `trl 0.26→0.22`, and BF16→4-bit will mismatch or silently corrupt. Start fresh. |
| **Merged full model** (`merge_adapter.py` output) | ✅ **Yes, as a new base** | A merged BF16 checkpoint can be re-quantized by Unsloth (`load_in_4bit=True` on the local path) and used as the starting base for a fresh Unsloth run. |

**Recommendation:** treat the Unsloth migration as a **fresh training run** (`--resume None`). If you want to preserve prior learning, merge the best BF16 adapter (`merge_adapter.py`) and point Unsloth at that merged model as the base — cleaner than cross-quantization adapter loading. Keep the BF16 adapters for the existing inference/eval path unchanged.

---

## 10. Step-by-step migration guide

**Phase A — Environment (½ day)**
1. Choose version strategy §7: **(A) recommended** — build the dedicated image on `nvcr.io/nvidia/pytorch:25.11-py3` per `Dockerfile_DGX_Spark` (`transformers==4.56.2`, `trl==0.22.2`, `bnb==0.48.0`, triton+xformers from source for sm_121). Reference: <https://github.com/unslothai/notebooks> · <https://build.nvidia.com/spark/unsloth/instructions>.
2. Add `requirements-unsloth.txt` (§7). Build the image; verify: `python -c "import unsloth, torch; print(torch.cuda.get_device_name(0))"` → reports GB10 / sm_121.
3. Smoke-load: `FastLanguageModel.from_pretrained("unsloth/Qwen3-8B-unsloth-bnb-4bit", max_seq_length=8192, load_in_4bit=True)` → confirm download + 4-bit load (~5 GB resident).

**Phase B — Correctness gates (blocking, 1 day)**
4. **Template diff (§4):** render 20 rows through old `tokenize_conversation` vs new `apply_chat_template`+`train_on_responses_only`; assert trainable spans cover the same assistant text (≤2-token boundary tolerance).
5. **Tool-format diff (§5):** for 5 representative rows (parallel call, multi-turn+tool-result, abstain), confirm the rendered `<tool_call>` blocks match the BFCL eval harness's expected input. **If they differ, fix the template/version before training.**

**Phase C — Functional run (1 day)**
6. Add `scripts/train_unsloth.py` (§6). **Overfit gate:** 1 batch, `max_steps=20` — loss must drop toward ~0 (proves masking + format wire up). Mirror the existing overfit-sanity discipline.
7. **VRAM + throughput gate (§2–3):** 20-step run at (a) batch-matched and (b) batch-maxed seq-8192; log peak mem + `samples_per_second`. Record in `docs/research/fp8_benchmark.md`.

**Phase D — Full train + eval (1–2 days)**
8. Full run: 3 epochs on `exp4_40k_merged.jsonl`, `--resume None`. Attach reliability callbacks (watchdog/notifier/status) — they port unchanged.
9. Save adapter; merge via `merge_adapter.py` (note: merging a LoRA trained on a 4-bit base — validate the merge numerically or merge in BF16 by loading the **non-quantized** `Qwen/Qwen3-8B` as the merge base if exporting a clean BF16 model).
10. **BFCL eval** through the existing harness; compare against the current BF16-LoRA and FP8 baselines. Decide Unsloth vs FP8 vs BF16 as the production recipe based on (accuracy, VRAM, wall-clock) — do not retire the FP8 branch until this comparison is in.

**Rollback:** the migration is purely additive (`scripts/train_unsloth.py` + `requirements-unsloth.txt` + new image). The existing `trainer.py` / `train_lora.yaml` / FP8 path stay intact, so reverting is "don't use the new script."

---

## Open questions to resolve before launch

1. **Version strategy (A vs B, §7)** — recommend A (Unsloth-tested 4.56/0.22) for the first run.
2. **Tool-call target format** — XML (`<tool_call>`) as currently rendered, or pre-rendered BFCL `[func(p=v)]` strings? Must match the eval harness either way (§5).
3. **Augmentation parity** — port schema jitter/dropout/thought injection into `to_text`, or run a clean baseline first without them? (Recommend: clean baseline first, then add aug, to isolate Unsloth's effect.)
4. **FP8 vs Unsloth as production** — this migration produces a *candidate*, decided by step 10's eval, not assumed.
```
