# ToolCallLM — Complete Engineering Handoff & Masterclass

> **Audience:** A new engineer with general ML/LLM knowledge who has never touched this repo.
> **Purpose:** After reading this document, you will understand *what* the project does, *why* every design decision was made, *how* every component fits together mechanically, and *where* to go next.
> **Scope:** This is the single canonical source of truth. It supersedes all scattered notes and replaces the need to grep through the git log to understand the system's history.

---

## Table of Contents

1. [Executive Summary & Mission](#1-executive-summary--mission)
2. [Hardware & Environment Matrix](#2-hardware--environment-matrix)
3. [Repository Map — What Lives Where](#3-repository-map--what-lives-where)
4. [Dataset & Dataloading Masterclass](#4-dataset--dataloading-masterclass)
5. [Architectural Deep Dive — The Secret Sauce](#5-architectural-deep-dive--the-secret-sauce)
6. [The Full Training Pipeline — End to End](#6-the-full-training-pipeline--end-to-end)
7. [Evaluation Strategy & BFCL Results](#7-evaluation-strategy--bfcl-results)
8. [Checkpoint Merging — PEFT Overlay vs Hard Merge](#8-checkpoint-merging--peft-overlay-vs-hard-merge)
9. [Stage 2: DPO Preference Alignment](#9-stage-2-dpo-preference-alignment)
10. [TauBench Evaluation](#10-taubench-evaluation)
11. [Synthetic Data Generation Pipeline](#11-synthetic-data-generation-pipeline)
12. [Training Reliability Stack](#12-training-reliability-stack)
13. [Failure Taxonomy & Debugging Guide](#13-failure-taxonomy--debugging-guide)
14. [Critical Bugs Found & Fixed (The Hall of Shame)](#14-critical-bugs-found--fixed-the-hall-of-shame)
15. [Architectural Upgrades — The Roadmap](#15-architectural-upgrades--the-roadmap)
16. [Future Directions / Roadmap](#16-future-directions--roadmap)
17. [Demo — Live Tool-Calling](#17-demo--live-tool-calling-demo)

---

## 1. Executive Summary & Mission

### What is ToolCallLM?

ToolCallLM is a research-grade fine-tuning pipeline with a singular, competitive goal:

> **Dominate the [Berkeley Function Calling Leaderboard (BFCL) v4](https://gorilla.cs.berkeley.edu/leaderboard.html) in `-FC` mode using a fine-tuned Qwen3-8B model.**

BFCL is the industry-standard benchmark for measuring an LLM's ability to call external tools and APIs correctly. The `-FC` (Function Calling) mode is the strictest evaluation category — it requires the model to produce syntactically and semantically perfect JSON tool calls, not just approximately correct ones.

The base model, `Qwen/Qwen3-8B`, achieves **0% on single-turn BFCL** out of the box. This is not because it lacks intelligence — it's because Qwen3-8B in its default mode produces free-text "thinking mode" output, not the strict `<tool_call>` XML/JSON format that BFCL requires. Fine-tuning teaches the model to *speak the right dialect*.

### The North Star Metric

The target is a model that simultaneously achieves:

| Category | Target | Current Best (Exp 1) |
|---|---|---|
| Single-turn average (8 categories) | **> 90%** | 85.95% |
| Multi-turn average (4 categories) | **> 30%** | 0.25% (catastrophic collapse) |
| Live-simple | **> 85%** | 81.40% |
| Irrelevance (tool refusal) | **> 90%** | 85.83% |

The central tension of this project: **single-turn SFT makes the model forget multi-turn behavior**. Solving this is the defining research challenge.

### The Three-Phase Training Strategy

```
Phase 1 (SFT)  →  Phase 2 (SFT on ToolMind)  →  Phase 3 (DPO Alignment)
  xLAM +              + 10k ToolMind                   contrastive
  ToolACE blend         graph_syn examples               preference
  40k rows              (50k total)                      training
```

- **Phase 1 (Exp 2):** Teach the model the *format* of tool calls AND restore multi-turn continuity via ToolACE trajectories.
- **Phase 1.5 (Exp 3):** Continue training from Exp 2's merged weights, adding ToolMind's complex dependency-chain multi-turn examples.
- **Phase 2 (DPO):** Penalize specific failure modes (hallucinated arguments, missing required params, wrong tool) that SFT cannot address.

---

## 2. Hardware & Environment Matrix

### The Machine: NVIDIA DGX Spark GB10 Blackwell

This is not a standard cloud GPU instance. Understanding the hardware is essential for understanding every performance decision in the codebase.

| Property | Value |
|---|---|
| GPU | NVIDIA GB10 Blackwell |
| Architecture | `sm_121` (Compute Capability 12.1) |
| VRAM | **128 GB unified memory** (CPU + GPU share the same pool) |
| CUDA Version | **13.0** |
| PyTorch Version | `2.12.0+cu130` |
| CPU | ARM64 (Qualcomm Grace) |
| OS | Ubuntu 22.04 LTS |

**Why the architecture matters:**
- **128GB unified memory** means we never hit GPU OOM for an 8B model. A full BF16 Qwen3-8B weights are ~16GB; with optimizer states (~48GB for AdamW), the total is ~64GB. We have headroom for large batch sizes, gradient checkpointing bypass, and running the teacher model for synthetic data generation simultaneously.
- **SM_121** is a bleeding-edge compute capability. FlashAttention 2 (`flash-attn` pip package) was not built for it at project start, which is why the FA4 monkeypatch was necessary.
- **CUDA 13** requires the `cu130` wheel index for PyTorch. Do NOT try to install `cu121` or `cu124` PyTorch wheels.

### The Two Python Environments

There are **two separate venvs** on the machine. This causes confusion if you don't know about it:

| Environment | Purpose | Location | How to activate |
|---|---|---|---|
| **Project venv** | ToolCallLM training, evaluation, synthetic data | `.venv/` inside the repo | `source .venv/bin/activate` |
| **Parent venv** | 72B teacher model (vLLM + AWQ + ninja build tools) | `/home/team-a/.venv` | `source /home/team-a/.venv/bin/activate` |

**The critical rule:** Synthetic data generation scripts (`synthetic_data_gen/`) **must** be run from the parent venv, because the AWQ quantization kernel (`awq_marlin`) and `ninja` build tool that vLLM depends on are installed there. The project venv doesn't have them.

```bash
# Correct: run teacher inference
source /home/team-a/.venv/bin/activate
python synthetic_data_gen/generate_synthetic_multiturn.py ...

# Correct: run training
source .venv/bin/activate
python scripts/train.py --config configs/train_toolmind.yaml
```

### Dependencies & Install

```bash
# Core training stack
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install transformers==4.57.6 trl peft datasets accelerate

# FlashAttention-4 (ONLY on the DGX Spark GB10)
pip install flash-attn-4[cu13] --no-build-isolation

# Evaluation
pip install bfcl-eval

# Optional: W&B tracking
pip install wandb

# Optional: constrained decoding
pip install outlines
```

### Environment Variables (`.env`)

Copy `.env.example` to `.env`. Key variables:

```bash
HF_HOME=/home/team-a/.cache/huggingface    # HF model cache
DATA_DIR=./data                             # training data root
OUTPUT_DIR=./outputs                        # checkpoints and metrics
BASE_MODEL=/home/team-a/Desktop/qwen3      # local Qwen3-8B weights

# Optional: notifications
NOTIFICATIONS_ENABLED=true
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
DISCORD_WEBHOOK=...

# Optional: W&B
WANDB_API_KEY=...
```

**Critical caveat for DPO:** `BASE_MODEL` in `.env` gets applied by `apply_env_overrides()` to `cfg.model.name`. This is correct for SFT (which loads from the base model). For DPO training, both `scripts/build_preference_data.py` and `scripts/train_dpo.py` **snapshot and restore** `cfg.model.name` around this override, because DPO must start from the *merged SFT checkpoint*, not the raw base model. If you edit either script, preserve this pattern.

---

## 3. Repository Map — What Lives Where

```
ToolCallLM/
├── src/toolcall_lm/
│   ├── data/
│   │   ├── schema.py            ← Pydantic schema — every row must pass this
│   │   ├── preprocess.py        ← raw JSONL → unified Example format
│   │   ├── dataset.py           ← HF Dataset build + masking + jitter + dropout
│   │   ├── masking.py           ← response-only labels (the most critical file)
│   │   ├── schema_jitter.py     ← JSON-schema ↔ Python-signature switching
│   │   ├── thought_injection.py ← inserts _thought CoT field into tool schemas
│   │   ├── preference_builder.py← DPO: corrupts examples → chosen/rejected pairs
│   │   └── toolace/             ← TUS/ESD scoring, dedup, contamination split
│   ├── training/
│   │   ├── trainer.py           ← run_training() — the main SFT entry point
│   │   ├── dpo_trainer.py       ← run_dpo_training() — Stage 2 DPO entry point
│   │   ├── tokenizer_setup.py   ← pad token, chat template, embedding resize
│   │   ├── lora_config.py       ← LoRA/DoRA/QLoRA config builder
│   │   ├── build_phase1_dataset.py ← assembles xLAM + ToolACE blend
│   │   ├── callbacks.py         ← CleanLog, OverfitSanity, StatusCallback
│   │   └── watchdog.py          ← stall detection daemon thread
│   ├── utils/
│   │   ├── fa4_patch.py         ← FlashAttention-4 monkeypatch (READ THIS FIRST)
│   │   ├── config.py            ← YAML loader + `extends:` deep-merge
│   │   ├── checkpoint.py        ← merge_and_save_full() — CPU-bound PEFT merge
│   │   ├── notifier.py          ← Discord/Telegram/webhook notifications
│   │   └── status_store.py      ← runtime/status.json writer
│   ├── eval/
│   │   ├── bfcl_runner.py       ← wraps bfcl-eval CLI
│   │   ├── taubench_runner.py   ← TauBench multi-turn eval via vLLM
│   │   ├── failure_analysis.py  ← V1+V2 taxonomy classification
│   │   └── taxonomy.py          ← FailureCategory enum
│   └── inference/
│       └── engine.py            ← InferenceEngine (local inference + FSM decoding)
│
├── scripts/
│   ├── train.py                 ← CLI wrapper → run_training()
│   ├── train_dpo.py             ← CLI wrapper → run_dpo_training()
│   ├── merge_adapter.py         ← CPU merge: base + adapter → full weights
│   ├── build_preference_data.py ← build dpo_pairs.jsonl
│   ├── eval_bfcl.py             ← run BFCL evaluation
│   ├── run_taubench_eval.py     ← run TauBench evaluation
│   ├── smoke_test.py            ← quick generation sanity check
│   └── validate_checkpoint.py  ← verify adapter is loadable
│
├── synthetic_data_gen/          ← MUST run from parent venv
│   ├── generate_synthetic_multiturn.py  ← 72B teacher → clarify/stop_loop/abstain (structured-JSON)
│   ├── generate_synthetic_negatives_72b.py ← 72B teacher → refusal examples
│   └── tool_sampler.py          ← reads real tools from processed dataset
│
├── configs/
│   ├── base.yaml                ← root of inheritance tree
│   ├── train_common.yaml        ← shared LoRA + training schedule
│   ├── train_lora_bf16.yaml     ← BF16 LoRA settings
│   ├── train_toolmind.yaml      ← Exp 3: continues from blended_exp2 checkpoint
│   ├── train_dpo.yaml           ← DPO stage config
│   └── eval_blendedToolMind_exp3_bfcl.yaml ← Exp 3 BFCL eval
│
└── docs/                        ← scattered documentation (this file supersedes it)
```

### The Config Inheritance Tree

Every YAML config uses `extends:` to deep-merge with its parent. Understanding the tree prevents mysterious config surprises:

```
base.yaml                          (seed, paths, model defaults, tokenizer, masking)
  └── train_common.yaml            (LoRA r/alpha, training schedule, eval cadence)
      └── train_lora_bf16.yaml     (BF16 dtype, fused optimizer, batch sizes)
          └── train_blended_exp2.yaml  (blend dataset, schema dropout 15%)
              └── train_toolmind.yaml  (ToolMind 10k, 8192 seq len, lr 5e-5)
          └── train_dpo.yaml           (DPO beta, max_length, 1 epoch)
              └── train_dpo_dry_run.yaml  (20 steps, no save)
```

**Merge rule:** `extends:` does a *recursive dict merge*. Scalar values are replaced by the child. Lists are **replaced entirely** (not appended). This means `report_to: ["wandb"]` in a child replaces the parent's `report_to`, not adds to it.

---

## 4. Dataset & Dataloading Masterclass

### The Three Source Datasets

| Dataset | Source | Size | Character | Format |
|---|---|---|---|---|
| **xLAM-60k** | `Salesforce/xlam-function-calling-60k` | 60k rows | Single-turn. User query → one tool call. Clean, strict JSON. | OpenAI tool_calls |
| **ToolACE** | `Team-ACE/ToolACE` | ~120k rows | Multi-turn. Full trajectories with tool results re-injected. Teaches `tool_result → continuation` behavior. | Complex nested JSON |
| **ToolMind** | `Nanbeige/ToolMind` | 10k selected | Graph-structured dependency chains. The hardest dataset. Multi-step with inter-tool dependencies. Up to 10k tokens per example. | JSON graphs |

### Why These Three Datasets Together?

The key insight (discovered empirically in Exp 1) is that **single-turn and multi-turn capabilities reside in the same representational space**, and training on only one collapses the other:

- **xLAM only (Exp 1):** Single-turn 85.95%, Multi-turn **0.25%**. The model learned `(system + query) → tool_call` perfectly but forgot the `(tool_result → continuation)` pattern that pre-training had given it.
- **ToolACE** explicitly contains `tool_result → assistant_continuation` turns. Adding it restores the continuity supervision signal.
- **ToolMind** strengthens dependency reasoning: "call tool A first, use its output as input to tool B."

### The Unified Training Format

After preprocessing, every row in the training JSONL looks like this:

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
          },
          "required": ["city"]
        }
      }
    }
  ],
  "messages": [
    {"role": "system",    "content": "You are a helpful assistant."},
    {"role": "user",      "content": "Weather in Mumbai please."},
    {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function",
                           "function": {"name": "get_weather",
                                        "arguments": "{\"city\": \"Mumbai\"}"}}]},
    {"role": "tool",      "tool_call_id": "call_0",
                          "content": "{\"temp\": 32, \"unit\": \"celsius\"}"},
    {"role": "assistant", "content": "It's 32°C in Mumbai right now."}
  ]
}
```

The `arguments` field is always a **JSON-encoded string** (not a dict). This is what the Qwen3 chat template expects, and it is validated by `src/toolcall_lm/data/schema.py`.

### Response-Only Masking — The Most Critical Design Decision

**The problem with naive SFT:** If you compute loss over the entire sequence, the model trains on system prompts, user queries, and tool schemas — none of which you want to change. The relevant signal is only in the *assistant's output tokens*.

**The fix:** We use `{% generation %}` / `{% endgeneration %}` markers in the Qwen3 training chat template (loaded from TRL's `qwen3_training.jinja`). These markers instruct the tokenizer's `return_assistant_tokens_mask=True` path to return a binary mask. We then set `labels[~assistant_mask] = -100`, so every non-assistant token position contributes zero loss.

What is trained (contributes to loss):
- `<think>...</think>` blocks (if the model uses them)
- Plain-text assistant replies
- `<tool_call>{"name": "...", "arguments": "..."}` JSON blocks
- Turn terminator `<|im_end|>`

What is masked out (never contributes to loss):
- System prompt content
- User message content
- Tool schema blocks
- Tool result messages

**Why `DataCollatorForSeq2Seq` and not `DataCollatorWithPadding`:** A pre-Exp-1 bug used `DataCollatorWithPadding`. When you give it explicit `labels` with `-100` for mask positions, it silently overwrites those labels during padding — causing the model to train against padded positions. `DataCollatorForSeq2Seq` respects pre-built labels and pads them with `-100`. This was the first critical bug fixed.

### The Catastrophic Forgetting Problem and `group_by_length`

**The `group_by_length=False` decision deserves its own section.** Here is the full story:

When `group_by_length=True` is enabled in TRL/HuggingFace Trainer, the sampler groups examples of similar token length together into batches. The goal is to minimize padding waste and improve throughput.

**Why this is dangerous for our dataset:** Our training file (`train_with_toolmind_10k.jsonl`) is a **heterogeneous blend**:
- xLAM examples: typically **200–800 tokens** (short, single-turn)
- ToolACE examples: typically **1,000–4,000 tokens** (medium-long, multi-turn)
- ToolMind examples: typically **4,000–10,000 tokens** (very long, dependency chains)

With `group_by_length=True`, the sampler would create:
- **Epoch early stages:** batches filled exclusively with 200-token xLAM examples
- **Epoch late stages:** batches filled exclusively with 8,000-token ToolMind examples

This creates **intra-epoch domain shift**: the model sees only xLAM for the first N steps (learning single-turn format perfectly), then abruptly switches to ToolMind (which requires multi-turn context). The effective learning dynamics are as bad as training on separate datasets sequentially — you get the catastrophic forgetting effect within a single epoch.

**The fix:** `group_by_length: false` (set in `configs/base.yaml`). Every batch is a random sample across all lengths and sources. The model sees xLAM, ToolACE, and ToolMind examples interleaved throughout training. This is the correct behavior for a mixed-curriculum dataset.

**The tradeoff:** Each batch will have more padding because examples of different lengths are batched together. On the GB10 with 128GB VRAM, this is acceptable — we use `pad_to_multiple_of=8` in the collator to keep padding overhead small.

### Schema Dropout (15%) — Fighting Over-Conditioning

Another training-time regularization: with probability `schema_dropout_prob=0.15`, the `description` fields of *non-required* tool parameters are removed from the schema before tokenization.

**Why:** The model can learn to "read" a description like "The city to get weather for" and pattern-match it to the argument name. Schema dropout forces the model to learn the *structure* (parameter names, types, required vs optional) rather than memorizing description-to-argument mappings.

**Invariant:** Loss masking is never affected. We only remove dict values from the `tools` array, not from message content or token boundaries.

### Schema Jitter (50%) — Format Robustness

With probability 0.5, tool schemas are rendered in Python function signature format instead of JSON Schema:

```
# JSON Schema format (50% of batches):
{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}

# Python signature format (50% of batches):
def get_weather(city: str) -> dict:
    """Get current weather for a city.
    Args:
        city (str): The city name.
    """
```

This prevents the model from over-fitting to one specific schema representation format, and makes it robust to different ways production users might describe their tools.

---

## 5. Architectural Deep Dive — The Secret Sauce

### 5.1 The Transformers 4.57.6 Attention Registry System

This is the foundational knowledge required to understand the FA4 monkeypatch.

In Transformers **before** version 4.57, each attention variant had its own subclass:
- `Qwen3Attention` (standard)
- `Qwen3FlashAttention2` (FA2)
- `Qwen3SdpaAttention` (SDPA)

In Transformers **4.57.6** (what we use), this was refactored. There is now a **single `Qwen3Attention` class** that dispatches through a global registry:

```python
# Inside Qwen3Attention.forward():
output = ALL_ATTENTION_FUNCTIONS[config._attn_implementation](
    module, query, key, value, attention_mask, ...
)
```

Three registries must be consistent for a new attention backend to work:

```python
# Registry 1: The actual computation
ALL_ATTENTION_FUNCTIONS["flash_attention_4"] = my_attention_func

# Registry 2: Controls what shape the mask takes
ALL_MASK_ATTENTION_FUNCTIONS["flash_attention_4"] = mask_handler

# Registry 3: Package preloading (validates the implementation name)
# called during PreTrainedModel.__init__
fau.lazy_import_flash_attention("flash_attention_4")  # must not raise
```

If any of these three are not wired up before `AutoModelForCausalLM.from_pretrained()`, you get either a `KeyError` on the first forward pass or a `ValueError` during model init.

### 5.2 The FA4 Monkeypatch — Exact Mechanics

**File:** `src/toolcall_lm/utils/fa4_patch.py`

**Why it exists:** The `flash-attn-4[cu13]` package provides CuTe DSL kernels optimized for Blackwell GPUs (SM_121). These kernels provide dramatically better memory efficiency than SDPA's math fallback (which materializes the full `L×L` attention score matrix — 94× slower and 31× more memory at sequence length 4096). HuggingFace's official transformers library does not know about `flash_attention_4` as an implementation name. Our monkeypatch teaches it.

**The three patches applied by `apply_fa4_monkeypatch()`:**

**Patch 1 — Attention Dispatch Registry:**
```python
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
ALL_ATTENTION_FUNCTIONS.register("flash_attention_4", fa4_attention_forward)
```
This is the payload. After this line, any model loaded with `attn_implementation="flash_attention_4"` will route every attention layer through our function.

**Patch 2 — Mask Creation Registry:**
```python
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
fa2_mask_handler = ALL_MASK_ATTENTION_FUNCTIONS["flash_attention_2"]
ALL_MASK_ATTENTION_FUNCTIONS.register("flash_attention_4", fa2_mask_handler)
```
We reuse FA2's mask handler. This is safe because both FA2 and FA4 use the same mask contract: when padding is present, return a `(B, S)` bool tensor (True = real token). When no padding, return `None` (FA4 uses `causal=True` for full-sequence causality).

**Patch 3 — `lazy_import_flash_attention` Bypass:**
```python
_orig_lazy_import = fau.lazy_import_flash_attention

def _patched_lazy_import(implementation: str, force_import: bool = False):
    if implementation != "flash_attention_4":
        return _orig_lazy_import(implementation, force_import)
    # Return stubs — our fa4_attention_forward handles everything directly
    return (stub_fn, stub_fn, fau._pad_input, fau._unpad_input), _noop_process_kwargs

fau.lazy_import_flash_attention = _patched_lazy_import
```
Without this, `PreTrainedModel.__init__` calls `lazy_import_flash_attention("flash_attention_4")` which raises `ValueError: Unknown attention implementation`. The bypass returns harmless stubs because our attention function is already registered in Patch 1.

**Critical ordering constraint:** `apply_fa4_monkeypatch()` **must** be called before `AutoModelForCausalLM.from_pretrained()`. In `trainer.py`, this is enforced:

```python
if cfg.model.get("attn_implementation") == "flash_attention_4":
    from ..utils.fa4_patch import apply_fa4_monkeypatch
    apply_fa4_monkeypatch()  # patches the three registries
    
model = AutoModelForCausalLM.from_pretrained(**model_kwargs)  # safe to load now
```

### 5.3 The FA4 Varlen Path — Stripping Padding to Feed the CuTe Kernel

The core of `fa4_attention_forward` is the **varlen (variable-length) path**, which is taken whenever `attention_mask is not None` (i.e., when the batch contains padding tokens).

The FA4 CuTe kernel's `flash_attn_varlen_func` does not accept padded tensors. It wants:
- `q_unpad: (T, num_heads, head_dim)` — T = total real tokens across all sequences in the batch
- `cu_seqlens_q: (B+1,)` — cumulative sequence lengths array
- `max_seqlen_q: int` — length of the longest sequence in the batch

Here is the unpadding logic step by step:

```python
# Step 1: Compute per-sequence lengths from the boolean mask
# attention_mask: (B, S), True = real, False = padding
seqlens    = attention_mask.sum(-1, dtype=torch.int32)   # (B,) e.g. [512, 1024, 768]
cu_seqlens = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))  # (B+1,) e.g. [0, 512, 1536, 2304]
max_seqlen = int(seqlens.max())  # 1024

# Step 2: Find flat indices of all non-padding positions
indices = attention_mask.flatten().nonzero(as_tuple=False).squeeze(-1)  # (T,)
# T = total real tokens = sum of seqlens

# Step 3: Flatten and select only real positions
# q: (B, S, num_heads, head_dim) → (B*S, num_heads, head_dim) → (T, num_heads, head_dim)
q_unpad = q.reshape(B * S, num_heads, head_dim)[indices]
k_unpad = k.reshape(B * S, num_kv_heads, head_dim)[indices]
v_unpad = v.reshape(B * S, num_kv_heads, head_dim)[indices]

# Step 4: Call the FA4 varlen kernel
out_unpad = flash_attn_varlen_func(q_unpad, k_unpad, v_unpad,
    cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
    max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
    causal=True)  # (T, num_heads, head_dim)

# Step 5: Re-pad: scatter back into a zero-filled buffer
out_buf = query_ref.new_zeros(B * S, num_heads, head_dim)
out_buf[indices] = out_unpad.to(out_buf.dtype)
return out_buf.reshape(B, S, num_heads, head_dim)
```

**Why this matters:** By removing padding tokens before the kernel call, the attention kernel never wastes compute attending from padding positions to real positions or vice versa. For batches with heavy padding (which happen when ToolMind's 8k-token examples are padded to a common length), this is a significant speedup.

**The dtype guard:** PEFT's LoRA layers or gradient checkpointing can silently upcast tensors to float32. The FA4 CuTe kernel on Blackwell requires bfloat16. The code casts before every kernel call:

```python
if query.dtype != torch.bfloat16:
    query = query.to(torch.bfloat16)
    key   = key.to(torch.bfloat16)
    value = value.to(torch.bfloat16)
```

**The `_probe_fa4_api` signature cache:** FA4's CuTe DSL API is still evolving. Optional kwargs like `dropout_p`, `window_size`, and `softmax_scale` may or may not exist in a given build. At patch time, `_probe_fa4_api()` uses `inspect.signature` to record which kwargs each kernel function accepts. `_filter_kwargs()` then silently drops unknown kwargs before every call. This makes the code robust to different FA4 builds without crashing.

### 5.4 The Vocabulary Expansion Problem

**The problem:** Qwen3-8B's base vocabulary has `151,665` tokens. When a training run uses a *dedicated pad token* like `<|ft_pad|>` (the old approach), that token doesn't exist in the vocabulary — the tokenizer adds it, bringing the vocab to `151,666`. But the embedding matrix is `(151,665, 4096)`. The mismatch causes a crash.

**The old fix (and why it's gone):** Previously we called `model.resize_token_embeddings(151666)` and added `embed_tokens` and `lm_head` to `modules_to_save` in LoRA. This worked but cost ~12GB of VRAM because those matrices became trainable.

**The current fix:** We reuse `<|endoftext|>` (which already exists at token ID `151643`) as the pad token. No vocabulary expansion needed. Embeddings stay frozen. VRAM saved.

**The merge_adapter.py exception:** The `scripts/merge_adapter.py` script hard-codes `base_model.resize_token_embeddings(151680)` to a fixed target of 151,680. This accounts for runs that may have been trained with the old `<|ft_pad|>` approach. If you are merging a checkpoint from a new-style run (using `<|endoftext|>`), the vocabulary is already 151,665 and this resize is a no-op (or pads to a multiple of 64, which is fine). If you are merging an old checkpoint, this handles it gracefully.

**The crash pattern to watch for:** If you ever see `RuntimeError: size mismatch for embed_tokens.weight` when loading an adapter onto a base model, it means the adapter was trained with vocabulary size X but you're loading it onto base model size Y. The fix is to call `model.resize_token_embeddings(X)` before `PeftModel.from_pretrained()`.

### 5.5 The LoRA Configuration

```yaml
lora:
  r: 16                    # rank — controls capacity vs VRAM tradeoff
  alpha: 32                # scaling factor (effective LR = alpha/r × lr)
  dropout: 0.05
  bias: none
  task_type: CAUSAL_LM
  target_modules:          # which weight matrices get LoRA adapters
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
```

All seven of these projection matrices are adapted. This is the standard "full LoRA" configuration for Qwen3. Omitting MLP projections (`gate_proj`, `up_proj`, `down_proj`) would reduce VRAM but also reduce the model's ability to learn new knowledge patterns.

**DoRA variant:** `train_dora_bf16.yaml` uses `use_dora: true`. DoRA decomposes the weight update into magnitude and direction components, achieving better parameter efficiency at the same rank. This was explored as an alternative to standard LoRA.

---

## 6. The Full Training Pipeline — End to End

### Step 0: Verify the Environment

```bash
source .venv/bin/activate
python scripts/verify_env.py
```

This checks CUDA availability, memory, bitsandbytes (if QLoRA), and prints a summary.

### Step 1: Download Datasets

```bash
# xLAM (single-turn FC data — the format teacher)
python scripts/download_xlam.py
# → writes to data/xlam/raw/xlam-function-calling-60k.jsonl

# ToolACE (multi-turn continuity data — the retention teacher)
python scripts/download_toolace.py
# → writes to data/toolace/raw/toolace.jsonl
```

ToolMind is pulled from HuggingFace at integration time via `scripts/integrate_toolmind.py`.

### Step 2: Build the Phase 1 Dataset (xLAM + ToolACE Tier-1)

ToolACE needs preprocessing before it can be used. Not all 120k ToolACE examples are equally valuable. We use **Trajectory Utility Score (TUS)** to filter to high-quality examples.

**TUS score** measures:
- Structural depth (number of turns with tool result reinjection)
- Error recovery patterns (tool → error → retry sequences)
- Domain novelty relative to xLAM's coverage

```bash
# Step 2a: Score all ToolACE trajectories
python scripts/analyze_toolace.py \
    --input  data/toolace/raw/toolace.jsonl \
    --output data/toolace/analyzed/toolace_analyzed.jsonl \
    --min-tus 0.30

# Step 2b: Contamination-aware split (prevents BFCL test examples from leaking into train)
python scripts/split_toolace.py \
    --input      data/toolace/analyzed/toolace_analyzed.jsonl \
    --bfcl-data-dir data/bfcl/berkeley-function-call-leaderboard/data \
    --output-dir data/toolace/splits \
    --train-ratio 0.90 --val-ratio 0.05 --test-ratio 0.05 \
    --seed 1234

# Step 2c: Preprocess xLAM
cp data/xlam/raw/xlam-function-calling-60k.jsonl data/train/raw/xlam.jsonl
python scripts/preprocess_data.py --config configs/base.yaml
# → writes data/train/processed/train.jsonl (xLAM only)

# Step 2d: Build blended Phase 1 JSONL (xLAM + ToolACE Tier-1)
python -m toolcall_lm.training.build_phase1_dataset \
    --xlam-processed  data/train/processed/train.jsonl \
    --toolace-train   data/toolace/splits/toolace_train.jsonl
# → overwrites data/train/processed/train.jsonl with the blend
```

### Step 3: Add ToolMind (Exp 3)

Exp 3 continues from the Exp 2 merged checkpoint. ToolMind adds 10k graph-structured multi-turn examples:

```bash
# Integrate ToolMind (reads local JSONL or streams from HuggingFace)
python scripts/integrate_toolmind.py
# → appends to data/train/raw/ or writes train_with_toolmind_10k.jsonl directly

# The train_toolmind.yaml config already points to this file:
# data:
#   train_file: "data/train/processed/train_with_toolmind_10k.jsonl"
```

### Step 4: Smoke Test (< 2 minutes)

Before committing to a full run, always smoke test:

```bash
python scripts/train.py --config configs/train_dry_run.yaml
# 64 examples, 10 steps. Verifies: model loads, LoRA attaches, one step runs, loss is finite.
```

### Step 5: BF16 Dry Run (< 5 minutes)

```bash
python scripts/train.py --config configs/train_lora_dry_run.yaml
# 32 examples, validates the full BF16 LoRA path including checkpoint save.
```

### Step 6: Full Training Run (Exp 3 — ToolMind Integration)

Always run inside tmux to survive SSH disconnects:

```bash
tmux new -s toolcalllm-train
source .venv/bin/activate

# Fill in the model path first — must be the merged Exp 2 model:
# In configs/train_toolmind.yaml:
#   model:
#     name: /home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM/outputs/merged_qwen3_blended_exp2_1

python scripts/train.py --config configs/train_toolmind.yaml --resume auto

# Detach: Ctrl+B then D
```

Key hyperparameters for Exp 3 (from `train_toolmind.yaml`):

```yaml
model:
  name: /path/to/merged_blended_exp2_checkpoint
  attn_implementation: flash_attention_4  # triggers FA4 monkeypatch
tokenizer:
  max_seq_length: 8192          # raised to handle long ToolMind trajectories
train:
  learning_rate: 5.0e-5         # lower than Exp 2 (2e-4) to avoid forgetting
  warmup_ratio: 0.05
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 32  # effective batch = 32
  gradient_checkpointing: true
  torch_compile: false          # disabled due to FA4 custom ops
data:
  schema_dropout_prob: 0.15
```

**Why `learning_rate: 5e-5` instead of `2e-4`?** Exp 3 continues from an already well-trained checkpoint. A high learning rate would overwrite previously learned behaviors (forgetting). Lower LR = finer-grained updates that build on existing knowledge.

**Why `torch_compile: false`?** `torch.compile()` with custom ops (FA4 monkeypatch) requires tracing through the custom kernel, which TorchDynamo doesn't know how to handle. It would either fall back or crash. The fused Adam optimizer (`adamw_torch_fused`) already provides significant speedup.

### Step 7: Monitor Training

```bash
# Tail the training log
tail -f outputs/checkpoints/toolmind_10k_blend_exp3/training.log

# Watch GPU memory
watch -n 5 nvidia-smi

# Telegram status (if bot is running)
/status  → in your Telegram chat
```

### Step 8: Validate and Merge the Checkpoint

```bash
# Validate before merging
python scripts/validate_checkpoint.py \
    --checkpoint outputs/checkpoints/toolmind_10k_blend_exp3/final

# Merge LoRA adapter into base weights (CPU-bound, takes ~10-20 min)
python scripts/merge_adapter.py \
    /home/team-a/Desktop/qwen3 \
    outputs/checkpoints/toolmind_10k_blend_exp3/final \
    outputs/merged_toolmind_exp3
```

---

## 7. Evaluation Strategy & BFCL Results

### The BFCL v4 Benchmark

BFCL evaluates tool-calling ability across 12 categories:

**Single-turn categories (model sees context once, calls one tool):**
- `simple_python` — basic single function call
- `multiple` — choose among multiple tools
- `parallel` — call multiple tools simultaneously
- `parallel_multiple` — multiple parallel calls from multiple choices
- `irrelevance` — recognize that NO tool should be called
- `live_relevance` — live data version of irrelevance
- `live_simple` — live data version of simple
- `live_multiple` — live data version of multiple

**Multi-turn categories (model sees tool results, must continue):**
- `multi_turn_base` — basic multi-turn trajectory
- `multi_turn_miss_func` — handle missing functions gracefully
- `multi_turn_miss_param` — handle missing parameters gracefully
- `multi_turn_long_context` — maintain context over long trajectories

### Running BFCL Evaluation

```bash
# Edit the config to point at your merged model
# configs/eval_blendedToolMind_exp3_bfcl.yaml:
#   model_path: /path/to/merged_model

python scripts/eval_bfcl.py --config configs/eval_blendedToolMind_exp3_bfcl.yaml

# Compare against a baseline
python scripts/compare_runs.py \
    --baseline  outputs/bfcl_metrics_baseline_new/summary.json \
    --candidate outputs/bfcl_metrics_toolmind_exp3_full/summary.json
```

**Critical BFCL config note:** Always use `bfcl_model_name: "Qwen/Qwen3-8B"` (NOT `"Qwen/Qwen3-8B-FC"`). The `-FC` suffix selects the Hermes/OpenAI-style parser inside BFCL, which expects a different output format than the `<tool_call>` XML our model produces. Using `-FC` will deflate scores to near 0% regardless of model quality.

### Experiment Results History

| Experiment | Dataset | Single-Turn Avg | Multi-Turn Avg | Key Insight |
|---|---|---|---|---|
| **EXP-0A (Baseline)** | None (base weights) | 0.00% | 32.00% | Base model has NO single-turn format compliance, HAS multi-turn ability |
| **EXP-1 (xLAM only)** | xLAM 60k | **85.95%** | **0.25%** | Single-turn format mastered; multi-turn **catastrophically forgotten** |
| **EXP-2 (Blended)** | 60% xLAM + 40% ToolACE | Pending | Pending | Testing continuity supervision hypothesis |
| **EXP-3 (ToolMind)** | Exp 2 + 10k ToolMind | Pending | Pending | Extends with dependency-chain data |

**The key lessons from these experiments:**

1. **Lesson 1 — Format vs Capability:** The base model's 0% single-turn is a format mismatch, not ignorance. Qwen3-8B knows how to reason about tools but emits free-text, not `<tool_call>` XML. 800 steps of SFT was sufficient to teach the format.

2. **Lesson 2 — Catastrophic Forgetting is Real and Total:** Multi-turn collapsed from 32% to 0.25% — not partial degradation, near-complete erasure. The model's pre-trained multi-turn continuity behavior occupies the same representational space as single-turn format behavior.

3. **Lesson 3 — eval_loss is Misleading:** EXP-1's `eval_loss = 0.022` (excellent!) while multi-turn = 0.25% (terrible). Never use `load_best_model_at_end: true` with `metric_for_best_model: eval_loss` when you care about multi-turn. The loss only measures single-turn format compliance.

4. **Lesson 4 — The `DataCollatorWithPadding` Silent Bug:** Before Exp 1, `DataCollatorWithPadding` was used. It silently overwrites `-100` label masks, making the model train against padding tokens. The fix (`DataCollatorForSeq2Seq`) was required before any real learning could happen.

---

## 8. Checkpoint Merging — PEFT Overlay vs Hard Merge

### Two Ways to Use a LoRA Checkpoint

**Option A: PEFT Overlay (for quick inference testing)**

Load the base model in memory, then apply the adapter weights on top:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("/path/to/qwen3", torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "/path/to/adapter_final")
```

- **Pro:** Fast to load, easy to swap adapters, no disk duplication
- **Con:** Cannot be served by vLLM (which requires a full merged model), and is slightly slower at inference time because LoRA matrix multiplication happens explicitly

**Option B: Hard CPU Merge (for BFCL evaluation and deployment)**

Mathematically fold the LoRA adapters back into the base weights, producing a single full-precision model:

```python
# scripts/merge_adapter.py (simplified):
base_model = AutoModelForCausalLM.from_pretrained(
    base_path,
    torch_dtype=torch.bfloat16,
    device_map="cpu"   # critical: keep on CPU during merge to avoid GPU OOM
)
base_model.resize_token_embeddings(151680)  # handle vocab expansion if needed

model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload()            # the actual merge operation
model.save_pretrained(output_path)          # writes .safetensors files
```

**Why CPU for merging:** The merged model is ~16GB. If you load the base model on GPU and then merge, you need 16GB for the base + the adapter delta + workspace for the merge computation. On most systems this triggers OOM. On CPU (which uses unified memory on the GB10), the full 128GB is available.

**The merge operation explained:**

LoRA parameterizes a weight update as:
```
W_new = W_base + (B @ A) * (alpha / r)
```
where `A ∈ R^(r×d_in)` and `B ∈ R^(d_out×r)` are the adapter matrices.

`merge_and_unload()` computes this sum for every layer and stores the result as the new `W_base`, then deletes `A` and `B`. The result is a standard dense model that vLLM, ONNX exporters, and any other inference runtime can serve.

**Full merge command:**

```bash
python scripts/merge_adapter.py \
    /home/team-a/Desktop/qwen3 \
    outputs/checkpoints/toolmind_10k_blend_exp3/final \
    outputs/merged_toolmind_exp3_step600
```

---

## 9. Stage 2: DPO Preference Alignment

### What DPO Fixes That SFT Cannot

SFT trains the model to *reproduce* ground-truth tool calls. Its loss is always:
> "Make the correct tokens more likely."

It never says:
> "Make this specific wrong token sequence less likely."

Our error analysis shows recurring failure patterns:
- **Argument hallucination**: inventing parameters the user didn't ask for
- **Missing required arguments**: dropping a required parameter
- **Wrong-tool selection**: calling the wrong function

These are *contrastive* failures — for each prompt there's a right answer and a family of nearby wrong answers. DPO is built for exactly this shape.

### How DPO Works (Intuition)

DPO trains on **pairs**: a correct response `y_chosen` and a wrong response `y_rejected` for the same prompt `x`. It nudges the model so that *relative to a frozen reference copy of itself* (the SFT model before DPO), `y_chosen` gets more probability and `y_rejected` gets less.

The "frozen reference" is what prevents mode collapse: the model can't drift arbitrarily far from where SFT left it.

**The DPO loss:**
```
L = − log σ( β·[log π_θ(y_chosen|x) − log π_ref(y_chosen|x)]
             − β·[log π_θ(y_rejected|x) − log π_ref(y_rejected|x)] )
```

`β = 0.1` (our setting) is the KL leash strength. Higher β = closer to SFT model (safer). If single-turn regresses after DPO, raise β to 0.3.

**Loss starts at ln(2) ≈ 0.6931:** At step 0, the policy IS the reference (LoRA initialized to zero), so both rewards are 0, margin is 0, and `−log σ(0) = ln 2`. If you see exactly 0.6931 at step 0, the wiring is correct.

### Building Preference Pairs

```bash
python scripts/build_preference_data.py \
    --config configs/train_dpo.yaml \
    --input  data/train/processed/train_with_toolmind_10k.jsonl \
    --out    data/train/preference/dpo_pairs.jsonl
```

This scans the SFT training data, finds examples with `tool_calls` in assistant turns, and generates corrupted "rejected" variants using four strategies:

| Strategy | What it does | Targets |
|---|---|---|
| `drop_required_arg` | Removes a required argument | Missing required args |
| `hallucinate_arg` | Adds a non-existent parameter | Argument hallucination |
| `swap_tool` | Replaces function name with another tool's name | Wrong-tool selection |
| `corrupt_value` | Changes a value while preserving type | Wrong argument values |

Output: **9,500 train pairs / 500 val pairs** from 50,457 input rows. ~40k rows are skipped because they have no `tool_calls` turn.

### The Implicit Reference Trick (Memory Optimization)

DPO naively needs **two** model copies: the policy (training) and the reference (frozen). For an 8B model, that's ~32GB. We use a trick:

```python
# ref_model=None + peft_config → TRL uses adapter-disabled mode as reference
trainer = DPOTrainer(
    model=merged_sft_model,  # the 16GB full model
    ref_model=None,          # no second copy!
    peft_config=lora_config, # fresh LoRA adapter
    ...
)
```

When `ref_model=None` is passed with a `peft_config`, TRL computes reference log-probs by **temporarily disabling the LoRA adapter** — the same weights serve as both the policy (with adapter) and the reference (without adapter). Only one 16GB model sits in memory.

### Running DPO

```bash
# Smoke test (20 steps, verify loss starts at 0.6931)
python scripts/train_dpo.py --config configs/train_dpo_dry_run.yaml

# Full run (1 epoch, ~594 steps)
python scripts/train_dpo.py --config configs/train_dpo.yaml

# Merge DPO adapter onto SFT model
python scripts/merge_adapter.py \
    outputs/merged_toolmind_exp3_step600 \
    outputs/checkpoints/dpo_toolmind_exp3/final \
    outputs/merged_dpo_toolmind_exp3

# Evaluate
python scripts/eval_bfcl.py --config configs/eval_dpo_bfcl.yaml
```

### DPO Decision Criteria

**Keep DPO** if: hallucination/irrelevance/live_relevance improves AND single-turn regression is < 2pp.
**Mode collapse** (format breaks, single-turn collapses): raise `beta → 0.3`, lower `lr → 1e-5`, rerun.
**No movement:** revisit corruption mix or generate teacher-based negatives.

### Known DPO Issue: Per-Step Speed

The dry run showed ~3–6 min/step. At 594 steps, a full run would take 20–35 hours. The bottleneck is likely **DPO's dual forward pass over the 151k-token vocabulary on long prompts** (median prompt length ~1,740 tokens including tool schemas). Practical mitigations:

- Subsample to ~3,000 pairs for a first overnight result
- Add a length filter to exclude prompts > 3,000 tokens (drops the longest 10% of examples)
- Use a smaller `max_length: 2048` (risks truncating tool schemas, check carefully)

---

## 10. TauBench Evaluation

TauBench is an agent-level benchmark that tests whether a model can navigate real-world multi-turn workflows involving state changes, API calls, and error recovery. It is harder than BFCL's static categories.

### Architecture

TauBench requires the model to be served via vLLM at a local endpoint. The evaluation framework sends multi-turn conversations and checks whether the model achieves task success states.

```bash
# Step 1: Serve the model (uses vLLM)
python scripts/serve.py --config configs/serve_for_taubench.yaml
# → starts vLLM server at localhost:8000

# Step 2: Run TauBench evaluation
python scripts/run_taubench_eval.py --config configs/eval_taubench.yaml
```

### Known Issues (Exp 3 model scores 0)

The Exp 3 model was evaluated on TauBench and scored **0 — it never calls any tools**. This is NOT a benchmark infrastructure problem; the pipeline was validated with a reference model. The root cause: Exp 3 trained on BFCL-format data (Python AST bracket format: `[get_weather(city="Mumbai")]`) but TauBench presents tool schemas in a different format and expects the model to call tools in its own chat completion format. The model may be confused by the schema presentation difference.

**Two fixes to investigate:**
1. Ensure the vLLM served model uses the correct chat template that matches training format
2. Confirm that `served-model-name` in the TauBench config matches the actual model name vLLM reports (there was a bug where this mismatch caused the evaluator to use the wrong parser)

---

## 11. Synthetic Data Generation Pipeline

### Why Synthetic Data? (exp5 — failure-targeted)

> **Experiment lineage:** exp3 = ToolACE+xLAM+ToolMind SFT. **exp4 = FP8/MXFP8 training trial**
> (MXFP8 **stalled at step 1** on the GB10 — likely TE/Blackwell-unsuited without custom kernels;
> FP8 ran). **exp5 = this synthetic, failure-targeted dataset** continue-trained on the exp4/40k base.

The generator no longer makes generic "error-recovery" data — it targets the **measured** BFCL/TauBench failure modes directly. `generate_synthetic_multiturn.py` has three modes (`--mode`):

| Mode | Family | Targets failure | Shape |
|---|---|---|---|
| `clarify` | ToolMind-Clarify | `INVALID_PARAMETER` (hallucinated args) | user omits/mis-formats required param → assistant asks for the **named** field → user supplies → correct call → `[]` |
| `stop_loop` | ToolMind-StopLoop | `INFINITE_LOOP` | call → error → **different** retry → error → diagnose & stop (no `[]`) |
| `abstain` | ToolMind-Abstain | BFCL `multi_turn_miss_func` | unsupported ask → decline (no fabricated tool) → covered follow-up → call → `[]` |

Served via a **72B teacher** (`/home/team-a/Desktop/qwen2.5-72b-instruct-awq`, AWQ + vLLM). Tools are sampled from the *existing processed training data* — every example uses real schemas, no toy APIs.

**Robustness (why rejects are low):**
- **Structured-JSON decoding** (vLLM `StructuredOutputsParams` / xgrammar, per-example tool-name enum) → invalid JSON and narration-on-a-tool-call-turn are *structurally impossible*. This alone fixed the dominant reject class (was 30–60% `json_parse_failed` → ~0).
- **Script-controlled spec** (`_make_spec`): domain + clarify 50/30/20 sub-type quota + pre-selected omitted param, so the validator can check *behaviour* (clarifying turn names the field, final call fills it).
- **Few-shot exemplar** per mode + behavioural validator + recalibrated **`--judge`** pass (behaviour only — does NOT reject placeholder IDs).
- Output **overwrites** `synthetic_multiturn_<mode>.jsonl` by default (`--append` to accumulate). ⚠️ Writes only at end-of-mode (after judge) — never kill a run mid-mode.

Observed yield: **clarify 92.7% (3984/4300, 0 json_parse_fail)**.

### Running Generation (MUST use parent venv)

```bash
# Activate the parent venv (has vLLM + AWQ + ninja)
source /home/team-a/.venv/bin/activate

# Smoke test the teacher model first (~100s)
python synthetic_data_gen/test_teacher.py

# Validate small first (judge on, eager startup), ONE mode per run:
for M in clarify stop_loop abstain; do
  python synthetic_data_gen/generate_synthetic_multiturn.py \
    --mode $M --num-examples 100 --enforce-eager --judge \
    --dump-rejects runtime/mt_${M}_rejects.jsonl
done

# Scale (drop --enforce-eager; pad --num-examples for the per-mode yield):
python synthetic_data_gen/generate_synthetic_multiturn.py --mode clarify   --num-examples 4300 --judge
python synthetic_data_gen/generate_synthetic_multiturn.py --mode stop_loop  --num-examples 4100 --judge
python synthetic_data_gen/generate_synthetic_multiturn.py --mode abstain    --num-examples 3000 --judge

# Refusal/no-call examples (separate generator, unchanged)
python synthetic_data_gen/generate_synthetic_negatives_72b.py \
    --num-examples 100 --tools-per-example 3 \
    --output data/train/raw/synthetic_negatives.jsonl \
    --model /home/team-a/Desktop/qwen2.5-72b-instruct-awq --seed 42
```

> Speed note: `--judge` ~doubles per-mode time and structured decoding adds per-token
> overhead; for a faster bulk run, judge a ~200-row sample and omit `--judge` from the
> scale run. Keep `--enforce-eager` for unattended runs (dropping it is untested on this box).

### Blending Synthetic Data into the Training File

```bash
# Switch back to project venv
source .venv/bin/activate

# ⚠️ build_synthetic_blend.py preprocesses EVERY *.jsonl in --raw-dir; data/train/raw
# also holds _test_*.jsonl / negatives. Isolate the files you want first.
mkdir -p data/train/raw/mt_exp4
cp data/train/raw/synthetic_multiturn_*.jsonl data/train/raw/mt_exp4/

python scripts/build_synthetic_blend.py \
    --base    data/train/processed/train_with_toolmind_10k_perfectly_filtered.jsonl \
    --raw-dir data/train/raw/mt_exp4 \
    --output  data/train/processed/train_with_synthetic_exp5_50k.jsonl \
    --seed 42
# (the resulting MODEL is exp5; your in-flight chained command names the output exp4_50k — rename for clarity)
```

Then update `configs/train_toolmind.yaml`:
```yaml
data:
  train_file: "data/train/processed/train_with_synthetic_v1.jsonl"
```

And resume training:
```bash
python scripts/train.py --config configs/train_toolmind.yaml --resume auto
```

### What the Self-Correction Examples Look Like

```json
{
  "messages": [
    {"role": "user",      "content": "How many calories for 70kg, age 30?"},
    {"role": "assistant", "tool_calls": [{"id": "call_0", "function": {
        "name": "calculate_calorie_intake",
        "arguments": "{\"weight_kg\": 70, \"age\": \"30\"}"  // ← wrong: age is string
    }}]},
    {"role": "tool",      "content": "Error: age must be an integer", "tool_call_id": "call_0"},
    {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {
        "name": "calculate_calorie_intake",
        "arguments": "{\"weight_kg\": 70, \"age\": 30}"     // ← corrected: age is int
    }}]},
    {"role": "tool",      "content": "{\"calories\": 2100}", "tool_call_id": "call_1"},
    {"role": "assistant", "content": "[]"}  // ← task complete signal
  ]
}
```

---

## 12. Training Reliability Stack

### Session Persistence: tmux

Training runs take 12–24 hours. SSH disconnects kill the process. Always use tmux:

```bash
# Start
tmux new -s toolcalllm-train
# Train inside the session
# Detach: Ctrl+B then D

# Re-attach from any SSH session
tmux attach -t toolcalllm-train
```

### Automatic Checkpoint Resume

The trainer validates checkpoint directories before resuming (checks for `trainer_state.json`, `adapter_config.json`, and weight files). It falls back through corrupt checkpoints rather than starting fresh:

```bash
# Default: resume from latest valid checkpoint
python scripts/train.py --config configs/train_toolmind.yaml

# Force fresh start
python scripts/train.py --config configs/train_toolmind.yaml --resume none

# Resume from specific step
python scripts/train.py --config configs/train_toolmind.yaml \
    --resume outputs/checkpoints/toolmind_10k_blend_exp3/checkpoint-3000
```

### Training Watchdog

A background daemon thread monitors for training stalls (hung dataloaders, CUDA deadlocks, NaN loss spirals). Enable in config:

```yaml
watchdog:
  enabled: true
  stall_timeout_minutes: 30
  fail_on_stall: true
  poll_interval_seconds: 60
  grace_period_seconds: 120
```

Two-phase shutdown: graceful stop attempt first, then `os._exit(1)` if the process is truly frozen.

### Telegram Status Bot

A standalone bot that reads `runtime/status.json` and answers queries:

```bash
# Start (runs forever, survives training restarts)
tmux new -s statusbot
export TELEGRAM_BOT_TOKEN="..."
export TELEGRAM_CHAT_ID="..."
python scripts/status_bot.py
```

Commands: `/status`, `/health`, `/ping`. The bot is completely decoupled from training — it only reads a JSON file.

---

## 13. Failure Taxonomy & Debugging Guide

The failure analysis system classifies model errors into a two-level taxonomy (V1 backwards-compatible, V2 fine-grained):

| V2 Category | What it means | Common cause |
|---|---|---|
| `malformed_json` | JSON blob found but `json.loads` fails | EOS cutoff mid-token, truncation |
| `partial_json` | JSON is truncated (parse error in last 30%) | `max_tokens` limit too low |
| `no_tool_call` | No JSON-shaped blob at all | Model in free-text mode |
| `wrong_tool` | Called a real tool but the wrong one | Poor tool selection |
| `tool_hallucination` | Called a tool not in the available list | Hallucination |
| `argument_drift` | Provided parameters not in the schema | Hallucination |
| `missing_arguments` | Omitted a required parameter | Incomplete call |
| `type_mismatch` | Argument value has wrong type | Type coercion issue |
| `format_drift` | Wrong output wrapper format | Template mismatch |

```bash
# Run failure analysis on evaluation results
python scripts/failure_analysis.py \
    --results-dir outputs/bfcl_results_toolmind_exp3_full/Qwen_Qwen3-8B \
    --output outputs/bfcl_metrics_toolmind_exp3_full/failure_analysis.json
```

---

## 14. Critical Bugs Found & Fixed (The Hall of Shame)

These are the bugs that cost GPU time before they were caught. Know them to avoid repeating them.

### Bug 1: `DataCollatorWithPadding` Overwrites Labels (pre-Exp 1)

**Symptom:** Model trained for hundreds of steps with no improvement in tool-call format compliance.
**Root cause:** `DataCollatorWithPadding` padded labels using `pad_token_id` instead of `-100`, causing the model to compute loss against padding positions. The gradient signal was almost entirely noise.
**Fix:** Switched to `DataCollatorForSeq2Seq(label_pad_token_id=-100)`.
**Impact:** All downstream experiments depend on this fix being correct.

### Bug 2: Naive Token Truncation Corrupts Tool Calls (pre-Exp 1)

**Symptom:** Some training examples contained malformed JSON mid-`<tool_call>` blocks.
**Root cause:** `input_ids[:max_seq_length]` could slice a sequence at any position, including inside a JSON string. The truncated JSON became a positive training target.
**Fix:** `drop_overlong=True` in config. Examples longer than `max_seq_length` are dropped entirely, not truncated.
**Note:** This is why long ToolMind trajectories are sometimes excluded from training — they're dropped rather than corrupted.

### Bug 3: `dict(messages)` Silent Data Corruption (pre-Exp 2)

**Symptom:** Schema jitter was not being applied at the expected 50% rate. Verification showed fewer jittered examples than expected in `blended.jsonl`.
**Root cause:** `apply_schema_jitter_to_messages(dict(messages), ...)` — calling `dict()` on a `list[dict]` in Python does NOT copy the list. It treats each dict element as a `(key, value)` pair and builds a new dict from the first key-value of each element, silently corrupting the messages structure.
**Fix:** Removed `dict()` wrapper, passed `messages` directly.
**Impact:** Had this not been caught, ~50% of Exp 2 training rows would have had corrupted message structures.

### Bug 4: `bfcl_model_name: "Qwen3-8B-FC"` Routes to Wrong Handler (pre-Exp 1 eval)

**Symptom:** BFCL evaluation returned ~0% on single-turn categories even after successful training.
**Root cause:** The `-FC` suffix in BFCL's model name routing selects the Hermes/OpenAI-style parser, which expects JSON in a specific format. Our model produces `<tool_call>` XML. Every prediction failed parsing.
**Fix:** Always use `bfcl_model_name: "Qwen/Qwen3-8B"`.

### Bug 5: Pad Token Aliasing EOS Suppresses Turn Terminators (pre-Exp 1)

**Symptom:** Models would sometimes fail to terminate turns cleanly.
**Root cause:** `tokenizer.pad_token = tokenizer.eos_token` caused the collator to mask `<|im_end|>` tokens (which share the same ID as EOS) as padding, removing them from the loss. The model never received gradient signal to learn when to stop generating.
**Fix:** Use `<|endoftext|>` as pad token (separate ID from EOS). No vocabulary resize needed.

### Bug 6: FA4 Varlen Path Called Dense Kernel (post-FA4 integration)

**Symptom:** `RuntimeError` on batches with padding — kernel received `(T, heads, D)` shaped tensors but expected `cu_seqlens` argument.
**Root cause:** The initial `_fa4_varlen` function accidentally called `flash_attn_func` (the dense kernel) instead of `flash_attn_varlen_func` (the varlen kernel).
**Fix:** Corrected import and call in `_fa4_varlen` to use `_FA4_VARLEN_FUNC`.

### Bug 7: `BASE_MODEL` Env Override Clobbered DPO Model Path

**Symptom:** `HFValidationError: Repo id must be in the form 'repo_name'` when running `train_dpo.py`.
**Root cause:** `.env` contains `BASE_MODEL=/path/to/qwen3`. `apply_env_overrides()` maps `BASE_MODEL → cfg.model.name`. For DPO, `model.name` should point to the *merged SFT checkpoint*, not the base model. The env override clobbered it.
**Fix:** Both DPO scripts now snapshot `cfg.model.name` before `apply_env_overrides()` and restore it after.

---

## 15. Architectural Upgrades — The Roadmap

This section documents where the architecture can evolve next. Each item is ranked by expected impact and implementation difficulty.

### 15.1 Native FA4 Integration (High Impact, Wait for HF Update)

**Current state:** We monkeypatch three HuggingFace registries to inject FA4.
**When to upgrade:** When `transformers` officially supports `attn_implementation="flash_attention_4"` (likely in 4.60+).
**What to change:**
1. Delete `src/toolcall_lm/utils/fa4_patch.py`
2. Remove the monkeypatch call in `trainer.py`
3. Verify the native registration uses the same tensor contract (B, H, S, D) → (B, S, H, D)
4. The `_probe_fa4_api` / `_filter_kwargs` pattern should be contributed upstream as a bug report
**Risk:** Native integration may use a different attention function signature. Test with a dry run and compare loss curves.

### 15.2 Multi-Node Scaling (High Impact, High Effort)

**Current state:** Single-GPU training (one GB10 Spark with 128GB unified memory).
**When to scale:** When the ToolMind + Synthetic dataset exceeds ~100k rows or when training a larger base model (32B or 72B).
**What to change:**
1. Replace `device_map={"": 0}` in `trainer.py` with `device_map="auto"` + `DeepSpeed ZeRO-3`
2. Add `accelerate` config for multi-node: `accelerate config` → `deepspeed_zero3`
3. Add `NCCL_TIMEOUT=1800` to environment (prevent multi-GPU sync hangs)
4. Adjust effective batch size: with N GPUs, reduce `gradient_accumulation_steps` by N
**Note:** The FA4 monkeypatch must be called on every process in the DDP group, before `from_pretrained`. Test with 2 GPUs before scaling to 8.

### 15.3 Flash Attention 4 Sliding Window for ToolMind Long Contexts

**Current state:** Full attention is used for all layers. Qwen3 has alternating layers of full attention and sliding-window attention (window=4096). The FA4 patch handles both via `window_size` parameter.
**Optimization:** For ToolMind examples at 8192 tokens, sliding-window layers only attend within 4096 tokens. If FA4's `window_size` parameter is accepted by the installed build (it's in `_FA4_VARLEN_ACCEPTED`), this halves the compute for those layers.
**Verification:** Check `fa4_patch.py` logs at startup for `[FA4] flash_attn_varlen_func accepted params`. If `window_size` is present, it's already being used. If not, the kernel was built without it.

### 15.4 Trajectory-Level BFCL Selection (Medium Impact, Medium Effort)

**Current state:** `load_best_model_at_end: false` because `eval_loss` does not correlate with multi-turn BFCL.
**Better approach:** Run `run_phase1_bfcl_eval.py` against every saved checkpoint and select the one with the best *combined* BFCL score (α × single-turn + β × multi-turn). This is the actual optimization objective.
**What to build:** A `BFCLCheckpointCallback` that launches the vLLM inference endpoint and runs BFCL evaluation every N steps. Store the composite score in `trainer_state.json` and use `metric_for_best_model: "bfcl_composite"`.
**Cost:** Each BFCL run takes ~30 minutes. Run every 500 steps = 1 evaluation per 4 hours of training.

### 15.5 Active Learning Loop with 72B Teacher (Medium Impact, Low Effort)

**Current state:** The 72B teacher generates synthetic examples once, they are blended into the training set.
**Better approach:** After each training run, analyze BFCL failure taxonomy (`failure_analysis.py`). The dominant failure category (e.g., `missing_arguments: 40%`) tells you what synthetic data to generate next. The `failure_driven_sampling.py` module (already implemented in `src/toolcall_lm/data/`) provides the recommendation logic.
**Workflow:**
```
Train → BFCL Eval → Failure Analysis → failure_driven_sampling.py → generate targeted examples → Train again
```

### 15.6 DPO with Teacher-Generated Negatives (High Impact, Medium Effort)

**Current state:** DPO "rejected" examples are programmatically corrupted (drop an arg, swap a tool name, etc.). These are plausible but synthetic.
**Better approach:** Use the 72B teacher to generate *semantically plausible but wrong* tool calls for each prompt. A human might not spot the error immediately, but it's wrong. Teacher-generated negatives are harder for the model to distinguish, making DPO training more effective.
**Implementation:** Add a `--rejected-source teacher` mode to `build_preference_data.py` that queries the teacher model via vLLM.

### 15.7 Constrained Decoding via FSM at Inference Time (Low Effort, High Reliability Gain)

**Current state:** `use_constrained_decoding: false` in `configs/inference.yaml`. The FSM implementation exists in `src/toolcall_lm/inference/engine.py` using the `outlines` library.
**When to enable:** For production deployments where malformed JSON is unacceptable. Not for BFCL benchmarking (it would artificially inflate scores by masking the model's real format compliance).
**Caveat:** The `outlines` library compiles the FSM at runtime from the tool schemas. Compilation takes ~200ms per unique schema set. Cache the compiled FSM by schema hash to avoid recompilation on each request.

### 15.8 Context Scaling Beyond 8192 Tokens (Low Priority, High Effort)

**Current state:** `max_seq_length: 8192` handles the vast majority of ToolMind examples. A small fraction of very long dependency chains (4+ tools with large schemas) exceed this.
**When to scale:** If TauBench or production use cases require >8k context.
**What to add:** [Ring Attention](https://arxiv.org/abs/2310.01889) or [Flash Attention with chunked attention](https://arxiv.org/abs/2402.05672) for sequences > 8192. Requires multi-GPU (ring attention distributes the sequence across GPUs). Single-GPU on the GB10 is limited to ~8k tokens with batch size 1 at full precision.

---

## Quick Reference: Essential Commands

```bash
# Environment setup
source .venv/bin/activate
python scripts/verify_env.py

# Smoke test (2 min)
python scripts/train.py --config configs/train_dry_run.yaml

# Full training — Exp 3 ToolMind
tmux new -s train
python scripts/train.py --config configs/train_toolmind.yaml --resume auto

# Merge checkpoint
python scripts/merge_adapter.py \
    /home/team-a/Desktop/qwen3 \
    outputs/checkpoints/toolmind_10k_blend_exp3/final \
    outputs/merged_toolmind_exp3

# BFCL evaluation
python scripts/eval_bfcl.py --config configs/eval_blendedToolMind_exp3_bfcl.yaml

# Build DPO preference data
python scripts/build_preference_data.py \
    --config configs/train_dpo.yaml \
    --input  data/train/processed/train_with_toolmind_10k.jsonl \
    --out    data/train/preference/dpo_pairs.jsonl

# DPO smoke test
python scripts/train_dpo.py --config configs/train_dpo_dry_run.yaml

# Generate synthetic data (MUST be in parent venv)
source /home/team-a/.venv/bin/activate
python synthetic_data_gen/generate_synthetic_multiturn.py \
    --num-examples 200 --seed 42 \
    --processed-data data/train/processed/train_with_toolmind_10k.jsonl \
    --output data/train/raw/synthetic_multiturn.jsonl \
    --model /home/team-a/Desktop/qwen2.5-72b-instruct-awq

# Compare two BFCL runs
python scripts/compare_runs.py \
    --baseline  outputs/bfcl_metrics_baseline_new/summary.json \
    --candidate outputs/bfcl_metrics_toolmind_exp3_full/summary.json
```

---

## 16. Future Directions / Roadmap

Ordered by current priority. The through-line: close the **multi-turn / agentic** gap
(single-turn AST is already ~95%; BFCL multi-turn 16.6%, TauBench 1/115).

1. **exp5 — SFT on the failure-targeted synthetic blend.** Continue-train from the exp4/40k
   merged base on `clarify + stop_loop` (abstain optional). Re-eval BFCL multi-turn **per-subset**
   (`miss_param`, `miss_func`) with an AST regression guard. This is the immediate next model.
2. **DPO (preference alignment).** Builder/trainer/configs exist and are smoke-validated; full run
   blocked on per-step speed (~3–6 min/step → subsample ~3k pairs, cap `max_length`). **Rebuild pairs
   from the exp5 merged checkpoint** (DPO sharpens the *current* policy's real mistakes) and **add a
   `narrate_instead_of_act` corruption strategy** — current pairs are arg/tool corruption only, which
   the model already discriminates well (large logp margin → low headroom). Pre-flight with a
   preference-accuracy probe (no training) + a ≤300-step run gated on MT↑ AND single-turn AST not↓.
3. **GRPO (spike, then compare vs DPO).** Reward *actual rollout success* (did it complete the
   BFCL/TauBench task) rather than contrastive prose — better matched to "narrate-instead-of-act"
   and stateful multi-turn. Unbuilt; spike after DPO. Decide final recipe: SFT-only vs SFT→DPO vs SFT→GRPO.
4. **Better quantisation.** (a) *Training (exp4 territory)*: finish the FP8/Transformer-Engine
   benchmark (bf16 vs FP8 `samples/s`), validate DoRA+FP8. **MXFP8 was already tried in exp4 and
   stalled at the first step** on the GB10 — revisit only with custom TE kernels or if a newer
   TE/vLLM build fixes Blackwell MXFP8; do not assume it's a quick win. (b) *Serving*: compare AWQ vs
   GPTQ vs (if it ever works) MXFP8 vs bf16 for our model — tok/s + accuracy delta on BFCL.
5. **Smaller-model benchmarking.** Same data/recipe on smaller bases (Qwen3-4B/1.7B, Llama-3.2-3B) →
   accuracy-vs-size curve; find the smallest model that holds tool-calling quality (cost/deploy story).
6. **Tool-sampling bias toward stateful/multi-step APIs.** ToolMind tools are flatter than TauBench's
   stateful tasks — likely limits transfer. Bias the sampler toward multi-step/stateful schemas if
   exp5's TauBench lift is weak. (Known limitation.)
7. **Hardgen / active loop.** Mine exp5's own failures → target the teacher at those categories;
   harder cases (nested JSON, multi-tool, ambiguous args, long context); dedup + difficulty filtering.
8. **Hygiene.** Commit the synthetic generator (reverted twice from the working tree); end-to-end
   repro script (gen → blend → train → eval as one command).

---

## 17. Demo — Live Tool-Calling (`demo/`)

A scoped, **recorded** demo for the mid-term presentation. Plays to the model's strength
(single/parallel tool calls, BFCL 92–96%) and avoids long agent loops (its weak regime, MT 16.6%).

**Files (`demo/`):**
- `serve_demo.sh` — serves `outputs/merged_toolmind_exp3_final` via vLLM with the proven
  `--enable-auto-tool-choice --tool-call-parser hermes` flags (same as `taubench_runner.py`).
- `tools.py` — **10 tools** as OpenAI schemas + `dispatch()`. **Real where it counts, with a
  network-failure fallback on every tool → the demo can't break live:**
  - *Generic:* `get_weather` (Open-Meteo, real/keyless), `convert_currency` (frankfurter.app,
    real/keyless), `web_search` (**real via Tavily** when `TAVILY_API_KEY` is in `.env`, else canned),
    `create_file` (real local file), `send_email`/`get_calendar` (deterministic stubs).
  - *Otsuka sales set (new):* `search_products`, `get_product_info`, `create_quote` (line items +
    discount + 10% tax, off a 12-SKU generic IT `_CATALOG`), and `schedule_meeting` (**real Google
    Calendar** via `gcal.py`, falls back to a `(simulated)` confirmation if creds/token/network fail).
- `gcal.py` (new) — isolated Google Calendar OAuth + `events().insert`; returns `(ok, message)` and
  never raises into `tools.py` (lazy-imported). Needs `demo/credentials.json` (Desktop OAuth client)
  → first call writes `demo/token.json` (both git-ignored).
- `app.py` — Gradio chat (`openai` client → local server). **Now behaves like a normal chatbot:**
  natural-language answers, with each turn's tool calls tucked into one collapsible
  "🛠️ N tool call(s)" panel below the reply (Gradio `metadata` accordion). Includes an `ast`-based
  **XLAM fallback** (`_parse_xlam`) that parses `[func(args)]` output the hermes parser misses, so
  tools still execute even when the model emits XLAM format. System prompt injects today's date so
  relative dates ("next Saturday") resolve to concrete `YYYY-MM-DD`. Needs `gradio`.
- `demo_script.md` — curated prompts (weather hero shot + chained sales hero shot:
  `search_products → create_quote → schedule_meeting`), real-tool key setup, talking points, checklist.

**Run (needs GPU free — busy during exp5 gen):**
```bash
.venv/bin/pip install gradio google-api-python-client google-auth-httplib2 google-auth-oauthlib  # one-time
./demo/serve_demo.sh                    # exp3 on :8765
.venv/bin/python demo/app.py            # UI on :7860
```

**Real-tool keys:** `TAVILY_API_KEY` in `.env` (web_search) and a Google OAuth client at
`demo/credentials.json` + pre-warmed `token.json` (calendar) — full setup in `demo/demo_script.md`.
Both degrade gracefully to canned/simulated output if absent. Greedy decoding (temp 0) keeps it
rehearsable. **Still unverified end-to-end against the live model** (server was down) — confirm the
chained sales prompt once the GPU is free, then **record**.

---

## Appendix: Tensor Contract Quick Reference

When modifying `fa4_patch.py` or adding new attention backends, this is the tensor layout convention:

| Stage | Tensor | Shape | Notes |
|---|---|---|---|
| After `q_proj/k_proj/v_proj` | raw | `(B, S, hidden)` | Pre-split |
| After head split | q, k, v | `(B, num_heads, S, head_dim)` | Input to `fa4_attention_forward` |
| After transpose in FA4 | q, k, v | `(B, S, num_heads, head_dim)` | FA4 kernel expects S before heads |
| After unpadding | q_unpad, k_unpad | `(T, num_heads, head_dim)` | T = total real tokens across batch |
| FA4 kernel output | out_unpad | `(T, num_heads, head_dim)` | |
| After re-padding | attn_output | `(B, S, num_heads, head_dim)` | Returned to `Qwen3Attention.forward` |
| After reshape in Qwen3Attention | output | `(B, S, hidden)` | `reshape(*input_shape, -1)` |

**RoPE and QK-Norm are applied BEFORE entering `fa4_attention_forward`.** Never apply them inside the FA4 function — they are already baked into the query and key tensors.

---

*Document synthesized from: `src/toolcall_lm/utils/fa4_patch.py`, `src/toolcall_lm/training/trainer.py`, `src/toolcall_lm/training/tokenizer_setup.py`, `scripts/merge_adapter.py`, `configs/train_toolmind.yaml`, `configs/base.yaml`, `docs/ARCHITECTURE.md`, `docs/DATA_FORMAT.md`, `docs/DATASET_BLENDING.md`, `docs/ARCHITECTURAL_UPGRADES.md`, `docs/EXPERIMENT_RESULTS.md`, `docs/EXPERIMENTS.md`, `docs/MASKING.md`, `docs/SYNTHETIC_DATA.md`, `docs/dpo_guide.md`, `docs/ROADMAP-tool-caller-strategy.md`, `docs/TRAINING_RELIABILITY.md`, `docs/FAILURE_TAXONOMY.md`, `docs/weekly_summary_may28_jun5.md`, and git commit history.*

*Last updated: 2026-06-11*
