# Architectural Upgrades — FSM Decoding, Embedded CoT Schema, Training Schema Dropout

## Overview

This document describes three high-leverage architectural refinements for tool-calling
optimization, implemented in June 2025. Each targets a distinct failure mode in LLM-driven
tool calling: (1) JSON syntax errors during generation, (2) premature argument emission
without reasoning, and (3) schema over-conditioning during training.

---

## 1. Constrained Decoding via Finite State Machine (FSM)

**Files modified:**
- `configs/inference.yaml` — added `use_constrained_decoding: false` toggle
- `src/toolcall_lm/inference/engine.py` — added `_get_constrained_logits_processor()`

**Mechanism:**

When `use_constrained_decoding` is enabled, the inference engine compiles the available
tool schemas into a JSON schema at runtime and uses the `outlines` library to construct
a Finite State Machine (FSM) from that schema. A `RegexLogitsProcessor` wraps the
generation loop, zeroing out logits for any token that would violate the FSM state
transition constraints. This guarantees syntactically valid JSON output with `{"name":
"...", "arguments": {...}}` structure.

The FSM is cached (cached by schema hash + seed) to avoid recompilation on every call.
If `outlines` is not installed or compilation fails, the engine silently falls back to
unconstrained generation.

**Expected failure-mode mitigations:**
- Eliminates malformed JSON (missing braces, unescaped quotes, trailing commas)
- Prevents invalid tool name tokens (enum-constrained via schema)
- Prevents arguments section from being bypassed (required-field enforcement)
- No post-hoc JSON repair needed — generation is valid by construction

---

## 2. Autoregressive Conditioning via `_thought` Schema Injection

**Files modified:**
- `src/toolcall_lm/data/thought_injection.py` — new module (injection utility)
- `src/toolcall_lm/prompt/templates.py` — inject `_thought` on every `render_prompt()` call
- `src/toolcall_lm/prompt/tool_format.py` — updated `_TOOL_BLOCK_PREAMBLE` with instruction
- `src/toolcall_lm/data/schema_jitter.py` — injects `_thought` via `apply_schema_jitter_to_messages()`
- `src/toolcall_lm/data/dataset.py` — injects `_thought` during train-tokenization

**Mechanism:**

A synthetic parameter named `_thought` is injected as the *absolutely first key* in the
`properties` dictionary of every tool schema's `parameters` object. The injected field is:

```json
"_thought": {
  "type": "string",
  "description": "Step-by-step reasoning explaining why this tool is selected and how arguments are derived."
}
```

It is added to the `required` array at index 0. During training, the loss-masked
assistant responses are forced to learn this reasoning-first pattern. At inference, the
tokenizer/chat template includes `_thought` as the first required parameter, directing
the model to emit its chain-of-thought *embedded within the JSON arguments* before any
other parameter.

A system-level instruction also directs this behavior:
> *"For every tool call, you must first populate the '_thought' parameter with your
> analytical reasoning before generating any other argument values."*

**Expected failure-mode mitigations:**
- Forces the model to "think" before committing to arguments, reducing hallucinated or
  inconsistent parameters
- Reduces overconfident wrong tool selections by surfacing reasoning
- CoT embedded in arguments (not free-form) keeps output parsable — no need for
  separate reasoning extraction
- Improves error localizability: if the final output is wrong, the `_thought` field
  reveals *why* the model made its choice

---

## 3. Schema Dropout & Mutation in Data Preprocessing

**Files modified:**
- `src/toolcall_lm/data/dataset.py` — refactored train-val tokenization; added
  `_apply_schema_dropout()` helper and `schema_dropout_prob` parameter
- `src/toolcall_lm/training/trainer.py` — wired `schema_dropout_prob` into
  `build_datasets()` call

**Mechanism:**

During the tokenization loop for **train rows only** (val/test rows are never affected),
a configurable `schema_dropout_prob` (default 0.15) is applied to each sample. When
triggered, the `description` fields of *non-required* parameters are removed from the
tool schema — only required parameters retain their descriptions. This is a deep-copy
mutation; the original schemas are never modified.

The dropout is applied *before* schema jitter (python-signature vs JSON rendering),
so downstream transformations operate on already-dropped schemas. A separate RNG is used
for dropout to ensure independence from the jitter RNG.

**Expected failure-mode mitigations:**
- Prevents the model from over-conditioning on parameter descriptions — forcing it to
  learn argument *names* and *structures* without relying on natural-language hints
- Simulates sparse-schema inference scenarios (where descriptions may be truncated or
  absent in production)
- Encourages the model to learn the actual JSON key names from the training targets,
  not just memorize description-to-argument correlation patterns
- The 85% of samples that retain full descriptions still provide the grounding signal,
  while the 15% that are dropped provide the regularization boost

**Invariant preserved:** Loss masking in `masking.py` is not affected — dropout only
removes dictionary values from tool schemas, not from message content or token boundaries.
