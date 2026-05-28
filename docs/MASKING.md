# Response-only masking (Qwen3 SFT)

## Root cause (previous pipeline)

Training used TRL `SFTTrainer` on a `text` column with **full-sequence causal loss**. Gradients flowed through system prompts, user turns, inlined tool schemas, and tool results. For long retrieval or tool context, non-assistant tokens dominated the loss.

Separately, `pad_token` was set to `eos_token`. TRL/HF collators set `labels` to `-100` wherever `input_ids == pad_token_id`. When pad aliases eos, **turn-ending `` tokens can be excluded from loss**, which interacts badly with EOS bailout and truncated JSON.

## Strategy

1. **Training chat template** with HuggingFace `{% generation %}` / `{% endgeneration %}` around assistant output (TRL `qwen3_training.jinja` when the base template lacks markers).
2. **`return_assistant_tokens_mask=True`** when tokenizing (authoritative mask).
3. **Explicit `labels`** with `-100` outside assistant spans, pretokenized in `dataset.py`.
4. **Dedicated pad token** `<|endoftext|>` (reused existing token to prevent aliasing eos).
5. **LoRA training** targets standard attention/MLP projections. Embeddings remain entirely frozen.
6. **`SFTTrainer`** with `dataset_kwargs.skip_prepare_dataset=True` so TRL does not re-tokenize or overwrite labels.

### What is trained

Inside each assistant turn (generation block):

- Thinking block (if present)
- Plain-text replies, refusals, clarifications
- `<tool_call>...</tool_call>` JSON
- Turn terminator ``

### What is not trained

- System / user headers and content
- Inlined tool schema blocks
- Tool result messages (`<tool_response>` wrapped as user-side context)

## Verification

- `tests/test_masking.py` — property tests on representative conversations
- `scripts/investigate_qwen3_masking.py` — token-level span audit (run with `PYTHONUTF8=1`)

Boundary-diff masking (prefix with `add_generation_prompt=True`) is implemented as a **reference** in `build_boundary_assistant_mask`. It can disagree with generation markers by 1-2 tokens at `<|im_start|>assistant` headers; **generation markers win**.

## Implications for prior runs

Checkpoints trained with full-sequence loss optimized conversation mimicry under context, not isolated assistant behavior. Comparisons to new runs are only meaningful after retraining with response-only masking.

Pad/eos aliasing may have suppressed loss on `` during training; expect better turn termination after the fix.

## Edge cases

- **Thinking models**: empty thinking block tokens inside generation are still trained.
- **Multi-tool results**: batched `<tool_response>` blocks remain masked.
- **Template drift**: if Qwen updates the base template, confirm TRL training template still matches or ship a pinned template path in config.
- **Truncation**: overlong examples are dropped, not truncated (`drop_overlong: true`).
