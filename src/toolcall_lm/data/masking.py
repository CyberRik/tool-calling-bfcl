"""Explicit label construction for response-only SFT.

Primary method: `apply_chat_template(return_assistant_tokens_mask=True)` using
the {% generation %} / {% endgeneration %} markers in TRL's Qwen3 training
template. Requires transformers >= 4.46.

Fallback method: prefix-diff (boundary masking). For each assistant turn,
tokenize the prefix up to that turn with add_generation_prompt=True, then
tokenize through the end of that turn. The difference gives the assistant
tokens. This method agrees with the generation markers within 1-2 tokens at
<|im_start|>assistant headers; generation markers win when both are available.

Public API
----------
tokenize_conversation(messages, tokenizer, ...) -> dict
    Main entry point. Returns input_ids, attention_mask, labels, assistant_mask.
    labels[i] == -100  <=>  token i is non-assistant (masked from loss).

build_generation_assistant_mask(messages, tokenizer, ...) -> list[int]
    0/1 mask via generation markers. Raises if not supported.

build_boundary_assistant_mask(messages, tokenizer, ...) -> list[int]
    0/1 mask via prefix-diff. Always available as fallback.

labels_from_mask(input_ids, mask) -> list[int]
    Convert a 0/1 mask to labels (-100 for 0 positions).
"""

from __future__ import annotations

from typing import Any

from ..utils.logging import get_logger

log = get_logger(__name__)


def tokenize_conversation(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
    max_seq_length: int | None = None,
) -> dict[str, list[int]]:
    """Tokenize a conversation and return explicit response-only labels.

    Args:
        messages: raw list of {role, content, tool_calls?, ...} dicts.
        tokenizer: a HF tokenizer, ideally with a training template installed.
        tools: tool spec list (OpenAI shape). May be None.
        chat_template: Jinja2 template string to use; None uses the tokenizer's
            current chat_template.
        max_seq_length: if set, truncate (log a warning) rather than crash.
            Callers that need exact lengths should filter before calling.

    Returns:
        dict with keys:
            input_ids     : list[int], length N
            attention_mask: list[int], length N  (all 1s pre-padding)
            labels        : list[int], length N  (-100 for non-assistant tokens)
            assistant_mask: list[int], length N  (0/1 per token)
    """
    # --- Primary path: generation markers ---
    try:
        result = _tokenize_with_generation_mask(
            messages, tokenizer, tools=tools, chat_template=chat_template
        )
    except (TypeError, KeyError, Exception) as e:
        # Fallback: boundary-diff
        log.debug(
            "Generation-marker tokenization failed (%s); using boundary-diff fallback", e
        )
        result = _tokenize_with_boundary_mask(
            messages, tokenizer, tools=tools, chat_template=chat_template
        )

    input_ids: list[int] = result["input_ids"]
    assistant_mask: list[int] = result["assistant_mask"]
    attention_mask: list[int] = result.get("attention_mask") or [1] * len(input_ids)
    labels: list[int] = labels_from_mask(input_ids, assistant_mask)

    if max_seq_length is not None and len(input_ids) > max_seq_length:
        log.warning(
            "Truncating conversation from %d to %d tokens", len(input_ids), max_seq_length
        )
        input_ids = input_ids[:max_seq_length]
        attention_mask = attention_mask[:max_seq_length]
        labels = labels[:max_seq_length]
        assistant_mask = assistant_mask[:max_seq_length]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "assistant_mask": assistant_mask,
    }


def build_generation_assistant_mask(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> list[int]:
    """Return a 0/1 per-token mask using {% generation %} markers.

    Raises TypeError/KeyError if the template lacks markers or transformers
    does not support return_assistant_tokens_mask (requires >= 4.46).
    """
    result = _tokenize_with_generation_mask(
        messages, tokenizer, tools=tools, chat_template=chat_template
    )
    return result["assistant_mask"]


def build_boundary_assistant_mask(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> list[int]:
    """Return a 0/1 per-token mask using the prefix-diff (boundary) method.

    For each assistant turn i:
    1. Tokenize messages[:i] with add_generation_prompt=True  -> prefix_ids
    2. Tokenize messages[:i+1] with add_generation_prompt=False -> end_ids
    3. Mark positions [len(prefix_ids) : len(end_ids)] as 1.

    The add_generation_prompt=True boundary means <|im_start|>assistant\\n is
    NOT counted as trainable — only the assistant's content and <|im_end|> are.
    """
    result = _tokenize_with_boundary_mask(
        messages, tokenizer, tools=tools, chat_template=chat_template
    )
    return result["assistant_mask"]


def labels_from_mask(input_ids: list[int], mask: list[int]) -> list[int]:
    """Convert a 0/1 per-token assistant mask to a labels list.

    Returns input_ids[i] where mask[i]==1, else -100.
    Caller guarantees len(input_ids) == len(mask).
    """
    return [tok if m else -100 for tok, m in zip(input_ids, mask)]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _tokenize_with_generation_mask(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> dict[str, list[int]]:
    """Tokenize using apply_chat_template with return_assistant_tokens_mask=True.

    Requires transformers >= 4.46 and a template with {% generation %} markers.
    Raises TypeError if the tokenizer doesn't accept the kwarg, or KeyError if
    the result dict is missing 'assistant_masks'.
    """
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
        "return_assistant_tokens_mask": True,
    }
    if tools:
        kwargs["tools"] = tools
    if chat_template is not None:
        kwargs["chat_template"] = chat_template

    result = tokenizer.apply_chat_template(messages, **kwargs)

    # transformers >= 4.46 returns a dict when return_assistant_tokens_mask=True
    if not isinstance(result, dict):
        raise TypeError(
            f"apply_chat_template with return_assistant_tokens_mask=True returned "
            f"{type(result).__name__} instead of dict; upgrade to transformers >= 4.46 "
            f"or ensure the chat template has {{% generation %}} markers."
        )

    if "assistant_masks" not in result:
        raise KeyError(
            f"apply_chat_template result is missing 'assistant_masks'. "
            f"Got keys: {list(result.keys())}. "
            f"Check that the chat template contains {{% generation %}} / {{% endgeneration %}} markers."
        )

    input_ids = list(result["input_ids"])
    asst_mask = list(result["assistant_masks"])

    # Verify lengths match
    if len(input_ids) != len(asst_mask):
        raise ValueError(
            f"input_ids length ({len(input_ids)}) != assistant_masks length ({len(asst_mask)})"
        )

    return {
        "input_ids": input_ids,
        "attention_mask": list(result.get("attention_mask") or ([1] * len(input_ids))),
        "assistant_mask": asst_mask,
    }


def _tokenize_with_boundary_mask(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> dict[str, list[int]]:
    """Tokenize and build an assistant mask via prefix-diff."""
    base_kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
    }
    if tools:
        base_kwargs["tools"] = tools
    if chat_template is not None:
        base_kwargs["chat_template"] = chat_template

    full_ids: list[int] = tokenizer.apply_chat_template(messages, **base_kwargs)
    n = len(full_ids)
    mask = [0] * n

    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue

        # Prefix up to (not including) this assistant turn, with generation prompt.
        # This gives us the exact position where the assistant content starts.
        prefix_kwargs = dict(base_kwargs)
        prefix_kwargs["add_generation_prompt"] = True
        prefix_ids: list[int] = tokenizer.apply_chat_template(
            messages[:i], **prefix_kwargs
        )
        prefix_len = len(prefix_ids)

        # Through end of this assistant turn (without generation prompt on next).
        end_ids: list[int] = tokenizer.apply_chat_template(
            messages[: i + 1], **base_kwargs
        )
        end_len = len(end_ids)

        # Guard: prefix must not exceed end
        if prefix_len > end_len:
            log.warning(
                "boundary mask: prefix_len=%d > end_len=%d for message[%d]; skipping",
                prefix_len,
                end_len,
                i,
            )
            continue

        for j in range(prefix_len, min(end_len, n)):
            mask[j] = 1

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * n,
        "assistant_mask": mask,
    }
