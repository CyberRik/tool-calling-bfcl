"""Explicit label construction for response-only SFT.

Primary method: `apply_chat_template(return_assistant_tokens_mask=True)` using
the {% generation %} / {% endgeneration %} markers in TRL's Qwen3 training
template. Requires transformers >= 4.46.

Fallback method: token-sequence search. Scans the flat full_ids sequence for
<|im_start|>assistant\n headers; each trainable span runs from after the header
to the next non-assistant turn header (user / tool / system), or to the end of
the sequence. This avoids the prefix-diff overcounting bug on Qwen3: calling
apply_chat_template on a prefix ending with an assistant tool_calls message
appends 4 continuation tokens (<|im_start|>user\n<tool_response>), causing the
prefix-diff end position to overshoot by 4 tokens per non-final turn.

Truncation: `truncate_to_max_length` performs turn-aware truncation — it drops
whole turns (oldest first, retrieval text first) rather than slicing mid-token.
This guarantees JSON integrity, EOS integrity, and label alignment.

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

truncate_to_max_length(messages, tokenizer, max_seq_length, ...) -> list[dict]|None
    Shorten a conversation to fit max_seq_length by dropping whole turns.
    Returns None if even the minimal viable conversation doesn't fit.

compute_token_stats(messages, tokenizer, ...) -> dict
    Token-level statistics: total, assistant, non-assistant, fraction.
"""

from __future__ import annotations

from collections.abc import Mapping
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

    When max_seq_length is set and the sequence exceeds it, turn-aware
    truncation is attempted via truncate_to_max_length. A ValueError is raised
    if even the minimal viable conversation doesn't fit. This never slices
    mid-token — JSON integrity and EOS integrity are always preserved.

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
        trimmed = truncate_to_max_length(
            messages, tokenizer, max_seq_length, tools=tools, chat_template=chat_template
        )
        if trimmed is None:
            raise ValueError(
                f"Conversation exceeds max_seq_length={max_seq_length} "
                f"({len(input_ids)} tokens) and cannot be shortened while "
                f"preserving the last assistant turn."
            )
        n_dropped = len(messages) - len(trimmed)
        if n_dropped > 0:
            log.warning(
                "Turn-aware truncation: dropped %d/%d turns to fit within %d tokens",
                n_dropped, len(messages), max_seq_length,
            )
        # Re-tokenize after turn-aware truncation (no max_seq_length to avoid recursion)
        return tokenize_conversation(
            trimmed, tokenizer, tools=tools, chat_template=chat_template,
            max_seq_length=None,
        )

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
    """Return a 0/1 per-token mask using a token-sequence search in full_ids.

    Scans full_ids for <|im_start|>assistant\\n header sequences and marks
    every token from after the header up to (but not including) the next
    non-assistant turn header (<|im_start|>user\\n, <|im_start|>tool\\n, or
    <|im_start|>system\\n) as trainable.

    This replaces the earlier prefix-diff approach, which overcounted by 4
    tokens on every non-final assistant turn that contained tool_calls. The
    Qwen3 template appends four "continuation-prompt" tokens
    (<|im_start|>user\\n<tool_response>) when apply_chat_template is called on
    a prefix ending with an assistant tool-call message; the token-search
    approach works directly in full_ids and is unaffected by this.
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


def truncate_to_max_length(
    messages: list[dict],
    tokenizer,
    max_seq_length: int,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> list[dict] | None:
    """Shorten a conversation to fit max_seq_length by dropping whole turns.

    Never slices mid-turn, mid-JSON, or mid-EOS. Returns None if even the
    minimal viable conversation exceeds max_seq_length.

    Drop priority (most expendable first):
      1. Old tool-result messages (retrieval text — longest, least agentic)
      2. Old user messages
      3. Old assistant messages (loss of training signal)

    Always preserved:
      - System message (if any)
      - Last assistant turn (training target)
      - The message immediately preceding the last assistant turn (context)
    """
    def _seq_len(msgs: list[dict]) -> int:
        return len(_apply_chat_template(msgs, tokenizer, tools=tools, chat_template=chat_template))

    if _seq_len(messages) <= max_seq_length:
        return messages

    n = len(messages)

    # Find protected indices (must never be dropped)
    protected: set[int] = set()

    if messages and messages[0]["role"] == "system":
        protected.add(0)

    last_asst_idx = next(
        (i for i in range(n - 1, -1, -1) if messages[i]["role"] == "assistant"),
        None,
    )
    if last_asst_idx is None:
        return None
    protected.add(last_asst_idx)

    # Keep immediate context before the last assistant turn
    if last_asst_idx > 0:
        protected.add(last_asst_idx - 1)

    # Build droppable list in drop priority, oldest first within each phase.
    # Phase 1: tool results (retrieval text)
    tool_drops = [
        i for i, m in enumerate(messages)
        if i not in protected and m["role"] == "tool"
    ]
    # Phase 2: user messages
    user_drops = [
        i for i, m in enumerate(messages)
        if i not in protected and m["role"] == "user"
    ]
    # Phase 3: old assistant turns (losing training signal)
    asst_drops = [
        i for i, m in enumerate(messages)
        if i not in protected and m["role"] == "assistant"
    ]

    drop_pool = tool_drops + user_drops + asst_drops

    dropped: set[int] = set()
    for idx in drop_pool:
        dropped.add(idx)
        trimmed = [m for i, m in enumerate(messages) if i not in dropped]
        if _seq_len(trimmed) <= max_seq_length:
            return trimmed

    # Last resort: only protected messages
    minimal = [messages[i] for i in sorted(protected)]
    if _seq_len(minimal) <= max_seq_length:
        return minimal

    return None


def compute_token_stats(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> dict[str, Any]:
    """Compute token-level statistics for retrieval-pressure analysis.

    Returns:
        total_tokens        : total sequence length
        assistant_tokens    : tokens inside generation blocks
        non_assistant_tokens: total - assistant
        assistant_fraction  : assistant_tokens / total_tokens (0.0..1.0)
    """
    try:
        result = _tokenize_with_generation_mask(
            messages, tokenizer, tools=tools, chat_template=chat_template
        )
    except Exception:
        result = _tokenize_with_boundary_mask(
            messages, tokenizer, tools=tools, chat_template=chat_template
        )

    total = len(result["input_ids"])
    n_asst = int(sum(result["assistant_mask"]))
    return {
        "total_tokens": total,
        "assistant_tokens": n_asst,
        "non_assistant_tokens": total - n_asst,
        "assistant_fraction": n_asst / total if total > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _apply_chat_template(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> list[int]:
    """Tokenize a messages list to a flat token-ID list (no label computation)."""
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
        # transformers >= 5 returns a BatchEncoding dict by default, whose
        # len() is the number of KEYS (2) — force the flat id list.
        "return_dict": False,
    }
    if tools:
        kwargs["tools"] = tools
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    return tokenizer.apply_chat_template(messages, **kwargs)


def _tokenize_with_generation_mask(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> dict[str, list[int]]:
    """Tokenize using {% generation %} markers (return_assistant_tokens_mask=True).

    Requires transformers >= 4.46 and a chat template with generation markers.
    Raises TypeError if the tokenizer doesn't accept the kwarg, or KeyError if
    the result dict is missing 'assistant_masks'.
    """
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
        "return_assistant_tokens_mask": True,
        "return_dict": True,
    }
    if tools:
        kwargs["tools"] = tools
    if chat_template is not None:
        kwargs["chat_template"] = chat_template

    result = tokenizer.apply_chat_template(messages, **kwargs)

    if not isinstance(result, Mapping):
        raise TypeError(
            f"apply_chat_template with return_assistant_tokens_mask=True returned "
            f"{type(result).__name__} instead of a dict-like Mapping; upgrade to "
            f"transformers >= 4.46 or ensure the chat template has "
            f"{{% generation %}} markers."
        )

    if "assistant_masks" not in result:
        raise KeyError(
            f"apply_chat_template result is missing 'assistant_masks'. "
            f"Got keys: {list(result.keys())}. "
            f"Check that the chat template contains "
            f"{{% generation %}} / {{% endgeneration %}} markers."
        )

    input_ids = list(result["input_ids"])
    asst_mask = list(result["assistant_masks"])

    if len(input_ids) != len(asst_mask):
        raise ValueError(
            f"input_ids length ({len(input_ids)}) != assistant_masks length "
            f"({len(asst_mask)})"
        )

    # Guard against silently-incorrect all-zero masks. If the mask has no
    # trainable tokens despite having assistant turns, the {% generation %}
    # markers didn't fire — raise so the boundary-diff fallback is used.
    has_assistant = any(m.get("role") == "assistant" for m in messages)
    if has_assistant and sum(asst_mask) == 0:
        raise ValueError(
            "Generation-marker mask is all zeros despite assistant turns in "
            "the conversation; the chat template may lack "
            "{% generation %} / {% endgeneration %} markers."
        )

    return {
        "input_ids": input_ids,
        "attention_mask": list(
            result.get("attention_mask") or ([1] * len(input_ids))
        ),
        "assistant_mask": asst_mask,
    }


def _tokenize_with_boundary_mask(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None = None,
    chat_template: str | None = None,
) -> dict[str, list[int]]:
    """Tokenize and build an assistant mask via token-sequence search.

    Scans the flat full_ids token sequence for <|im_start|>assistant\\n headers.
    Each matching span runs from after the header to just before the next
    non-assistant turn header (user / tool / system), or to the end of the
    sequence for the final assistant turn.

    This avoids the partial-tokenization alignment issue in the prior
    prefix-diff approach: Qwen3's apply_chat_template appends 4 "continuation"
    tokens (<|im_start|>user\\n<tool_response>) when the last message is an
    assistant with tool_calls, causing end_len to overshoot by 4 positions on
    every non-final tool-calling turn.
    """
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

    resp_header: list[int] = tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    end_headers: list[list[int]] = [
        tokenizer.encode("<|im_start|>user\n", add_special_tokens=False),
        tokenizer.encode("<|im_start|>tool\n", add_special_tokens=False),
        tokenizer.encode("<|im_start|>system\n", add_special_tokens=False),
    ]

    def _find_all(haystack: list[int], needle: list[int]) -> list[int]:
        k = len(needle)
        if k == 0:
            return []
        positions = []
        for i in range(len(haystack) - k + 1):
            if haystack[i : i + k] == needle:
                positions.append(i)
        return positions

    resp_starts = _find_all(full_ids, resp_header)
    end_starts: list[int] = []
    for h in end_headers:
        end_starts.extend(_find_all(full_ids, h))
    end_starts.sort()

    for rs in resp_starts:
        span_start = rs + len(resp_header)
        next_end = next((p for p in end_starts if p > rs), n)
        for j in range(span_start, next_end):
            mask[j] = 1

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * n,
        "assistant_mask": mask,
    }
