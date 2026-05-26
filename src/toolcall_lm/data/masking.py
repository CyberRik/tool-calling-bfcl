"""Explicit assistant-only label construction for conversational SFT.

Strategy (primary):
  Tokenize with a prefix-preserving chat template that contains HuggingFace
  `{% generation %}` / `{% endgeneration %}` markers around assistant output.
  Use `return_assistant_tokens_mask=True` to obtain a 0/1 mask over tokens.

Strategy (verification):
  Independent boundary diff per assistant turn:
    prefix = template(messages[:i], add_generation_prompt=True)
    full   = template(messages[:i+1], add_generation_prompt=False)
    assistant span = full[len(prefix):]

The two strategies must agree; tests enforce this.

We emit explicit `labels` with -100 outside assistant spans so TRL's collator
does not need completion_only_loss heuristics or regex templates.
"""

from __future__ import annotations

from typing import Any

from transformers import PreTrainedTokenizerBase

from ..utils.logging import get_logger

log = get_logger(__name__)


def labels_from_mask(input_ids: list[int], assistant_mask: list[int]) -> list[int]:
    """Build causal LM labels: -100 outside assistant spans."""
    if len(input_ids) != len(assistant_mask):
        raise ValueError(
            f"input_ids length {len(input_ids)} != assistant_mask length {len(assistant_mask)}"
        )
    labels: list[int] = []
    for token_id, keep in zip(input_ids, assistant_mask):
        labels.append(token_id if keep else -100)
    return labels


def _apply_template_ids(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    chat_template: str | None,
    add_generation_prompt: bool,
    return_assistant_tokens_mask: bool,
) -> dict[str, list[int]]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "return_dict": True,
        "add_generation_prompt": add_generation_prompt,
    }
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    if return_assistant_tokens_mask:
        kwargs["return_assistant_tokens_mask"] = True
    out = tokenizer.apply_chat_template(
        messages,
        tools=tools or None,
        **kwargs,
    )
    # HF may return tensors; normalize to lists.
    result: dict[str, list[int]] = {}
    for key, val in out.items():
        if hasattr(val, "tolist"):
            result[key] = val.tolist()
        else:
            result[key] = list(val)
    return result


def build_generation_assistant_mask(
    messages: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template: str | None = None,
) -> tuple[list[int], list[int]]:
    """Return (input_ids, assistant_mask) using generation markers."""
    if not any(m.get("role") == "assistant" for m in messages):
        raise ValueError("conversation has no assistant turns")

    processed = _apply_template_ids(
        tokenizer,
        messages,
        tools=tools,
        chat_template=chat_template,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
    )
    input_ids = processed["input_ids"]
    mask = processed.get("assistant_masks")
    if mask is None:
        raise RuntimeError(
            "apply_chat_template did not return assistant_masks; ensure the chat "
            "template contains {% generation %} markers (use training template)."
        )
    if sum(mask) == 0:
        raise RuntimeError("assistant_masks is all zeros — no trainable assistant tokens")
    return input_ids, mask


def build_boundary_assistant_mask(
    messages: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template: str | None = None,
) -> list[int]:
    """Independent per-turn boundary mask (verification reference)."""
    full = _apply_template_ids(
        tokenizer,
        messages,
        tools=tools,
        chat_template=chat_template,
        add_generation_prompt=False,
        return_assistant_tokens_mask=False,
    )["input_ids"]
    mask = [0] * len(full)

    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        prefix = _apply_template_ids(
            tokenizer,
            messages[:i],
            tools=tools,
            chat_template=chat_template,
            add_generation_prompt=True,
            return_assistant_tokens_mask=False,
        )["input_ids"]
        through = _apply_template_ids(
            tokenizer,
            messages[: i + 1],
            tools=tools,
            chat_template=chat_template,
            add_generation_prompt=False,
            return_assistant_tokens_mask=False,
        )["input_ids"]
        if through[: len(prefix)] != prefix:
            raise RuntimeError(
                f"Prefix mismatch at assistant turn index {i}: template is not "
                "prefix-preserving for this conversation shape"
            )
        for j in range(len(prefix), len(through)):
            mask[j] = 1
    if sum(mask) == 0:
        raise RuntimeError("boundary mask is all zeros")
    return mask


def boundary_mask_diagnostics(
    generation_mask: list[int],
    boundary_mask: list[int],
) -> dict[str, Any]:
    """Compare generation vs boundary masks; return mismatch metadata."""
    mism = [i for i, (a, b) in enumerate(zip(generation_mask, boundary_mask)) if a != b]
    gen_only = sum(1 for a, b in zip(generation_mask, boundary_mask) if a and not b)
    bound_only = sum(1 for a, b in zip(generation_mask, boundary_mask) if b and not a)
    return {
        "mismatch_indices": mism,
        "n_mismatch": len(mism),
        "gen_only": gen_only,
        "boundary_only": bound_only,
    }


def tokenize_conversation(
    messages: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template: str | None = None,
    verify_boundary: bool = False,
    max_boundary_mismatches: int = 2,
) -> dict[str, list[int]]:
    """Tokenize one example and return input_ids, labels, and assistant_mask.

    The generation-marker mask from `return_assistant_tokens_mask` is authoritative.
    Boundary diff can disagree by a few tokens at `<|im_start|>assistant` headers when
    `add_generation_prompt` suffix does not byte-align with the full template prefix.
    """
    input_ids, assistant_mask = build_generation_assistant_mask(
        messages,
        tokenizer,
        tools=tools,
        chat_template=chat_template,
    )
    if verify_boundary:
        boundary = build_boundary_assistant_mask(
            messages,
            tokenizer,
            tools=tools,
            chat_template=chat_template,
        )
        diag = boundary_mask_diagnostics(assistant_mask, boundary)
        if diag["n_mismatch"] > max_boundary_mismatches:
            raise RuntimeError(
                "generation mask diverges from boundary reference at "
                f"{diag['n_mismatch']} positions (first 20: {diag['mismatch_indices'][:20]})"
            )
        if diag["n_mismatch"]:
            log.debug(
                "generation/boundary mask differ at %d token(s) (header alignment); using generation mask",
                diag["n_mismatch"],
            )
    labels = labels_from_mask(input_ids, assistant_mask)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "assistant_mask": assistant_mask,
    }


def count_trainable_tokens(labels: list[int]) -> int:
    return sum(1 for x in labels if x != -100)


def audit_non_assistant_leakage(
    messages: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    labels: list[int],
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template: str | None = None,
) -> list[int]:
    """Return token indices trained inside a non-assistant message span."""
    leaks: list[int] = []
    for idx, msg in enumerate(messages):
        # Tool results are batched in the Qwen template; per-message prefix diffs
        # are not prefix-preserving across consecutive tool rows. Generation masks
        # remain authoritative for tool spans.
        if msg.get("role") not in ("user", "system"):
            continue
        if idx == 0:
            prefix: list[int] = []
        else:
            prefix = _apply_template_ids(
                tokenizer,
                messages[:idx],
                tools=tools,
                chat_template=chat_template,
                add_generation_prompt=False,
                return_assistant_tokens_mask=False,
            )["input_ids"]
        through = _apply_template_ids(
            tokenizer,
            messages[: idx + 1],
            tools=tools,
            chat_template=chat_template,
            add_generation_prompt=False,
            return_assistant_tokens_mask=False,
        )["input_ids"]
        if through[: len(prefix)] != prefix:
            raise RuntimeError(f"prefix mismatch auditing message index {idx}")
        for pos in range(len(prefix), len(through)):
            if pos < len(labels) and labels[pos] != -100:
                leaks.append(pos)
    return leaks
