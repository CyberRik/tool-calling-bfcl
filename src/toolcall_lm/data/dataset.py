"""Build pretokenized HuggingFace datasets with explicit assistant-only labels.

Pipeline:
  1. Load validated JSONL rows.
  2. Tokenize with a prefix-preserving training chat template.
  3. Build explicit `labels` (-100 outside assistant spans).
  4. Drop overlong examples (never silently truncate tool calls).
  5. Train/val split.

Output columns: `input_ids`, `labels` (ready for TRL SFTTrainer with
`dataset_kwargs.skip_prepare_dataset=True`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from ..utils.io import read_jsonl
from ..utils.logging import get_logger
from .masking import audit_non_assistant_leakage, count_trainable_tokens, tokenize_conversation
from .splitter import split_train_val

log = get_logger(__name__)


def _tokenize_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    chat_template: str | None,
) -> dict[str, list[int]] | None:
    """Return tokenized example dict, or None if overlong / invalid."""
    messages = row["messages"]
    tools = row.get("tools") or None
    try:
        packed = tokenize_conversation(
            messages,
            tokenizer,
            tools=tools,
            chat_template=chat_template,
            verify_boundary=False,
        )
    except Exception as e:
        log.warning("Skipping example: tokenization/masking failed: %s", e)
        return None

    leaks = audit_non_assistant_leakage(
        messages,
        tokenizer,
        packed["labels"],
        tools=tools,
        chat_template=chat_template,
    )
    if leaks:
        log.warning(
            "Skipping example: %d trainable tokens in non-assistant prefix (first=%s)",
            len(leaks),
            leaks[:5],
        )
        return None

    return {
        "input_ids": packed["input_ids"],
        "labels": packed["labels"],
    }


def build_datasets(
    processed_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
    val_fraction: float,
    split_seed: int,
    drop_overlong: bool = True,
    max_train_examples: Optional[int] = None,
    max_val_examples: Optional[int] = None,
    chat_template: str | None = None,
) -> tuple[Dataset, Dataset]:
    """Return (train_ds, val_ds) with `input_ids` and `labels` columns."""
    log.info("Loading processed JSONL from %s", processed_path)
    rows = list(read_jsonl(processed_path))
    log.info("Loaded %d processed examples", len(rows))

    examples: list[dict[str, list[int]]] = []
    skipped = 0
    overlong = 0

    for row in rows:
        packed = _tokenize_row(row, tokenizer, chat_template)
        if packed is None:
            skipped += 1
            continue
        if drop_overlong and len(packed["input_ids"]) > max_seq_length:
            overlong += 1
            continue
        examples.append(packed)

    if overlong:
        log.warning(
            "Dropped %d/%d examples exceeding max_seq_length=%d",
            overlong,
            len(rows),
            max_seq_length,
        )
    if skipped:
        log.warning("Skipped %d/%d examples (masking/tokenization failures)", skipped, len(rows))

    if not examples:
        raise RuntimeError(
            "No valid tokenized examples remain. Check data, chat template, and max_seq_length."
        )

    train_ex, val_ex = split_train_val(examples, val_fraction, split_seed)
    log.info("Split: %d train / %d val", len(train_ex), len(val_ex))

    if max_train_examples is not None:
        train_ex = train_ex[:max_train_examples]
    if max_val_examples is not None:
        val_ex = val_ex[:max_val_examples]

    trainable = [count_trainable_tokens(ex["labels"]) for ex in train_ex[: min(32, len(train_ex))]]
    if trainable:
        log.info(
            "Trainable tokens per example (first %d): min=%d max=%d mean=%.1f",
            len(trainable),
            min(trainable),
            max(trainable),
            sum(trainable) / len(trainable),
        )

    train_ds = Dataset.from_dict(
        {
            "input_ids": [ex["input_ids"] for ex in train_ex],
            "labels": [ex["labels"] for ex in train_ex],
        }
    )
    val_ds = Dataset.from_dict(
        {
            "input_ids": [ex["input_ids"] for ex in val_ex],
            "labels": [ex["labels"] for ex in val_ex],
        }
    )
    return train_ds, val_ds