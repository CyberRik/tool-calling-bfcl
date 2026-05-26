"""Build pretokenized HuggingFace datasets with explicit assistant-only labels.

Pipeline:
  1. Load validated JSONL rows.
  2. Tokenize each example with explicit response-only labels via masking.py.
     When response_only=True (default): labels contain -100 for all non-assistant
     tokens (system, user, tool results). Only assistant spans contribute to loss.
     When response_only=False: labels == input_ids (full-sequence loss).
  3. Drop overlong examples (we do NOT silently truncate tool calls, because that
     produces garbage labels).
  4. Train/val split.

The output Datasets have three columns: input_ids, attention_mask, labels.
They are passed to SFTTrainer with dataset_kwargs.skip_prepare_dataset=True so
TRL does not re-tokenize or overwrite the labels we built here.

The data collator in trainer.py (DataCollatorForSeq2Seq) pads input_ids with
the dedicated pad token and pads labels with -100, ensuring padding positions
never contribute to the loss.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from ..utils.io import read_jsonl
from ..utils.logging import get_logger
from .masking import tokenize_conversation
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
    chat_template: Optional[str] = None,
    response_only: bool = True,
) -> tuple[Dataset, Dataset]:
    """Return (train_ds, val_ds), each with input_ids / attention_mask / labels.

    Args:
        processed_path: path to a processed JSONL file (output of preprocess.py).
        tokenizer: HF tokenizer, should already have the training template
            installed when response_only=True.
        max_seq_length: examples longer than this are dropped (drop_overlong=True)
            or truncated (drop_overlong=False).
        val_fraction: fraction of examples to hold out for validation.
        split_seed: seed for the train/val shuffle.
        drop_overlong: when True, skip examples exceeding max_seq_length instead
            of truncating them (default True — truncating tool calls corrupts labels).
        max_train_examples: cap train set size after split (for dry runs).
        max_val_examples: cap val set size after split.
        chat_template: Jinja2 template string used for tokenization. When None,
            the tokenizer's current chat_template is used. Pass the training
            template string (tokenizer.chat_template after load_training_tokenizer)
            to ensure generation markers are active.
        response_only: when True (default), labels have -100 on non-assistant tokens.
            When False, labels == input_ids (full-sequence loss).
    """
    log.info("Loading processed JSONL from %s", processed_path)
    rows = list(read_jsonl(processed_path))
    log.info("Loaded %d processed examples", len(rows))

    records: list[dict[str, list[int]]] = []
    skipped_overlong = 0
    skipped_errors = 0

    for row in rows:
        messages = row["messages"]
        tools = row.get("tools") or None

        if response_only:
            try:
                packed = tokenize_conversation(
                    messages,
                    tokenizer,
                    tools=tools,
                    chat_template=chat_template,
                )
            except Exception as e:
                log.warning("Skipping example: tokenization failed: %s", e)
                skipped_errors += 1
                continue
        else:
            # Full-sequence loss: render text, tokenize, labels = input_ids copy.
            text = tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
            )
            encoded = tokenizer(text, add_special_tokens=False)
            input_ids: list[int] = list(encoded["input_ids"])
            packed = {
                "input_ids": input_ids,
                "attention_mask": list(encoded.get("attention_mask") or ([1] * len(input_ids))),
                "labels": list(input_ids),
            }

        seq_len = len(packed["input_ids"])
        if seq_len > max_seq_length:
            if drop_overlong:
                skipped_overlong += 1
                continue
            # Truncate (rare — callers should use drop_overlong=True)
            packed = {k: v[:max_seq_length] for k, v in packed.items()}

        # Keep only the three columns SFTTrainer uses; assistant_mask is for
        # investigation/testing only and would be removed by the trainer anyway.
        records.append({
            "input_ids": packed["input_ids"],
            "attention_mask": packed["attention_mask"],
            "labels": packed["labels"],
        })

    if skipped_overlong:
        log.warning(
            "Dropped %d/%d examples exceeding max_seq_length=%d",
            skipped_overlong,
            len(rows),
            max_seq_length,
        )
    if skipped_errors:
        log.warning("Dropped %d examples due to tokenization errors", skipped_errors)

    train_records, val_records = split_train_val(records, val_fraction, split_seed)
    log.info("Split: %d train / %d val", len(train_records), len(val_records))

    if max_train_examples is not None:
        train_records = train_records[:max_train_examples]
        log.info("Capped train set at %d examples", len(train_records))
    if max_val_examples is not None:
        val_records = val_records[:max_val_examples]
        log.info("Capped val set at %d examples", len(val_records))

    return _to_dataset(train_records), _to_dataset(val_records)


def _to_dataset(records: list[dict[str, list[int]]]) -> Dataset:
    if not records:
        return Dataset.from_dict({"input_ids": [], "attention_mask": [], "labels": []})
    return Dataset.from_dict({
        "input_ids": [r["input_ids"] for r in records],
        "attention_mask": [r["attention_mask"] for r in records],
        "labels": [r["labels"] for r in records],
    })
