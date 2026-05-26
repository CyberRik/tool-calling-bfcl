"""Build a HuggingFace Dataset from processed JSONL.

Responsibilities:
  1. Load validated JSONL rows.
  2. Apply the model's chat template (with tool specs) -> a single text field.
  3. Tokenize.
  4. Optionally drop overlong examples (we do NOT silently truncate tool
     calls, because that produces garbage labels).
  5. Train/val split.

The output is two `datasets.Dataset` objects ready to hand to SFTTrainer.

We intentionally do NOT compute label masks here. SFTTrainer can train on
the full sequence (default) or with response-only loss when configured with
DataCollatorForCompletionOnlyLM. Both are fine for tool-calling SFT; we go
with full-sequence loss for simplicity and let the chat template's
assistant-marker pattern carry the structure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from datasets import Dataset

from ..utils.io import read_jsonl
from ..utils.logging import get_logger
from .splitter import split_train_val

log = get_logger(__name__)


def build_datasets(
    processed_path: Path,
    tokenizer,
    max_seq_length: int,
    val_fraction: float,
    split_seed: int,
    drop_overlong: bool = True,
    max_train_examples: Optional[int] = None,
    max_val_examples: Optional[int] = None,
) -> tuple[Dataset, Dataset]:
    """Return (train_ds, val_ds), each with a single 'text' column.

    SFTTrainer expects a 'text' column by default. We let SFTTrainer handle
    the actual tokenization at training time — it batches more efficiently
    that way. Our job is just to produce the right strings and to drop
    examples that would exceed max_seq_length after tokenization.
    """
    log.info("Loading processed JSONL from %s", processed_path)
    rows = list(read_jsonl(processed_path))
    log.info("Loaded %d processed examples", len(rows))

    # Render each example through the chat template. The template inlines
    # the tools array as system context (Qwen3 / Qwen2.5 templates do this
    # automatically when `tools=...` is passed).
    texts: list[str] = []
    overlong = 0
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"],
            tools=row.get("tools") or None,
            tokenize=False,
            add_generation_prompt=False,
        )
        if drop_overlong:
            n_tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
            if n_tokens > max_seq_length:
                overlong += 1
                continue
        texts.append(text)

    if overlong:
        log.warning(
            "Dropped %d/%d examples exceeding max_seq_length=%d",
            overlong, len(rows), max_seq_length,
        )

    train_texts, val_texts = split_train_val(texts, val_fraction, split_seed)
    log.info("Split: %d train / %d val", len(train_texts), len(val_texts))

    if max_train_examples is not None:
        train_texts = train_texts[:max_train_examples]
        log.info("Truncated train to %d examples", len(train_texts))
    if max_val_examples is not None:
        val_texts = val_texts[:max_val_examples]
        log.info("Truncated val to %d examples", len(val_texts))

    train_ds = Dataset.from_dict({"text": train_texts})
    val_ds = Dataset.from_dict({"text": val_texts})
    return train_ds, val_ds
