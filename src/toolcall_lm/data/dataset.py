"""Build pretokenized HuggingFace datasets with explicit assistant-only labels.

Pipeline:
  1. Load validated JSONL rows.
  2. Tokenize each example with explicit response-only labels via masking.py.
     When response_only=True (default): labels contain -100 for all non-assistant
     tokens (system, user, tool results). Only assistant spans contribute to loss.
     When response_only=False: labels == input_ids (full-sequence loss).
  3. Overlong examples are first attempted via turn-aware truncation
     (truncate_to_max_length). Only dropped if truncation cannot preserve the
     last assistant turn. Never naive token-slice.
  4. Log token distribution statistics for retrieval-pressure analysis.
  5. Train/val split.

The output Datasets have three columns: input_ids, attention_mask, labels.
They are passed to SFTTrainer with dataset_kwargs.skip_prepare_dataset=True so
TRL does not re-tokenize or overwrite the labels we built here.

The data collator in trainer.py (DataCollatorForSeq2Seq) pads input_ids with
the dedicated pad token and pads labels with -100, ensuring padding positions
never contribute to the loss.
"""

from __future__ import annotations

import statistics
import random
from pathlib import Path
from typing import Optional

from datasets import Dataset

from ..utils.io import read_jsonl
from ..utils.logging import get_logger
from .masking import tokenize_conversation, truncate_to_max_length
from .schema_jitter import (
    analyze_schema_format_distribution,
    apply_schema_jitter_to_messages,
    is_negative_constraint_candidate,
)
from .splitter import split_train_val

log = get_logger(__name__)


def _count_reinjection_cycles(messages: list[dict]) -> int:
    """Count (tool_turn → assistant_turn) consecutive pairs."""
    count = 0
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and i > 0 and messages[i - 1].get("role") == "tool":
            count += 1
    return count


def build_datasets(
    processed_path: Path,
    tokenizer,
    max_seq_length: int,
    val_fraction: float,
    split_seed: int,
    drop_overlong: bool = True,
    max_train_examples: Optional[int] = None,
    max_val_examples: Optional[int] = None,
    chat_template: Optional[str] = None,
    response_only: bool = True,
    schema_jitter_probability: float = 0.0,
) -> tuple[Dataset, Dataset]:
    """Return (train_ds, val_ds), each with input_ids / attention_mask / labels.

    Args:
        processed_path: path to a processed JSONL file (output of preprocess.py).
        tokenizer: HF tokenizer, should already have the training template
            installed when response_only=True.
        max_seq_length: examples longer than this are first attempted with
            turn-aware truncation (whole turns dropped oldest-first). Only
            dropped if the minimal viable conversation still doesn't fit.
        val_fraction: fraction of examples to hold out for validation.
        split_seed: seed for the train/val shuffle.
        drop_overlong: retained for API compatibility. Truncation is always
            attempted first; the flag now only controls whether a log.warning
            or log.info is emitted when examples are dropped after failed
            truncation.
        max_train_examples: cap train set size after split (for dry runs).
        max_val_examples: cap val set size after split.
        chat_template: Jinja2 template string used for tokenization. When None,
            the tokenizer's current chat_template is used. Pass the training
            template string (tokenizer.chat_template after load_training_tokenizer)
            to ensure generation markers are active.
        response_only: when True (default), labels have -100 on non-assistant
            tokens. When False, labels == input_ids (full-sequence loss).
    """
    log.info("Loading processed JSONL from %s", processed_path)
    rows = list(read_jsonl(processed_path))
    log.info("Loaded %d processed examples", len(rows))

    records: list[dict] = []
    skipped_overlong = 0
    skipped_errors = 0
    n_truncated = 0
    asst_fractions: list[float] = []
    # ToolACE-specific truncation tracking (populated when source_dataset=="toolace")
    toolace_total = 0
    toolace_reinjection_lost = 0
    # Schema jitter + negative-constraint diagnostics
    jitter_rng = random.Random(split_seed)
    schema_format_counts: dict[str, int] = {"json_schema": 0, "python_signature": 0, "none": 0}
    token_lengths_by_format: dict[str, list[int]] = {"json_schema": [], "python_signature": [], "none": []}
    truncation_by_format: dict[str, int] = {"json_schema": 0, "python_signature": 0, "none": 0}
    negative_constraint_candidates = 0

    for row in rows:
        messages = row["messages"]
        tools = row.get("tools") or None

        # Candidate tagging for future anti-overcalling data (no training logic yet).
        neg = is_negative_constraint_candidate(messages, tools)
        if neg is not None:
            negative_constraint_candidates += 1

        use_py = bool(tools) and jitter_rng.random() < schema_jitter_probability
        jittered_messages, jittered_tools, schema_fmt = apply_schema_jitter_to_messages(
            messages,
            tools,
            use_python_signature=use_py,
        )
        schema_format_counts[schema_fmt] = schema_format_counts.get(schema_fmt, 0) + 1

        if response_only:
            try:
                packed = tokenize_conversation(
                    jittered_messages,
                    tokenizer,
                    tools=jittered_tools,
                    chat_template=chat_template,
                )
            except Exception as e:
                log.warning("Skipping example: tokenization failed: %s", e)
                skipped_errors += 1
                continue
        else:
            text = tokenizer.apply_chat_template(
                jittered_messages,
                tools=jittered_tools,
                tokenize=False,
                add_generation_prompt=False,
            )
            encoded = tokenizer(text, add_special_tokens=False)
            iids: list[int] = list(encoded["input_ids"])
            packed = {
                "input_ids": iids,
                "attention_mask": list(
                    encoded.get("attention_mask") or ([1] * len(iids))
                ),
                "labels": list(iids),
                "assistant_mask": [1] * len(iids),
            }

        seq_len = len(packed["input_ids"])
        token_lengths_by_format.setdefault(schema_fmt, []).append(seq_len)

        # Turn-aware truncation — never naive token-slice.
        if seq_len > max_seq_length:
            trimmed = truncate_to_max_length(
                jittered_messages,
                tokenizer,
                max_seq_length,
                tools=jittered_tools,
                chat_template=chat_template if response_only else None,
            )
            if trimmed is None:
                log.warning(
                    "Dropping example: cannot shorten to %d tokens "
                    "(original %d tokens, %d turns)",
                    max_seq_length,
                    seq_len,
                    len(jittered_messages),
                )
                skipped_overlong += 1
                truncation_by_format[schema_fmt] = truncation_by_format.get(schema_fmt, 0) + 1
                continue

            n_dropped = len(jittered_messages) - len(trimmed)
            if n_dropped > 0:
                n_truncated += 1
                truncation_by_format[schema_fmt] = truncation_by_format.get(schema_fmt, 0) + 1
                # Track whether ToolACE reinjection cycles survived truncation.
                if row.get("source_dataset") == "toolace":
                    toolace_total += 1
                    before = _count_reinjection_cycles(jittered_messages)
                    after = _count_reinjection_cycles(trimmed)
                    if after < before:
                        toolace_reinjection_lost += 1
                        log.warning(
                            "ToolACE truncation lost reinjection cycles: %d→%d "
                            "(subset_type=%s, tier=%s)",
                            before,
                            after,
                            row.get("subset_type", "?"),
                            row.get("curriculum_tier", "?"),
                        )

            if response_only:
                try:
                    packed = tokenize_conversation(
                        trimmed,
                        tokenizer,
                        tools=jittered_tools,
                        chat_template=chat_template,
                    )
                except Exception as e:
                    log.warning(
                        "Skipping: re-tokenization after truncation failed: %s", e
                    )
                    skipped_errors += 1
                    continue
            else:
                text = tokenizer.apply_chat_template(
                    trimmed,
                    tools=jittered_tools,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                encoded = tokenizer(text, add_special_tokens=False)
                iids = list(encoded["input_ids"])
                packed = {
                    "input_ids": iids,
                    "attention_mask": list(
                        encoded.get("attention_mask") or ([1] * len(iids))
                    ),
                    "labels": list(iids),
                    "assistant_mask": [1] * len(iids),
                }

            if len(packed["input_ids"]) > max_seq_length:
                log.error(
                    "Turn-aware truncation produced oversized sequence "
                    "(%d > %d); dropping",
                    len(packed["input_ids"]),
                    max_seq_length,
                )
                skipped_overlong += 1
                continue

        # Track assistant fraction for retrieval-pressure analysis.
        if "assistant_mask" in packed:
            total = len(packed["assistant_mask"])
            n_asst = sum(packed["assistant_mask"])
            if total > 0:
                asst_fractions.append(n_asst / total)

        records.append({
            "input_ids": packed["input_ids"],
            "attention_mask": packed["attention_mask"],
            "labels": packed["labels"],
        })

    # Logging summary
    if n_truncated:
        log.info(
            "Turn-aware truncation applied to %d/%d examples",
            n_truncated,
            len(rows),
        )
    if skipped_overlong:
        log.warning(
            "Dropped %d/%d examples that could not fit in %d tokens",
            skipped_overlong,
            len(rows),
            max_seq_length,
        )
    if skipped_errors:
        log.warning("Dropped %d examples due to tokenization errors", skipped_errors)

    # ToolACE truncation summary
    if toolace_total > 0:
        pct_lost = 100.0 * toolace_reinjection_lost / toolace_total
        log.info(
            "ToolACE truncation: %d rows truncated, %d lost reinjection cycles (%.1f%%)",
            toolace_total,
            toolace_reinjection_lost,
            pct_lost,
        )
        if pct_lost > 10.0:
            log.warning(
                "%.1f%% of truncated ToolACE rows lost reinjection structure "
                "(threshold: 10%%). Consider increasing max_seq_length for Phase 3.",
                pct_lost,
            )

    # Retrieval-pressure summary
    if asst_fractions:
        med = statistics.median(asst_fractions)
        low_density = [f for f in asst_fractions if f < 0.05]
        log.info(
            "Token distribution: median_asst_fraction=%.3f  min=%.3f  max=%.3f  "
            "low_density_examples(<5%%)=%d/%d",
            med,
            min(asst_fractions),
            max(asst_fractions),
            len(low_density),
            len(asst_fractions),
        )
        if len(asst_fractions) > 0 and len(low_density) / len(asst_fractions) > 0.20:
            log.warning(
                "More than 20%% of examples have assistant_fraction < 5%%. "
                "Retrieval context may dominate GPU memory without contributing "
                "to the training objective. Consider filtering or curriculum."
            )

    analyze_schema_format_distribution(
        schema_format_counts,
        token_lengths_by_format,
        truncation_by_format,
        log,
    )
    log.info(
        "Negative-constraint candidates tagged: %d/%d (%.1f%%)",
        negative_constraint_candidates,
        len(rows),
        100.0 * negative_constraint_candidates / max(1, len(rows)),
    )

    train_records, val_records = split_train_val(records, val_fraction, split_seed)
    log.info("Split: %d train / %d val", len(train_records), len(val_records))

    if max_train_examples is not None:
        train_records = train_records[:max_train_examples]
        log.info("Capped train set at %d examples", len(train_records))
    if max_val_examples is not None:
        val_records = val_records[:max_val_examples]
        log.info("Capped val set at %d examples", len(val_records))

    return _to_dataset(train_records), _to_dataset(val_records)


def _to_dataset(records: list[dict]) -> Dataset:
    if not records:
        return Dataset.from_dict({"input_ids": [], "attention_mask": [], "labels": []})
    return Dataset.from_dict({
        "input_ids": [r["input_ids"] for r in records],
        "attention_mask": [r["attention_mask"] for r in records],
        "labels": [r["labels"] for r in records],
    })
