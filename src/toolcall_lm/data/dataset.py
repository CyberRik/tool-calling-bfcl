"""Build pretokenized HuggingFace datasets with explicit assistant-only labels.

Pipeline:
  1. Load validated JSONL rows.
  2. Tokenize each example with explicit response-only labels via masking.py.
     When response_only=True (default): labels contain -100 for all non-assistant
     tokens (system, user, tool results). Only assistant spans contribute to loss.
     When response_only=False: labels == input_ids (full-sequence loss).
  3. Overlong examples are first attempted with turn-aware truncation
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

import random
import statistics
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
from .thought_injection import inject_thought_in_place
from .splitter import split_train_val

log = get_logger(__name__)


def _count_reinjection_cycles(messages: list[dict]) -> int:
    """Count (tool_turn → assistant_turn) consecutive pairs."""
    count = 0
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and i > 0 and messages[i - 1].get("role") == "tool":
            count += 1
    return count


def _apply_schema_dropout(tools: list[dict] | None, rng: random.Random, prob: float) -> list[dict] | None:
    """With probability `prob`, drop description fields from non-required parameters.

    Produces a deep copy of the schema list so the original is never mutated.
    Only non-required parameters have their descriptions dropped — required
    params keep their descriptions to preserve argument-name grounding.
    """
    if not tools or prob == 0.0:
        return tools
    if rng.random() >= prob:
        return tools

    import copy
    dropped = copy.deepcopy(tools)
    for tool in dropped:
        fn = tool.get("function")
        if not fn:
            continue
        params = fn.get("parameters")
        if not isinstance(params, dict):
            continue
        props = params.get("properties")
        if not isinstance(props, dict):
            continue
        required_set = set(params.get("required", []))
        for param_name, param_schema in props.items():
            if not isinstance(param_schema, dict):
                continue
            if param_name not in required_set:
                param_schema.pop("description", None)
    return dropped


def _tokenize_single_row(
    row: dict,
    tokenizer,
    jitter_rng: random.Random,
    schema_jitter_probability: float,
    chat_template: str | None,
    response_only: bool,
    max_seq_length: int,
    schema_format_counts,
    token_lengths_by_format,
    truncation_by_format,
    toolace_total,
    toolace_reinjection_lost,
) -> dict | None:
    """Tokenize one pre-split row (already split into train or val).

    Returns a packed record dict or None (if skipped). Also mutates the
    diagnostic counters passed in.
    """
    messages = row["messages"]
    tools = row.get("tools") or None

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
            return None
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
            truncated = truncation_by_format.get(schema_fmt, 0) + 1
            truncation_by_format[schema_fmt] = truncated
            return None

        n_dropped = len(jittered_messages) - len(trimmed)
        truncated = truncation_by_format.get(schema_fmt, 0) + 1
        truncation_by_format[schema_fmt] = truncated
        if n_dropped > 0:
            # Track whether ToolACE reinjection cycles survived truncation.
            if row.get("source_dataset") == "toolace":
                toolace_total[0] += 1
                before = _count_reinjection_cycles(jittered_messages)
                after = _count_reinjection_cycles(trimmed)
                if after < before:
                    toolace_reinjection_lost[0] += 1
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
                return None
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
            return None

    # Track assistant fraction for retrieval-pressure analysis.
    asst_frac = None
    if "assistant_mask" in packed:
        total = len(packed["assistant_mask"])
        n_asst = sum(packed["assistant_mask"])
        if total > 0:
            asst_frac = n_asst / total

    return {
        "input_ids": packed["input_ids"],
        "attention_mask": packed["attention_mask"],
        "labels": packed["labels"],
        "_assistant_fraction": asst_frac,
        "_n_truncated": 1 if len(packed["input_ids"]) < seq_len else 0,
    }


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
    schema_dropout_prob: float = 0.15,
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
        schema_dropout_prob: probability of dropping non-essential parameter
            descriptions from tool schemas during tokenization. Only applies
            to train-row tokenization (not val/test). A probability of 0
            disables dropout. Default 0.15.
    """
    log.info("Loading processed JSONL from %s", processed_path)
    rows = list(read_jsonl(processed_path))
    log.info("Loaded %d processed examples", len(rows))

    # --- Split first so we can apply dropout only to train rows. ---
    # We split the *raw* rows (not packed records) so that schema dropout
    # applies per-sample independently rather than biasing one side.
    train_rows, val_rows = split_train_val(rows, 0.0, split_seed)
    # split_train_val with val_fraction=0 returns everything to train.
    # Now re-split with actual val_fraction on separate rng instances.
    train_rows_for_val, _ = split_train_val(rows, 0.0, split_seed)
    all_rows_for_split = rows
    train_rows_actual, val_rows_actual = split_train_val(
        all_rows_for_split, val_fraction, split_seed
    )

    if max_train_examples is not None:
        train_rows_actual = train_rows_actual[:max_train_examples]
        log.info("Capped train rows at %d examples", len(train_rows_actual))
    if max_val_examples is not None:
        val_rows_actual = val_rows_actual[:max_val_examples]
        log.info("Capped val rows at %d examples", len(val_rows_actual))

    log.info("Split: %d train / %d val (pre-tokenization)",
             len(train_rows_actual), len(val_rows_actual))

    # --- Tokenize train rows (train-specific rng + dropout) ---
    train_rng = random.Random(split_seed)
    schema_dropout_rng = random.Random(split_seed + 1)

    # Diagnostic counters for train rows
    train_schema_format_counts: dict[str, int] = {"json_schema": 0, "python_signature": 0, "none": 0}
    train_token_lengths_by_format: dict[str, list[int]] = {"json_schema": [], "python_signature": [], "none": []}
    train_truncation_by_format: dict[str, int] = {"json_schema": 0, "python_signature": 0, "none": 0}
    train_toolace_total = [0]
    train_toolace_reinjection_lost = [0]
    train_n_truncated = 0
    train_skipped_overlong = 0
    train_skipped_errors = 0
    asst_fractions: list[float] = []
    negative_constraint_candidates = 0

    train_records = []
    for row in train_rows_actual:
        messages = row["messages"]
        tools = row.get("tools") or None

        # Candidate tagging for future anti-overcalling data.
        neg = is_negative_constraint_candidate(messages, tools)
        if neg is not None:
            negative_constraint_candidates += 1

        # --- Schema dropout: applied BEFORE schema jitter, to the raw tools. ---
        # This mutates a deep-copy of tools, so the original is safe.
        tools_for_tokenization = _apply_schema_dropout(
            tools, schema_dropout_rng, schema_dropout_prob
        )

        use_py = bool(tools_for_tokenization) and train_rng.random() < schema_jitter_probability
        jittered_messages, jittered_tools, schema_fmt = apply_schema_jitter_to_messages(
            messages,
            tools_for_tokenization,
            use_python_signature=use_py,
        )
        assert isinstance(jittered_messages, list), (
            f"apply_schema_jitter_to_messages returned non-list messages: {type(jittered_messages)}"
        )
        assert len(jittered_messages) > 0, "apply_schema_jitter_to_messages returned empty messages list"
        assert isinstance(jittered_messages[0], dict), (
            f"jittered_messages[0] is not a dict: {type(jittered_messages[0])}"
        )
        assert "role" in jittered_messages[0], (
            f"jittered_messages[0] missing 'role' key: {list(jittered_messages[0].keys())}"
        )
        train_schema_format_counts[schema_fmt] = train_schema_format_counts.get(schema_fmt, 0) + 1

        if response_only:
            try:
                packed = tokenize_conversation(
                    jittered_messages,
                    tokenizer,
                    tools=jittered_tools,
                    chat_template=chat_template,
                )
            except Exception as e:
                log.warning("Skipping train example: tokenization failed: %s", e)
                train_skipped_errors += 1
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
        train_token_lengths_by_format.setdefault(schema_fmt, []).append(seq_len)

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
                    "Dropping train example: cannot shorten to %d tokens "
                    "(original %d tokens, %d turns)",
                    max_seq_length,
                    seq_len,
                    len(jittered_messages),
                )
                train_skipped_overlong += 1
                train_truncation_by_format[schema_fmt] = train_truncation_by_format.get(schema_fmt, 0) + 1
                continue

            n_dropped = len(jittered_messages) - len(trimmed)
            if n_dropped > 0:
                train_n_truncated += 1
                train_truncation_by_format[schema_fmt] = train_truncation_by_format.get(schema_fmt, 0) + 1
                # Track whether ToolACE reinjection cycles survived truncation.
                if row.get("source_dataset") == "toolace":
                    train_toolace_total[0] += 1
                    before = _count_reinjection_cycles(jittered_messages)
                    after = _count_reinjection_cycles(trimmed)
                    if after < before:
                        train_toolace_reinjection_lost[0] += 1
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
                    train_skipped_errors += 1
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
                train_skipped_overlong += 1
                continue

        # Track assistant fraction for retrieval-pressure analysis.
        if "assistant_mask" in packed:
            total = len(packed["assistant_mask"])
            n_asst = sum(packed["assistant_mask"])
            if total > 0:
                asst_fractions.append(n_asst / total)

        train_records.append({
            "input_ids": packed["input_ids"],
            "attention_mask": packed["attention_mask"],
            "labels": packed["labels"],
        })

    # --- Tokenize val rows (no dropout, no schema jitter RNG consumption) ---
    val_records = []
    for row in val_rows_actual:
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
                log.warning("Skipping val example: tokenization failed: %s", e)
                continue
        else:
            text = tokenizer.apply_chat_template(
                messages,
                tools=tools,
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

        val_records.append({
            "input_ids": packed["input_ids"],
            "attention_mask": packed["attention_mask"],
            "labels": packed["labels"],
        })

    log.info("Train: %d records / val: %d records",
             len(train_records), len(val_records))

    # --- Logging summary (train diagnostics) ---
    if train_n_truncated:
        log.info(
            "Turn-aware truncation applied to %d/%d train examples",
            train_n_truncated,
            len(train_rows_actual),
        )
    if train_skipped_overlong:
        log.warning(
            "Dropped %d/%d train examples that could not fit in %d tokens",
            train_skipped_overlong,
            len(train_rows_actual),
            max_seq_length,
        )
    if train_skipped_errors:
        log.warning("Dropped %d train examples due to tokenization errors", train_skipped_errors)

    # ToolACE truncation summary (train only)
    if train_toolace_total[0] > 0:
        pct_lost = 100.0 * train_toolace_reinjection_lost[0] / train_toolace_total[0]
        log.info(
            "ToolACE truncation: %d rows truncated, %d lost reinjection cycles (%.1f%%)",
            train_toolace_total[0],
            train_toolace_reinjection_lost[0],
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
        train_schema_format_counts,
        train_token_lengths_by_format,
        train_truncation_by_format,
        log,
    )
    log.info(
        "Negative-constraint candidates tagged: %d/%d (%.1f%%)",
        negative_constraint_candidates,
        len(train_rows_actual),
        100.0 * negative_constraint_candidates / max(1, len(train_rows_actual)),
    )

    if schema_dropout_prob > 0:
        log.info("Schema dropout enabled at p=%.2f (train only)", schema_dropout_prob)

    return _to_dataset(train_records), _to_dataset(val_records)


def _to_dataset(records: list[dict]) -> Dataset:
    if not records:
        return Dataset.from_dict({"input_ids": [], "attention_mask": [], "labels": []})
    return Dataset.from_dict({
        "input_ids": [r["input_ids"] for r in records],
        "attention_mask": [r["attention_mask"] for r in records],
        "labels": [r["labels"] for r in records],
    })
