"""Validate a BFCL-format training dataset.

Checks each assistant message for:
  - Malformed BFCL call syntax
  - Unmatched brackets
  - Invalid function names
  - Empty tool call content
  - XML <tool_call> tags (training/eval format mismatch)
  - Assistant messages that should be tool calls but aren't

Usage:
    python scripts/validate_bfcl_dataset.py --input data/train/processed/train_bfcl.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from toolcall_lm.data.bfcl_format import validate_bfcl_content, TURN_COMPLETION_SIGNAL


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def validate_dataset(rows: list[dict]) -> dict:
    """Run validation over all rows. Returns a report dict."""
    error_counts: dict[str, int] = defaultdict(int)
    error_examples: dict[str, list] = defaultdict(list)
    MAX_EXAMPLES = 5

    total_rows = len(rows)
    total_asst_messages = 0
    valid_bfcl_calls = 0
    completion_signals = 0
    plain_text = 0
    empty_content = 0
    xml_detected = 0
    no_asst_in_row = 0

    rows_with_errors: list[int] = []

    for row_idx, row in enumerate(rows):
        messages = row.get("messages", [])
        has_asst = False

        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            has_asst = True
            total_asst_messages += 1
            content = msg.get("content") or ""
            s = content.strip()

            # Check for tool_calls field (should not exist in BFCL format)
            if msg.get("tool_calls"):
                err = "has_tool_calls_field"
                error_counts[err] += 1
                if len(error_examples[err]) < MAX_EXAMPLES:
                    error_examples[err].append({"row": row_idx, "content": s[:100]})
                if row_idx not in rows_with_errors:
                    rows_with_errors.append(row_idx)
                continue

            if not s:
                empty_content += 1
                continue

            if s == TURN_COMPLETION_SIGNAL:
                completion_signals += 1
                continue

            if s.startswith("["):
                errors = validate_bfcl_content(s)
                if errors:
                    for err in errors:
                        error_counts[err] += 1
                        if len(error_examples[err]) < MAX_EXAMPLES:
                            error_examples[err].append({"row": row_idx, "content": s[:120]})
                    if row_idx not in rows_with_errors:
                        rows_with_errors.append(row_idx)
                    if "xml_tool_call_tag_present" in errors:
                        xml_detected += 1
                else:
                    valid_bfcl_calls += 1
            else:
                # Plain text (natural language) - acceptable for post-tool responses
                plain_text += 1
                if "<tool_call>" in s:
                    xml_detected += 1
                    err = "xml_in_plain_text"
                    error_counts[err] += 1
                    if len(error_examples[err]) < MAX_EXAMPLES:
                        error_examples[err].append({"row": row_idx, "content": s[:120]})
                    if row_idx not in rows_with_errors:
                        rows_with_errors.append(row_idx)

        if not has_asst:
            no_asst_in_row += 1

    report = {
        "total_rows": total_rows,
        "total_assistant_messages": total_asst_messages,
        "valid_bfcl_calls": valid_bfcl_calls,
        "completion_signals": completion_signals,
        "plain_text_messages": plain_text,
        "empty_content": empty_content,
        "xml_format_detected": xml_detected,
        "rows_with_no_assistant": no_asst_in_row,
        "rows_with_errors": len(rows_with_errors),
        "error_counts": dict(error_counts),
        "error_examples": {k: v for k, v in error_examples.items()},
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate BFCL-format training dataset")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/train/processed/train_bfcl.jsonl"),
    )
    parser.add_argument("--show-examples", type=int, default=3,
                        help="Number of error examples to show per type")
    args = parser.parse_args()

    log.info("Loading %s ...", args.input)
    rows = _read_jsonl(args.input)
    log.info("Loaded %d rows", len(rows))

    report = validate_dataset(rows)

    log.info("=" * 60)
    log.info("VALIDATION REPORT")
    log.info("=" * 60)
    log.info("  Total rows:                %d", report["total_rows"])
    log.info("  Total assistant messages:  %d", report["total_assistant_messages"])
    log.info("  Valid BFCL [func()] calls: %d  (%.1f%%)",
             report["valid_bfcl_calls"],
             100.0 * report["valid_bfcl_calls"] / max(1, report["total_assistant_messages"]))
    log.info("  Completion signals []:     %d  (%.1f%%)",
             report["completion_signals"],
             100.0 * report["completion_signals"] / max(1, report["total_assistant_messages"]))
    log.info("  Plain text (acceptable):   %d  (%.1f%%)",
             report["plain_text_messages"],
             100.0 * report["plain_text_messages"] / max(1, report["total_assistant_messages"]))
    log.info("  Empty content:             %d", report["empty_content"])
    log.info("  XML <tool_call> detected:  %d  <-- MUST BE 0", report["xml_format_detected"])
    log.info("  Rows missing assistant:    %d", report["rows_with_no_assistant"])
    log.info("  Rows with errors:          %d", report["rows_with_errors"])

    if report["error_counts"]:
        log.info("  Error breakdown:")
        for err, cnt in sorted(report["error_counts"].items(), key=lambda x: -x[1]):
            log.info("    %-40s %d", err, cnt)
        log.info("  Error examples:")
        for err, examples in list(report["error_examples"].items())[:args.show_examples]:
            log.info("    %s:", err)
            for ex in examples[:2]:
                log.info("      row=%d content=%r", ex["row"], ex.get("content", "")[:80])
    else:
        log.info("  No errors found!")

    log.info("=" * 60)

    passed = (
        report["xml_format_detected"] == 0
        and report["rows_with_errors"] == 0
        and report["valid_bfcl_calls"] > 0
    )
    if passed:
        log.info("VALIDATION PASSED")
        sys.exit(0)
    else:
        log.error("VALIDATION FAILED — see errors above")
        sys.exit(1)


if __name__ == "__main__":
    main()
