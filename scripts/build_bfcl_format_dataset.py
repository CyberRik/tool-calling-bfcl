"""Build BFCL-compatible training dataset.

Reads existing processed train.jsonl, converts every row to BFCL format
(assistant content uses "[func(param=val)]" strings instead of tool_calls),
injects turn-completion signals, adds synthetic completion examples, and
writes the result to data/train/processed/train_bfcl.jsonl.

Also produces data/debug_bfcl_style_100.jsonl — 100 representative samples
for dry-run verification.

Usage:
    cd <repo root>
    python scripts/build_bfcl_format_dataset.py [--input PATH] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Repo root bootstrap
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from toolcall_lm.data.bfcl_format import (
    convert_row_to_bfcl_format,
    generate_completion_signal_rows,
    make_synthetic_completion_examples,
    validate_bfcl_content,
    TURN_COMPLETION_SIGNAL,
)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _stats(rows: list[dict]) -> dict:
    total = len(rows)
    has_tool_call_content = 0
    has_tool_result = 0
    has_completion_signal = 0
    has_xml_format = 0
    multi_turn = 0
    source_counts: dict[str, int] = {}

    for row in rows:
        msgs = row.get("messages", [])
        roles = [m.get("role") for m in msgs]
        src = row.get("source_dataset", "unknown")
        source_counts[src] = source_counts.get(src, 0) + 1

        has_tc = False
        has_tr = False
        has_cs = False
        has_xml = False
        user_count = 0

        for m in msgs:
            role = m.get("role")
            content = m.get("content", "") or ""
            if role == "assistant":
                if content.strip().startswith("[") and content.strip() != "[]":
                    has_tc = True
                if content.strip() == TURN_COMPLETION_SIGNAL:
                    has_cs = True
                if "<tool_call>" in content:
                    has_xml = True
            elif role == "tool":
                has_tr = True
            elif role == "user":
                user_count += 1

        if has_tc:
            has_tool_call_content += 1
        if has_tr:
            has_tool_result += 1
        if has_cs:
            has_completion_signal += 1
        if has_xml:
            has_xml_format += 1
        if user_count > 1:
            multi_turn += 1

    return {
        "total": total,
        "has_tool_call_content": has_tool_call_content,
        "has_tool_result": has_tool_result,
        "has_completion_signal": has_completion_signal,
        "has_xml_format": has_xml_format,
        "multi_turn_episodes": multi_turn,
        "source_breakdown": source_counts,
    }


def show_before_after(orig_rows: list[dict], bfcl_rows: list[dict], n: int = 20) -> None:
    """Print n before/after pairs to verify the conversion."""
    log.info("=" * 70)
    log.info("BEFORE/AFTER CONVERSION EXAMPLES (showing %d)", n)
    log.info("=" * 70)

    shown = 0
    for orig, bfcl in zip(orig_rows, bfcl_rows):
        if shown >= n:
            break

        # Find assistant messages with tool calls in original
        for orig_msg in orig.get("messages", []):
            if orig_msg.get("role") == "assistant" and orig_msg.get("tool_calls"):
                # Find corresponding bfcl message
                for bfcl_msg in bfcl.get("messages", []):
                    if bfcl_msg.get("role") == "assistant" and bfcl_msg.get("content"):
                        content = bfcl_msg["content"]
                        log.info("--- Example %d ---", shown + 1)
                        tc = orig_msg["tool_calls"][0]["function"]
                        log.info("  BEFORE (tool_calls): name=%s args=%s",
                                 tc.get("name"), tc.get("arguments", "")[:80])
                        log.info("  AFTER  (content):    %s", content[:120])
                        shown += 1
                        break
                if shown <= (shown - 1) + 1:
                    break

        if shown == 0:
            # Try content-already-bfcl rows
            for bfcl_msg in bfcl.get("messages", []):
                if bfcl_msg.get("role") == "assistant":
                    content = bfcl_msg.get("content", "")
                    if content and content.strip().startswith("["):
                        log.info("--- Example %d (already BFCL) ---", shown + 1)
                        log.info("  content: %s", content[:120])
                        shown += 1
                        break


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BFCL-format training dataset")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/train/processed/train.jsonl"),
        help="Processed training JSONL (default: data/train/processed/train.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/train/processed/train_bfcl.jsonl"),
        help="Output BFCL-format JSONL (default: data/train/processed/train_bfcl.jsonl)",
    )
    parser.add_argument(
        "--debug-output",
        type=Path,
        default=Path("data/debug_bfcl_style_100.jsonl"),
        help="100-sample debug JSONL for dry-run verification",
    )
    parser.add_argument(
        "--synthetic-completion-n", type=int, default=500,
        help="Number of synthetic completion-signal examples to add (default: 500)",
    )
    parser.add_argument(
        "--max-completion-signal-rows", type=int, default=2000,
        help="Max real completion-signal rows derived from multi-turn data",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load original processed data
    # -------------------------------------------------------------------------
    log.info("Loading original train.jsonl from %s", args.input)
    orig_rows = _read_jsonl(args.input)
    log.info("Loaded %d rows", len(orig_rows))

    # -------------------------------------------------------------------------
    # Convert to BFCL format
    # -------------------------------------------------------------------------
    log.info("Converting to BFCL format...")
    bfcl_rows: list[dict] = []
    skipped = 0
    for row in orig_rows:
        try:
            converted = convert_row_to_bfcl_format(row)
            bfcl_rows.append(converted)
        except Exception as e:
            log.warning("Skipping row: %s", e)
            skipped += 1

    log.info("Converted %d rows (%d skipped)", len(bfcl_rows), skipped)

    # Filter rows where assistant tool-call messages fail BFCL validation.
    # This catches non-standard bracket formats that couldn't be re-parsed.
    from toolcall_lm.data.bfcl_format import validate_bfcl_content, TURN_COMPLETION_SIGNAL
    filtered_bfcl_rows = []
    filter_dropped = 0
    for row in bfcl_rows:
        bad = False
        for msg in row.get("messages", []):
            if msg.get("role") != "assistant":
                continue
            c = (msg.get("content") or "").strip()
            if c and c.startswith("[") and c != TURN_COMPLETION_SIGNAL:
                errs = validate_bfcl_content(c)
                if errs:
                    bad = True
                    break
        if bad:
            filter_dropped += 1
        else:
            filtered_bfcl_rows.append(row)
    bfcl_rows = filtered_bfcl_rows
    if filter_dropped:
        log.info("Filtered %d rows with non-parseable bracket content", filter_dropped)

    # Show before/after examples
    show_before_after(orig_rows, bfcl_rows, n=20)

    # -------------------------------------------------------------------------
    # Generate completion-signal rows (Fix 3)
    # -------------------------------------------------------------------------
    log.info("Generating turn-completion signal rows from multi-turn data...")
    completion_rows = generate_completion_signal_rows(
        bfcl_rows, max_rows=args.max_completion_signal_rows
    )
    log.info("Generated %d completion-signal rows from real multi-turn data", len(completion_rows))

    log.info("Generating %d synthetic completion examples...", args.synthetic_completion_n)
    synthetic_rows = make_synthetic_completion_examples(n=args.synthetic_completion_n)
    log.info("Generated %d synthetic completion examples", len(synthetic_rows))

    # -------------------------------------------------------------------------
    # Blend and shuffle
    # -------------------------------------------------------------------------
    all_rows = bfcl_rows + completion_rows + synthetic_rows
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    log.info("Total blended rows: %d", len(all_rows))

    # -------------------------------------------------------------------------
    # Dataset statistics
    # -------------------------------------------------------------------------
    stats = _stats(all_rows)
    log.info("=" * 60)
    log.info("DATASET STATISTICS:")
    log.info("  Total samples:                  %d", stats["total"])
    log.info("  With BFCL tool-call content:    %d", stats["has_tool_call_content"])
    log.info("  With tool results:              %d", stats["has_tool_result"])
    log.info("  With completion signals ([])):  %d", stats["has_completion_signal"])
    log.info("  With XML <tool_call> (BAD):     %d", stats["has_xml_format"])
    log.info("  Multi-turn episodes:            %d", stats["multi_turn_episodes"])
    log.info("  Source breakdown:")
    for src, cnt in sorted(stats["source_breakdown"].items(), key=lambda x: -x[1]):
        log.info("    %-30s %d", src, cnt)
    log.info("=" * 60)

    if stats["has_xml_format"] > 0:
        log.warning("WARNING: %d rows still contain <tool_call> XML! Investigate.",
                    stats["has_xml_format"])

    # -------------------------------------------------------------------------
    # Write output
    # -------------------------------------------------------------------------
    n_written = _write_jsonl(args.output, all_rows)
    log.info("Wrote %d rows to %s", n_written, args.output)

    # -------------------------------------------------------------------------
    # Debug dataset (100 samples)
    # -------------------------------------------------------------------------
    debug_rows = all_rows[:100]
    _write_jsonl(args.debug_output, debug_rows)
    log.info("Wrote %d debug rows to %s", len(debug_rows), args.debug_output)

    log.info("DONE. Dataset ready at %s", args.output)


if __name__ == "__main__":
    main()
