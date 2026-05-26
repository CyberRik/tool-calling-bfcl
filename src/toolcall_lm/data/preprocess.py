"""Raw training data -> unified, validated JSONL.

Input contract: a directory of .jsonl files where each line is *something
roughly OpenAI-shaped*. We accept several common variants and normalize them
to the unified schema in `schema.py`.

If your raw data is in a totally different shape (e.g. ShareGPT, ToolBench,
xLAM), add a new `_convert_<name>` function and dispatch in `_normalize_row`.
The dispatch is intentionally simple: read the first key your data uses.

Run via: `python scripts/preprocess_data.py --config configs/base.yaml`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ..utils.io import read_jsonl, write_jsonl
from ..utils.logging import get_logger
from .schema import Example, validate_example

log = get_logger(__name__)


def preprocess_directory(input_dir: Path, output_path: Path) -> dict:
    """Walk a directory of raw JSONL files, normalize, validate, write one file.

    Returns a small stats dict the caller can log.
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)

    files = sorted(input_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl files in {input_dir}")

    stats = {"files": len(files), "total_in": 0, "kept": 0, "rejected": 0,
             "rejection_reasons": {}}

    def stream() -> Iterable[dict]:
        for f in files:
            log.info("Reading %s", f)
            for row in read_jsonl(f):
                stats["total_in"] += 1
                try:
                    norm = _normalize_row(row)
                    example = validate_example(norm)
                    stats["kept"] += 1
                    yield example.model_dump(exclude_none=True)
                except ValueError as e:
                    stats["rejected"] += 1
                    reason = _short_reason(str(e))
                    stats["rejection_reasons"][reason] = (
                        stats["rejection_reasons"].get(reason, 0) + 1
                    )

    n = write_jsonl(output_path, stream())
    log.info("Wrote %d examples to %s", n, output_path)
    log.info("Stats: %s", stats)
    return stats


def _normalize_row(row: dict) -> dict:
    """Dispatch to a converter based on observed shape.

    Add new converters here when you add new data sources. Keep the dispatch
    explicit — heuristics that look smart almost always misclassify edge cases.
    """
    if "messages" in row and "tools" in row:
        return _convert_openai_chat(row)
    if "conversations" in row:
        return _convert_sharegpt(row)
    if "instruction" in row and "output" in row:
        return _convert_alpaca_toolcall(row)
    raise ValueError(f"Unknown raw schema (keys: {sorted(row.keys())})")


# ---------------------------------------------------------------------------
# Converters. Each takes a raw dict, returns a dict in the unified schema.
# Keep them stateless — easier to test, easier to mix.
# ---------------------------------------------------------------------------


def _convert_openai_chat(row: dict) -> dict:
    """Already in our schema; pass through with minor cleaning.

    The OpenAI Chat Completion schema is essentially what we use, so the
    conversion is mostly: drop unknown keys, ensure tool_calls.arguments is
    a string (some sources emit it as a dict).
    """
    out_messages = []
    for m in row["messages"]:
        msg = {"role": m["role"]}
        if "content" in m and m["content"] is not None:
            msg["content"] = m["content"]
        if "tool_calls" in m and m["tool_calls"]:
            msg["tool_calls"] = []
            for tc in m["tool_calls"]:
                fn = tc["function"]
                args = fn.get("arguments", "{}")
                if isinstance(args, dict):
                    args = json.dumps(args, ensure_ascii=False)
                msg["tool_calls"].append({
                    "id": tc.get("id", ""),
                    "type": "function",
                    "function": {"name": fn["name"], "arguments": args},
                })
        if m.get("tool_call_id"):
            msg["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            msg["name"] = m["name"]
        out_messages.append(msg)
    return {"tools": row.get("tools", []), "messages": out_messages}


def _convert_sharegpt(row: dict) -> dict:
    """ShareGPT 'conversations' list -> messages. Tools rarely present."""
    role_map = {"human": "user", "gpt": "assistant", "system": "system",
                "tool": "tool", "function": "tool"}
    messages = []
    for turn in row["conversations"]:
        role = role_map.get(turn["from"], turn["from"])
        messages.append({"role": role, "content": turn["value"]})
    return {"tools": row.get("tools", []), "messages": messages}


def _convert_alpaca_toolcall(row: dict) -> dict:
    """Alpaca-ish: instruction/input/output, tool call in output as JSON.

    We accept either:
      output: '{"name": "fn", "arguments": {...}}'    (single tool call)
      output: 'plain text'                            (no tool call)
    """
    user_text = row["instruction"]
    if "input" in row and row["input"]:
        user_text += "\n\n" + row["input"]

    out_text = row["output"].strip()
    assistant_msg: dict[str, Any] = {"role": "assistant"}
    try:
        parsed = json.loads(out_text)
        if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
            args = parsed["arguments"]
            if isinstance(args, dict):
                args = json.dumps(args, ensure_ascii=False)
            assistant_msg["tool_calls"] = [{
                "id": "call_0",
                "type": "function",
                "function": {"name": parsed["name"], "arguments": args},
            }]
        else:
            assistant_msg["content"] = out_text
    except json.JSONDecodeError:
        assistant_msg["content"] = out_text

    return {
        "tools": row.get("tools", []),
        "messages": [
            {"role": "user", "content": user_text},
            assistant_msg,
        ],
    }


def _short_reason(msg: str) -> str:
    """Squeeze a long validation error into a one-line bucket for stats."""
    first_line = msg.strip().splitlines()[0]
    return first_line[:120]
