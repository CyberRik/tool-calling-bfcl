"""Robust JSON extraction from possibly-noisy model output.

Real-world model outputs are rarely pure JSON, even when we ask nicely. We
need to handle:
  - Code fences:  ```json {...} ```
  - Leading prose: "Sure! Here's the call: {...}"
  - Qwen-style tags: "<tool_call>{...}</tool_call>"
  - Multiple calls in one response

This module is the SINGLE place where parsing tolerance lives. Everything
downstream operates on the already-extracted Python dicts.

Return contract:
  parse_tool_calls(text) -> list[ToolCallCandidate]

A ToolCallCandidate carries both the parsed structure (or None on failure)
and the raw substring that produced it, so failure_analysis can attribute
mistakes back to the source span.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


# Patterns we try, in order. The first that yields any successful parse
# wins; we don't blend strategies because that's how you ship inconsistent
# behavior across model versions.
_QWEN_TAG = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


@dataclass
class ToolCallCandidate:
    """A possibly-valid tool call extracted from model output."""

    raw_span: str                 # the exact substring we parsed from
    parsed: dict | None           # {"name": ..., "arguments": dict|str} or None
    error: str | None = None      # parse error message if parsed is None


def parse_tool_calls(text: str) -> list[ToolCallCandidate]:
    """Extract zero or more tool calls from a model output string.

    Strategy:
      1. Qwen-style <tool_call> tags.
      2. Markdown ```json fenced blocks.
      3. A bare JSON object/array spanning the whole output.

    Each candidate is independently parsed; later validation decides which
    are usable.
    """
    candidates: list[ToolCallCandidate] = []

    for m in _QWEN_TAG.finditer(text):
        candidates.extend(_parse_blob(m.group(1)))
    if candidates:
        return candidates

    for m in _FENCED.finditer(text):
        candidates.extend(_parse_blob(m.group(1)))
    if candidates:
        return candidates

    # Last resort: try the whole string as JSON (after trimming prose).
    trimmed = _trim_to_json(text)
    if trimmed:
        candidates.extend(_parse_blob(trimmed))

    return candidates


def _parse_blob(blob: str) -> list[ToolCallCandidate]:
    """Parse a single blob that might be one object or an array of objects."""
    blob = blob.strip()
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError as e:
        return [ToolCallCandidate(raw_span=blob, parsed=None, error=e.msg)]

    if isinstance(obj, list):
        return [_normalize(item, blob) for item in obj]
    return [_normalize(obj, blob)]


def _normalize(obj: Any, raw_span: str) -> ToolCallCandidate:
    """Reshape a parsed dict into the {name, arguments} canonical form."""
    if not isinstance(obj, dict):
        return ToolCallCandidate(raw_span=raw_span, parsed=None,
                                 error=f"expected dict, got {type(obj).__name__}")

    # Accept several common spellings:
    #   {"name": ..., "arguments": ...}
    #   {"function": {"name": ..., "arguments": ...}}
    #   {"tool": ..., "args": ...}
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]

    name = obj.get("name") or obj.get("tool") or obj.get("function_name")
    args = obj.get("arguments")
    if args is None:
        args = obj.get("args") or obj.get("parameters") or {}

    if name is None:
        return ToolCallCandidate(raw_span=raw_span, parsed=None,
                                 error="missing tool name")

    # Normalize arguments to a dict (some models emit it as a JSON string).
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as e:
            return ToolCallCandidate(raw_span=raw_span, parsed=None,
                                     error=f"arguments not valid JSON: {e.msg}")

    return ToolCallCandidate(
        raw_span=raw_span,
        parsed={"name": name, "arguments": args},
    )


def _trim_to_json(text: str) -> str | None:
    """Greedy heuristic to find the largest JSON-shaped substring.

    Returns None if no plausible candidate exists. We deliberately keep
    this very simple — overly clever heuristics misbehave more often than
    they help.
    """
    first = min(
        (i for i in [text.find("{"), text.find("[")] if i >= 0),
        default=-1,
    )
    if first == -1:
        return None
    last = max(text.rfind("}"), text.rfind("]"))
    if last <= first:
        # Opener found but no closer — return the fragment so _parse_blob
        # can attempt the parse and produce an error candidate rather than
        # silently dropping the input.
        return text[first:]
    return text[first : last + 1]
