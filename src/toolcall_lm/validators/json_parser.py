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

V2 parser observability fields (all optional, default None):
  strategy_used  — which extraction strategy succeeded or was active when
                   the failure occurred (STRATEGY_* constants below).
  failure_type   — fine-grained parse failure type (PARSER_FAILURE_* constants).
  parser_stage   — stage at which parsing stopped (STAGE_* constants).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# V2 parser observability constants
# ---------------------------------------------------------------------------

# Extraction strategy identifiers
STRATEGY_QWEN_TAG     = "qwen_tag"      # matched <tool_call>…</tool_call>
STRATEGY_FENCED_BLOCK = "fenced_block"  # matched ```json … ``` fences
STRATEGY_BARE_JSON    = "bare_json"     # matched trimmed bare JSON span

# Fine-grained failure types (populated on ToolCallCandidate.failure_type)
PARSER_FAILURE_MALFORMED_JSON  = "malformed_json"      # json.loads failed, not truncated
PARSER_FAILURE_PARTIAL_JSON    = "partial_json"        # looks truncated (late parse error)
PARSER_FAILURE_NO_TOOL_CALL    = "no_tool_call"        # no blob found at all
PARSER_FAILURE_MISSING_NAME    = "missing_name"        # blob parsed but has no name field
PARSER_FAILURE_BAD_TYPE        = "bad_type"            # top-level value is not a dict
PARSER_FAILURE_ARGS_NOT_JSON   = "arguments_not_json"  # arguments field not valid JSON
PARSER_FAILURE_EXCEPTION       = "parser_exception"    # unexpected exception

# Parser stages (populated on ToolCallCandidate.parser_stage)
STAGE_EXTRACTION    = "extraction"    # failed before any JSON blob was found
STAGE_JSON_PARSE    = "json_parse"    # blob found but json.loads failed
STAGE_NORMALIZATION = "normalization" # JSON parsed but structure was wrong
STAGE_SUCCESS       = "success"       # fully parsed and normalized


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Patterns we try, in order. The first that yields any successful parse
# wins; we don't blend strategies because that's how you ship inconsistent
# behavior across model versions.
_QWEN_TAG = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


# ---------------------------------------------------------------------------
# ToolCallCandidate
# ---------------------------------------------------------------------------

@dataclass
class ToolCallCandidate:
    """A possibly-valid tool call extracted from model output.

    V2 fields (strategy_used, failure_type, parser_stage) are optional and
    default to None so that existing callers that construct ToolCallCandidate
    directly remain unaffected.
    """

    raw_span: str                 # the exact substring we parsed from
    parsed: dict | None           # {"name": ..., "arguments": dict|str} or None
    error: str | None = None      # parse error message if parsed is None

    # V2 parser observability — all optional, None = produced by pre-V2 code
    strategy_used: str | None = None   # STRATEGY_* constant or None
    failure_type: str | None = None    # PARSER_FAILURE_* constant or None
    parser_stage: str | None = None    # STAGE_* constant or None


def parse_tool_calls(text: str) -> list[ToolCallCandidate]:
    """Extract zero or more tool calls from a model output string.

    Strategy (tried in order; first strategy that yields any candidate wins):
      1. Qwen-style <tool_call> tags.
      2. Markdown ```json fenced blocks.
      3. A bare JSON object/array spanning the whole output.

    Each candidate is independently parsed; later validation decides which
    are usable.  V2: every returned candidate carries ``strategy_used``,
    ``failure_type``, and ``parser_stage`` metadata.
    """
    candidates: list[ToolCallCandidate] = []

    for m in _QWEN_TAG.finditer(text):
        candidates.extend(_parse_blob(m.group(1), strategy=STRATEGY_QWEN_TAG))
    if candidates:
        return candidates

    for m in _FENCED.finditer(text):
        candidates.extend(_parse_blob(m.group(1), strategy=STRATEGY_FENCED_BLOCK))
    if candidates:
        return candidates

    # Last resort: try the whole string as JSON (after trimming prose).
    trimmed = _trim_to_json(text)
    if trimmed:
        candidates.extend(_parse_blob(trimmed, strategy=STRATEGY_BARE_JSON))

    return candidates


def _parse_blob(blob: str, strategy: str | None = None) -> list[ToolCallCandidate]:
    """Parse a single blob that might be one object or an array of objects.

    V2: accepts ``strategy`` so every returned candidate knows which extraction
    path produced it.
    """
    blob = blob.strip()
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError as e:
        failure = _classify_json_error(blob, e)
        return [ToolCallCandidate(
            raw_span=blob,
            parsed=None,
            error=e.msg,
            strategy_used=strategy,
            failure_type=failure,
            parser_stage=STAGE_JSON_PARSE,
        )]

    if isinstance(obj, list):
        return [_normalize(item, blob, strategy=strategy) for item in obj]
    return [_normalize(obj, blob, strategy=strategy)]


def _classify_json_error(blob: str, e: json.JSONDecodeError) -> str:
    """Distinguish truncated (partial) JSON from genuinely malformed JSON.

    Heuristic: if the parse error position is in the last 30% of the string,
    the output likely started valid but was cut off by max_tokens or EOS.
    """
    if blob and e.pos is not None and e.pos > len(blob) * 0.70:
        return PARSER_FAILURE_PARTIAL_JSON
    return PARSER_FAILURE_MALFORMED_JSON


def _normalize(obj: Any, raw_span: str, strategy: str | None = None) -> ToolCallCandidate:
    """Reshape a parsed dict into the {name, arguments} canonical form.

    V2: accepts ``strategy`` and populates failure_type / parser_stage on any
    normalization error so callers can distinguish parse vs. structure failures.
    """
    if not isinstance(obj, dict):
        return ToolCallCandidate(
            raw_span=raw_span,
            parsed=None,
            error=f"expected dict, got {type(obj).__name__}",
            strategy_used=strategy,
            failure_type=PARSER_FAILURE_BAD_TYPE,
            parser_stage=STAGE_NORMALIZATION,
        )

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
        return ToolCallCandidate(
            raw_span=raw_span,
            parsed=None,
            error="missing tool name",
            strategy_used=strategy,
            failure_type=PARSER_FAILURE_MISSING_NAME,
            parser_stage=STAGE_NORMALIZATION,
        )

    # Normalize arguments to a dict (some models emit it as a JSON string).
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as e:
            return ToolCallCandidate(
                raw_span=raw_span,
                parsed=None,
                error=f"arguments not valid JSON: {e.msg}",
                strategy_used=strategy,
                failure_type=PARSER_FAILURE_ARGS_NOT_JSON,
                parser_stage=STAGE_NORMALIZATION,
            )

    return ToolCallCandidate(
        raw_span=raw_span,
        parsed={"name": name, "arguments": args},
        strategy_used=strategy,
        parser_stage=STAGE_SUCCESS,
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
