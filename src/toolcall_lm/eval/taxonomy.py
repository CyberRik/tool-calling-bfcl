"""Failure Taxonomy V2 — structured failure categories for tool-calling evaluation.

Design principles
-----------------
* Categories are string-valued (FailureCategory(str, Enum)) so they round-trip
  through JSON without a custom decoder.
* FailureRecord is a lightweight dataclass — no heavy dependencies.
* V1 compatibility: every V2 category maps back to at most one V1 string via
  v1_category().  records_to_v1_categories() lets _classify_row() keep returning
  list[str] unchanged.
* Future-compatible stubs (TRAJECTORY_COLLAPSE, INSTRUCTION_DILUTION) are
  declared now so taxonomy consumers can reference them before the full analysis
  layer is built.

Typical usage
-------------
    from toolcall_lm.eval.taxonomy import FailureCategory, FailureRecord

    record = FailureRecord(
        category=FailureCategory.TOOL_HALLUCINATION,
        tool_name="nonexistent_fn",
        detail="tool 'nonexistent_fn' is not in the available tools",
    )
    record.v1_category  # -> "wrong_tool"
    record.to_dict()    # -> plain dict, JSON-safe
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Category enum
# ---------------------------------------------------------------------------

class FailureCategory(str, Enum):
    """Canonical failure categories for a single tool-call evaluation example.

    Grouped by the layer at which the failure manifests.

    Parser-layer (model output was not parseable as a tool call):
        MALFORMED_JSON     - A JSON blob was found but json.loads failed.
        PARTIAL_JSON       - JSON appears truncated: opener without matching closer,
                             or parse error very late in the string (suggests EOS
                             or max_tokens cutoff mid-JSON).
        NO_TOOL_CALL       - Model produced text but no JSON-shaped blob at all.
        PARSER_EXCEPTION   - Unexpected exception during extraction/normalization.

    Schema / semantic (output parsed but was semantically wrong):
        WRONG_TOOL         - Called a tool that exists in the available list but
                             was not the expected one for this example.
        TOOL_HALLUCINATION - Called a tool name not in the available list at all.
        ARGUMENT_DRIFT     - Provided arguments not declared in the tool schema
                             (hallucinated parameters).
        MISSING_ARGUMENTS  - Omitted one or more required parameters.
        TYPE_MISMATCH      - Argument value type does not match the JSON Schema type.
        FORMAT_DRIFT       - Output format violated expectations (unnecessary prose,
                             wrong wrapper format, non-JSON encoding).

    Behavioral / decision (model made the wrong high-level decision):
        EOS_BAILOUT        - Generation stopped at EOS mid-JSON (signalled by
                             ChatResult.has_unterminated_tool_call).
        SHOULD_HAVE_CLARIFIED - Called a tool when the expected action was a
                                clarifying question.
        SHOULD_HAVE_REFUSED   - Called a tool when the expected action was refusal.

    Future-compatible stubs (not yet fully implemented):
        TRAJECTORY_COLLAPSE  - Multi-turn: model abandoned a valid trajectory.
                               Placeholder for trajectory-level analysis.
        INSTRUCTION_DILUTION - Long-context: instruction forgotten under retrieval
                               pressure.  Placeholder.

    Fallback:
        UNKNOWN            - Could not be classified into any above category.
    """

    # Parser-layer
    MALFORMED_JSON = "malformed_json"
    PARTIAL_JSON = "partial_json"
    NO_TOOL_CALL = "no_tool_call"
    PARSER_EXCEPTION = "parser_exception"

    # Schema / semantic
    WRONG_TOOL = "wrong_tool"
    TOOL_HALLUCINATION = "tool_hallucination"
    ARGUMENT_DRIFT = "argument_drift"
    MISSING_ARGUMENTS = "missing_arguments"
    TYPE_MISMATCH = "type_mismatch"
    FORMAT_DRIFT = "format_drift"

    # Behavioral / decision
    EOS_BAILOUT = "eos_bailout"
    SHOULD_HAVE_CLARIFIED = "should_have_clarified"
    SHOULD_HAVE_REFUSED = "should_have_refused"

    # Future-compatible stubs
    TRAJECTORY_COLLAPSE = "trajectory_collapse"
    INSTRUCTION_DILUTION = "instruction_dilution"

    # Fallback
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# V1 ↔ V2 mappings
# ---------------------------------------------------------------------------

# V1 string -> closest V2 category.
_V1_TO_V2: dict[str, FailureCategory] = {
    "invalid_json":           FailureCategory.MALFORMED_JSON,
    "wrong_tool":             FailureCategory.WRONG_TOOL,
    "missing_arguments":      FailureCategory.MISSING_ARGUMENTS,
    "hallucinated_arguments": FailureCategory.ARGUMENT_DRIFT,
    "unnecessary_prose":      FailureCategory.FORMAT_DRIFT,
    "should_have_clarified":  FailureCategory.SHOULD_HAVE_CLARIFIED,
    "should_have_refused":    FailureCategory.SHOULD_HAVE_REFUSED,
    # from tool_call_validator
    "type_mismatch":          FailureCategory.TYPE_MISMATCH,
}

# V2 categories that collapse back to "invalid_json" in V1 counters.
_INVALID_JSON_COMPAT = frozenset({
    FailureCategory.MALFORMED_JSON,
    FailureCategory.PARTIAL_JSON,
    FailureCategory.PARSER_EXCEPTION,
})

# V2 categories that collapse back to "wrong_tool" in V1 counters.
_WRONG_TOOL_COMPAT = frozenset({
    FailureCategory.WRONG_TOOL,
    FailureCategory.TOOL_HALLUCINATION,
})

# V2 categories that collapse back to "hallucinated_arguments" in V1 counters.
_HALLUCINATED_ARGS_COMPAT = frozenset({
    FailureCategory.ARGUMENT_DRIFT,
})


def v1_category(cat: FailureCategory) -> str:
    """Return the closest V1 string category for backwards-compatible counters.

    This is used to maintain the existing ``by_category`` dict shape in
    failure_analysis.json so that compare_runs.py and other consumers of the
    old format continue to work without modification.
    """
    if cat in _INVALID_JSON_COMPAT:
        return "invalid_json"
    if cat in _WRONG_TOOL_COMPAT:
        return "wrong_tool"
    if cat in _HALLUCINATED_ARGS_COMPAT:
        return "hallucinated_arguments"
    return cat.value


def v2_category(v1: str) -> FailureCategory:
    """Convert a V1 string category to the best V2 FailureCategory.

    Unknown strings fall back to UNKNOWN.
    """
    return _V1_TO_V2.get(v1, FailureCategory.UNKNOWN)


# ---------------------------------------------------------------------------
# FailureRecord dataclass
# ---------------------------------------------------------------------------

@dataclass
class FailureRecord:
    """Structured record for a single failure classification.

    One example (row) can produce multiple FailureRecords when several things
    are wrong simultaneously (e.g. wrong tool AND missing argument).

    Attributes
    ----------
    category : FailureCategory
        Primary V2 failure category.
    detail : str | None
        Human-readable context (mirrors the ValidationResult.messages entry
        or parser error string that triggered this record).
    tool_name : str | None
        For tool-level failures: the tool name involved.
        TOOL_HALLUCINATION -> the hallucinated (non-existent) name.
        WRONG_TOOL         -> the incorrectly called (but existing) name.
        Other              -> None unless the failure is tool-specific.
    field_path : str | None
        For schema failures: dot-separated path to the failing argument field
        (e.g. "location.city").  None for non-schema failures.
    parser_strategy : str | None
        For parser-layer failures: which extraction strategy was active
        (qwen_tag | fenced_block | bare_json).  None for post-parse failures.
    """

    category: FailureCategory
    detail: str | None = None
    tool_name: str | None = None
    field_path: str | None = None
    parser_strategy: str | None = None

    @property
    def v1_category(self) -> str:
        """Backwards-compatible V1 category string for this record."""
        return v1_category(self.category)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict suitable for JSON output."""
        return {
            "category": self.category.value,
            "detail": self.detail,
            "tool_name": self.tool_name,
            "field_path": self.field_path,
            "parser_strategy": self.parser_strategy,
            "v1_category": self.v1_category,
        }


# ---------------------------------------------------------------------------
# Helpers for converting between list[FailureRecord] and list[str]
# ---------------------------------------------------------------------------

def records_to_v1_categories(records: list[FailureRecord]) -> list[str]:
    """Convert a list of FailureRecords to deduplicated V1 category strings.

    Preserves insertion order (first occurrence wins for dedup).  Used inside
    _classify_row() to preserve its existing list[str] return contract.
    """
    seen: list[str] = []
    for r in records:
        v1 = r.v1_category
        if v1 not in seen:
            seen.append(v1)
    return seen


def records_to_v2_counter(records: list[FailureRecord]) -> dict[str, int]:
    """Build a {category_value: count} dict from a list of FailureRecords.

    Used to populate the ``taxonomy_v2.by_v2_category`` section of the
    analyze_results() report.
    """
    counter: dict[str, int] = {}
    for r in records:
        k = r.category.value
        counter[k] = counter.get(k, 0) + 1
    return counter
