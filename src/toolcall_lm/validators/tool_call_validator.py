"""Validate a tool call candidate against the declared tool schemas.

We use `jsonschema` to check that the arguments conform to the function's
declared `parameters` (which is a JSON Schema object).

The validator returns a structured Result that's also used by
failure_analysis.py to categorize benchmark mistakes — keep the result
fields stable.

V2 fields added (all optional, default None):
    hallucinated_tool_name  — set when the called tool is not in the available
                              tool list at all (CATEGORY_WRONG_TOOL without a
                              match in tools).  Enables per-tool hallucination
                              frequency counting.
    normalized_tool_name    — the canonical name from the tool spec that was
                              matched (or the called name if unmatched).
    schema_failure_type     — fine-grained classification of the first schema
                              violation (missing_required | extra_argument |
                              type_error | wrong_tool_hallucinated |
                              wrong_tool_expected).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .json_parser import ToolCallCandidate

# Schema failure type constants (for ValidationResult.schema_failure_type)
SCHEMA_FAIL_HALLUCINATED_TOOL = "wrong_tool_hallucinated"  # tool not in list
SCHEMA_FAIL_WRONG_EXPECTED    = "wrong_tool_expected"       # tool exists but not expected
SCHEMA_FAIL_MISSING_REQUIRED  = "missing_required"
SCHEMA_FAIL_EXTRA_ARGUMENT    = "extra_argument"
SCHEMA_FAIL_TYPE_ERROR        = "type_error"


@dataclass
class ValidationResult:
    """Outcome of validating one tool call candidate.

    Backwards-compatible: the three V2 fields (hallucinated_tool_name,
    normalized_tool_name, schema_failure_type) default to None and are
    ignored by all pre-V2 call sites.
    """

    valid: bool
    # Diagnostic categories. Multiple may be set if the call fails several
    # ways (e.g. wrong tool + missing args).
    categories: list[str] = field(default_factory=list)
    # Human-readable messages, one per problem.
    messages: list[str] = field(default_factory=list)
    # The matched tool name if any, useful for downstream reporting.
    matched_tool: str | None = None

    # V2: semantic failure metadata
    hallucinated_tool_name: str | None = None  # name not in available tools
    normalized_tool_name: str | None = None    # canonical name from tool spec
    schema_failure_type: str | None = None     # SCHEMA_FAIL_* constant

    def add(self, category: str, message: str) -> None:
        self.categories.append(category)
        self.messages.append(message)


CATEGORY_INVALID_JSON = "invalid_json"
CATEGORY_WRONG_TOOL = "wrong_tool"
CATEGORY_MISSING_ARGS = "missing_arguments"
CATEGORY_EXTRA_ARGS = "hallucinated_arguments"
CATEGORY_TYPE_MISMATCH = "type_mismatch"


def validate_call(
    candidate: ToolCallCandidate,
    tools: list[dict],
    expected_tool_name: str | None = None,
) -> ValidationResult:
    """Validate a single candidate against the available tools.

    Args:
        candidate: output of json_parser.parse_tool_calls().
        tools: list of tool specs (OpenAI shape) the model was given.
        expected_tool_name: if you know which tool is correct for this
            example (e.g. from BFCL ground truth), pass it and we'll flag
            "wrong_tool" violations. If None, we only check schema
            conformance against whichever tool the model named.
    """
    result = ValidationResult(valid=True)

    if candidate.parsed is None:
        result.valid = False
        result.add(CATEGORY_INVALID_JSON, candidate.error or "JSON parse failure")
        return result

    name = candidate.parsed["name"]
    args = candidate.parsed["arguments"]
    result.matched_tool = name

    tool = _find_tool(name, tools)
    if tool is None:
        result.valid = False
        result.hallucinated_tool_name = name            # V2: capture the hallucinated name
        result.schema_failure_type = SCHEMA_FAIL_HALLUCINATED_TOOL  # V2
        result.add(CATEGORY_WRONG_TOOL, f"tool '{name}' is not in the available tools")
        return result

    # V2: record the canonical tool name from the spec
    result.normalized_tool_name = tool["function"]["name"]

    if expected_tool_name and name != expected_tool_name:
        result.valid = False
        if result.schema_failure_type is None:
            result.schema_failure_type = SCHEMA_FAIL_WRONG_EXPECTED  # V2
        result.add(
            CATEGORY_WRONG_TOOL,
            f"called '{name}' but expected '{expected_tool_name}'",
        )

    schema_problems = _validate_args(args, tool["function"].get("parameters", {}))
    for category, message in schema_problems:
        result.valid = False
        # V2: record the first schema failure type encountered
        if result.schema_failure_type is None:
            result.schema_failure_type = _schema_fail_type(category)
        result.add(category, message)

    return result


def _find_tool(name: str, tools: list[dict]) -> dict | None:
    for t in tools:
        fn = t["function"] if t.get("type") == "function" else t
        if fn["name"] == name:
            # Normalize so callers always get the {function: {...}} shape.
            return {"type": "function", "function": fn}
    return None


def _validate_args(args: Any, parameters: dict) -> list[tuple[str, str]]:
    """Run jsonschema validation, classify problems into our categories."""
    if not isinstance(args, dict):
        return [(CATEGORY_TYPE_MISMATCH,
                 f"arguments must be a dict, got {type(args).__name__}")]

    validator = Draft202012Validator(parameters or {"type": "object"})
    errors = sorted(validator.iter_errors(args), key=lambda e: list(e.path))
    out: list[tuple[str, str]] = []
    for err in errors:
        out.append((_classify(err), _format_error(err)))
    return out


def _classify(err: ValidationError) -> str:
    """Map a jsonschema error to one of our coarse categories."""
    if err.validator == "required":
        return CATEGORY_MISSING_ARGS
    if err.validator == "additionalProperties":
        return CATEGORY_EXTRA_ARGS
    if err.validator in ("type", "enum", "minimum", "maximum", "pattern", "format"):
        return CATEGORY_TYPE_MISMATCH
    return CATEGORY_TYPE_MISMATCH


def _format_error(err: ValidationError) -> str:
    path = ".".join(str(p) for p in err.path) or "<root>"
    return f"{path}: {err.message}"


def _schema_fail_type(category: str) -> str:
    """Map a V1 category string to the corresponding SCHEMA_FAIL_* constant."""
    if category == CATEGORY_MISSING_ARGS:
        return SCHEMA_FAIL_MISSING_REQUIRED
    if category == CATEGORY_EXTRA_ARGS:
        return SCHEMA_FAIL_EXTRA_ARGUMENT
    return SCHEMA_FAIL_TYPE_ERROR
