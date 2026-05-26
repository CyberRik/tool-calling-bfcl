"""Validate a tool call candidate against the declared tool schemas.

We use `jsonschema` to check that the arguments conform to the function's
declared `parameters` (which is a JSON Schema object).

The validator returns a structured Result that's also used by
failure_analysis.py to categorize benchmark mistakes — keep the result
fields stable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .json_parser import ToolCallCandidate


@dataclass
class ValidationResult:
    """Outcome of validating one tool call candidate."""

    valid: bool
    # Diagnostic categories. Multiple may be set if the call fails several
    # ways (e.g. wrong tool + missing args).
    categories: list[str] = field(default_factory=list)
    # Human-readable messages, one per problem.
    messages: list[str] = field(default_factory=list)
    # The matched tool name if any, useful for downstream reporting.
    matched_tool: str | None = None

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
        result.add(CATEGORY_WRONG_TOOL, f"tool '{name}' is not in the available tools")
        return result

    if expected_tool_name and name != expected_tool_name:
        result.valid = False
        result.add(
            CATEGORY_WRONG_TOOL,
            f"called '{name}' but expected '{expected_tool_name}'",
        )

    schema_problems = _validate_args(args, tool["function"].get("parameters", {}))
    for category, message in schema_problems:
        result.valid = False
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
