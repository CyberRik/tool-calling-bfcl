"""Schema rendering jitter + negative-constraint hooks.

This module is intentionally lightweight and deterministic.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .thought_injection import inject_thought_in_place


def render_tools_json_schema(tools: list[dict]) -> str:
    """Render OpenAI-style tool specs as deterministic JSON text."""
    return json.dumps(tools or [], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _json_type_to_py(t: str | list[str] | None) -> str:
    if isinstance(t, list):
        if not t:
            return "Any"
        mapped = [_json_type_to_py(sub_t) for sub_t in t]
        return " | ".join(mapped)

    t = (t or "Any").lower()
    mapping = {
        "string": "str",
        "integer": "int",
        "number": "float",
        "boolean": "bool",
        "array": "list",
        "object": "dict",
    }
    return mapping.get(t, "Any")


def _render_param_type(schema: dict[str, Any]) -> str:
    base = _json_type_to_py(schema.get("type"))
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        # Deterministic Literal ordering by stringified value.
        lit = ", ".join(repr(v) for v in sorted(enum_vals, key=lambda x: str(x)))
        return f"Literal[{lit}]"
    return base


def render_tools_python_signature(tools: list[dict]) -> str:
    """Render tool schemas as deterministic Python signatures + docstrings."""
    lines: list[str] = ["# Tool definitions (Python signature format)"]
    for tool in sorted(tools or [], key=lambda t: str((t.get("function") or {}).get("name") or "")):
        fn = tool.get("function") or {}
        name = str(fn.get("name") or "unnamed_tool")
        desc = str(fn.get("description") or "").strip()
        params = fn.get("parameters") or {}
        properties = params.get("properties") if isinstance(params, dict) else {}
        required = set(params.get("required") or []) if isinstance(params, dict) else set()
        properties = properties if isinstance(properties, dict) else {}

        sig_parts: list[str] = []
        arg_doc_lines: list[str] = []
        for p_name in sorted(properties.keys()):
            p_schema = properties[p_name] if isinstance(properties[p_name], dict) else {}
            p_type = _render_param_type(p_schema)
            p_desc = str(p_schema.get("description") or "").strip()
            p_enum = p_schema.get("enum")
            if p_name in required:
                sig_parts.append(f"{p_name}: {p_type}")
            else:
                # Keep deterministic default even when original schema has no default.
                default = p_schema.get("default", None)
                sig_parts.append(f"{p_name}: {p_type} = {repr(default)}")
            if p_desc:
                if isinstance(p_enum, list) and p_enum:
                    enum_text = ", ".join(str(v) for v in sorted(p_enum, key=lambda x: str(x)))
                    arg_doc_lines.append(f"        {p_name}: {p_desc} Allowed: [{enum_text}]")
                else:
                    arg_doc_lines.append(f"        {p_name}: {p_desc}")

        signature = ", ".join(sig_parts)
        lines.append(f"def {name}({signature}):")
        lines.append('    """')
        if desc:
            lines.append(f"    {desc}")
            lines.append("")
        lines.append("    Args:")
        if arg_doc_lines:
            lines.extend(arg_doc_lines)
        else:
            lines.append("        None")
        lines.append('    """')
        lines.append("    pass")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def apply_schema_jitter_to_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    use_python_signature: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, str]:
    """Return jittered (messages, tools, format).

    - json_schema format: preserve original messages+tools
    - python_signature format: render tools into system text and pass tools=None
    """
    if not tools:
        return list(messages), None, "none"
    tools = list(tools)
    inject_thought_in_place(tools)
    if not use_python_signature:
        return list(messages), list(tools), "json_schema"

    rendered = render_tools_python_signature(tools)
    out_messages = [dict(m) for m in messages]
    system_prefix = "You can use the following tools:\n\n"
    if out_messages and out_messages[0].get("role") == "system":
        existing = str(out_messages[0].get("content") or "")
        out_messages[0]["content"] = f"{existing.rstrip()}\n\n{system_prefix}{rendered}".strip()
    else:
        out_messages.insert(0, {"role": "system", "content": f"{system_prefix}{rendered}"})
    return out_messages, None, "python_signature"


def analyze_schema_format_distribution(
    format_counts: dict[str, int],
    token_lengths_by_format: dict[str, list[int]],
    truncation_by_format: dict[str, int],
    logger,
) -> None:
    total = sum(format_counts.values()) or 1
    logger.info("Schema format distribution:")
    for fmt, cnt in sorted(format_counts.items()):
        logger.info("  %s: %d (%.1f%%)", fmt, cnt, 100.0 * cnt / total)

    avg_len: dict[str, float] = {}
    for fmt, vals in token_lengths_by_format.items():
        if vals:
            avg_len[fmt] = sum(vals) / len(vals)
            logger.info("  avg token length [%s]: %.1f", fmt, avg_len[fmt])

    for fmt, cnt in sorted(truncation_by_format.items()):
        base = max(1, format_counts.get(fmt, 0))
        logger.info("  truncation rate [%s]: %.2f%%", fmt, 100.0 * cnt / base)

    for fmt, cnt in format_counts.items():
        if cnt / total > 0.80:
            logger.warning("Schema jitter imbalance: %s dominates >80%%", fmt)

    py_rate = truncation_by_format.get("python_signature", 0) / max(1, format_counts.get("python_signature", 0))
    json_rate = truncation_by_format.get("json_schema", 0) / max(1, format_counts.get("json_schema", 0))
    if py_rate > json_rate + 0.05:
        logger.warning(
            "Python signature format increases truncation materially "
            "(python=%.2f%% vs json=%.2f%%)",
            py_rate * 100.0,
            json_rate * 100.0,
        )


@dataclass(frozen=True)
class NegativeConstraintSample:
    source_row_hash: str | None
    reason: str
    confidence: float
    user_text: str


_CONCEPTUAL_PATTERNS = (
    r"\bwhat is\b",
    r"\bhow does\b",
    r"\bhow do\b",
    r"\bexplain\b",
    r"\bconcept\b",
    r"\bmeaning of\b",
    r"\bdefinition\b",
)

_ACTION_PATTERNS = (
    r"\bbook\b",
    r"\border\b",
    r"\bbuy\b",
    r"\bcall\b",
    r"\bsend\b",
    r"\bfind near me\b",
    r"\bexecute\b",
)


def is_negative_constraint_candidate(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> NegativeConstraintSample | None:
    """Detect conceptual/general queries where tool calling is likely unnecessary."""
    if not tools:
        return None
    user_parts = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
    text = " ".join(user_parts).strip()
    if not text:
        return None
    low = text.lower()
    conceptual = any(re.search(p, low) for p in _CONCEPTUAL_PATTERNS)
    action = any(re.search(p, low) for p in _ACTION_PATTERNS)
    if conceptual and not action:
        return NegativeConstraintSample(
            source_row_hash=None,
            reason="conceptual_general_query",
            confidence=0.8,
            user_text=text,
        )
    return None
