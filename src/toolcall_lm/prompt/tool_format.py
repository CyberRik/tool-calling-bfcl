"""Manual tool-spec serialization for templates that ignore `tools=`.

Output format is intentionally human-readable JSON, since we want this to
work even when the model's chat template is unfamiliar with structured tool
declarations.
"""

from __future__ import annotations

import json


_TOOL_BLOCK_PREAMBLE = (
    "You have access to the following tools. To call a tool, reply with a "
    "JSON object of the form:\n"
    '  {"name": "<tool_name>", "arguments": {<JSON arguments>}}\n'
    "For every tool call, you must first populate the '_thought' parameter "
    "with your analytical reasoning before generating any other argument values.\n"
    "Only call a tool when it is necessary. Otherwise, respond directly.\n"
    "\nAvailable tools:"
)


def render_tool_block(tools: list[dict]) -> str:
    """Render a list of tool specs as a single string for the system prompt."""
    if not tools:
        return ""
    lines = [_TOOL_BLOCK_PREAMBLE]
    for t in tools:
        fn = t["function"] if t.get("type") == "function" else t
        block = {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object"}),
        }
        lines.append(json.dumps(block, indent=2, ensure_ascii=False))
    return "\n".join(lines)
