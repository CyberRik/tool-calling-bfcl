"""Inject autoregressive reasoning field into tool schemas.

When enabled, every tool schema gets a `_thought` string parameter inserted as
the absolute first key in `properties`. This forces the model to compute latent
reasoning *before* emitting any tool arguments — effectively embedded chain-of-
thought baked into the JSON schema itself rather than relying on free-form
prompts.

Injection pattern:
    BEFORE: {"parameters": {"type": "object", "properties": {"query": {...}}}}
    AFTER:  {"parameters": {"type": "object", "properties": {"_thought": {...}, "query": {...}}, "required": ["_thought", ...]}}
"""

from __future__ import annotations

from typing import Any


_THOUGHT_PARAM_DEF = {
    "type": "string",
    "description": "Step-by-step reasoning explaining why this tool is selected and how arguments are derived.",
}

_THOUGHT_FIELD_NAME = "_thought"


def inject_thought_in_place(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mutates tool schemas in-place, inserting `_thought` as first property.

    Returns the same (mutated) list. Harmless to call multiple times; idempotent
    because it checks for _thought before injecting.
    """
    for tool in tools:
        fn = tool.get("function")
        if not fn:
            continue
        params = fn.get("parameters")
        if not isinstance(params, dict):
            fn["parameters"] = {"type": "object", "properties": {_THOUGHT_FIELD_NAME: _THOUGHT_PARAM_DEF}, "required": [_THOUGHT_FIELD_NAME]}
            continue
        props = params.get("properties")
        if not isinstance(props, dict):
            fn["parameters"]["properties"] = {_THOUGHT_FIELD_NAME: _THOUGHT_PARAM_DEF}
            fn["parameters"]["required"] = [_THOUGHT_FIELD_NAME]
            continue
        if _THOUGHT_FIELD_NAME in props:
            continue  # already injected
        # Rebuild properties dict with _thought as first key
        new_props = {_THOUGHT_FIELD_NAME: _THOUGHT_PARAM_DEF}
        new_props.update(props)
        fn["parameters"]["properties"] = new_props
        # Add _thought to required if not already present
        required = params.get("required", [])
        if not isinstance(required, list):
            required = []
        if _THOUGHT_FIELD_NAME not in required:
            required.insert(0, _THOUGHT_FIELD_NAME)
        fn["parameters"]["required"] = required
    return tools


def clone_and_inject_thought(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a deep-copied tool list with `_thought` injected.

    Use this when you must not mutate the caller's original list
    (e.g. inference engine that caches tool objects).
    """
    import copy
    cloned = copy.deepcopy(tools)
    inject_thought_in_place(cloned)
    return cloned
