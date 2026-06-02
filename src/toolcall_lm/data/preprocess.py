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
        norm = _convert_openai_chat(row)
    elif "query" in row and "answers" in row:
        # xLAM Salesforce/xlam-function-calling-60k format
        norm = _convert_xlam(row)
    elif "conversations" in row and "system" in row and _is_toolace(row):
        # ToolACE Team-ACE/ToolACE format (system prompt embeds tools as JSON)
        norm = _convert_toolace(row)
    elif "conversations" in row:
        norm = _convert_sharegpt(row)
    elif "instruction" in row and "output" in row:
        norm = _convert_alpaca_toolcall(row)
    else:
        raise ValueError(f"Unknown raw schema (keys: {sorted(row.keys())})")

    # --- Apply Format Translation & Completion Signals ---
    from .bfcl_format import format_tool_calls_as_bfcl_string
    messages = norm.get("messages", [])
    new_messages = []
    
    n = len(messages)
    for i, msg in enumerate(messages):
        role = msg.get("role")
        
        # Task 2: Convert assistant tool_calls to native Python AST content
        if role == "assistant" and msg.get("tool_calls"):
            msg["content"] = format_tool_calls_as_bfcl_string(msg["tool_calls"])
            del msg["tool_calls"]
            if "name" in msg:
                del msg["name"]

        new_messages.append(msg)
        
        # Task 3: Inject turn-completion signals
        if role == "tool":
            next_msg = messages[i + 1] if i + 1 < n else None
            next_role = next_msg.get("role") if next_msg else None
            
            # If the tool result is followed by the end of the conversation
            # or the user's next turn, the assistant never output a completion.
            # We inject the empty container "[]" to teach the model to yield control.
            if next_role == "user" or next_role is None:
                new_messages.append({"role": "assistant", "content": "[]"})

    norm["messages"] = new_messages
    return norm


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


def _convert_xlam(row: dict) -> dict:
    """Salesforce/xlam-function-calling-60k format -> unified schema.

    xLAM stores three fields, all as JSON strings:
      query   : natural language user request
      tools   : list of tool specs (NON-standard parameter schema — flat dicts,
                Python type names like "int"/"list"/"dict")
      answers : list of {name, arguments} dicts (arguments is a dict, not a string)

    This converter:
      1. Reconstructs a single-turn conversation (user + assistant tool_call).
      2. Converts xLAM's flat parameter schema to JSON Schema format.
      3. Converts Python type names to JSON Schema type names.
      4. Synthesises a deterministic tool_call_id from the answer index.

    No tool results are available in xLAM, so output is always single-turn.
    """
    _PYTHON_TO_JSON_SCHEMA_TYPE = {
        "str": "string", "string": "string",
        "int": "integer", "integer": "integer",
        "float": "number", "number": "number",
        "bool": "boolean", "boolean": "boolean",
        "list": "array", "array": "array",
        "dict": "object", "object": "object",
        "any": "string",
    }

    query = row["query"]
    raw_tools = row.get("tools", "[]")
    raw_answers = row.get("answers", "[]")

    if isinstance(raw_tools, str):
        raw_tools = json.loads(raw_tools)
    if isinstance(raw_answers, str):
        raw_answers = json.loads(raw_answers)

    tools: list[dict] = []
    for t in raw_tools:
        raw_params = t.get("parameters", {})
        if not isinstance(raw_params, dict):
            raw_params = {}

        # xLAM parameters schema is flat: {param_name: {type, description, required}}
        # Convert to JSON Schema: {type: "object", properties: {...}, required: [...]}
        properties: dict[str, dict] = {}
        required: list[str] = []
        for param_name, param_info in raw_params.items():
            if not isinstance(param_info, dict):
                continue
            raw_type = str(param_info.get("type", "string")).lower()
            # strip "optional " prefix ("optional str" → "str")
            raw_type = raw_type.replace("optional", "").strip()
            json_type = _PYTHON_TO_JSON_SCHEMA_TYPE.get(raw_type, "string")
            prop: dict[str, Any] = {"type": json_type}
            if "description" in param_info:
                prop["description"] = param_info["description"]
            properties[param_name] = prop
            if param_info.get("required", False):
                required.append(param_name)

        tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    **({"required": required} if required else {}),
                },
            },
        })

    if not raw_answers:
        raise ValueError("xLAM row has empty answers; no tool call to train on")

    tool_calls: list[dict] = []
    for i, ans in enumerate(raw_answers):
        args = ans.get("arguments", {})
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        tool_calls.append({
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": ans["name"], "arguments": args},
        })

    messages = [
        {"role": "user", "content": query},
        {"role": "assistant", "tool_calls": tool_calls},
    ]
    return {"tools": tools, "messages": messages}


# ---------------------------------------------------------------------------
# ToolACE helpers
# ---------------------------------------------------------------------------

_TOOLACE_TOOLS_PREFIX = "Here is a list of functions in JSON format that you can invoke:"


def _is_toolace(row: dict) -> bool:
    """Heuristic: ToolACE system prompts always embed the tool list as JSON."""
    system = row.get("system", "")
    return isinstance(system, str) and _TOOLACE_TOOLS_PREFIX in system


def _extract_toolace_tools(system: str) -> list[dict]:
    """Parse the JSON tool list out of a ToolACE system prompt.

    The system prompt has the format (abbreviated):
      "You are an expert ... Here is a list of functions ...\n[{...}].\n..."

    We locate the JSON array by finding the first '[' after the prefix marker,
    then matching brackets to find the end.
    """
    start = system.find(_TOOLACE_TOOLS_PREFIX)
    if start == -1:
        return []
    bracket_start = system.find("[", start)
    if bracket_start == -1:
        return []

    depth = 0
    for i, ch in enumerate(system[bracket_start:], bracket_start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                try:
                    raw = json.loads(system[bracket_start: i + 1])
                    # Normalise each tool to our ToolSpec shape.
                    out = []
                    for t in raw:
                        params = t.get("parameters", {})
                        if isinstance(params, dict) and "properties" not in params:
                            # ToolACE sometimes uses flat schema too; normalise.
                            props = {
                                k: {"type": "string", **({"description": v.get("description")} if isinstance(v, dict) and "description" in v else {})}
                                for k, v in params.get("properties", {}).items()
                            } if "properties" in params else {}
                            if not props:
                                params = {"type": "object", "properties": {}}
                        out.append({
                            "type": "function",
                            "function": {
                                "name": t.get("name", ""),
                                "description": t.get("description", ""),
                                "parameters": params if isinstance(params, dict) else {"type": "object"},
                            },
                        })
                    return out
                except (json.JSONDecodeError, KeyError):
                    return []
    return []


def _parse_toolace_call(value: str) -> list[dict] | None:
    """Parse ToolACE's Python-style function call string into ToolCall dicts.

    ToolACE assistant turns look like:
      [func_name(param1=value1, param2="value2"), func2(param=val)]
    or (rare variant):
      [func_name=>[param|"value"]]

    We use a best-effort approach:
      1. Strip the outer brackets.
      2. Split on the pattern "), " to find individual calls.
      3. Parse each "func_name(k=v, k2=v2)" using Python ast.literal_eval
         for the argument block.

    Returns None if the value does not look like a tool call at all (i.e. it
    is a natural language response). Returns [] if it looks like a tool call
    but we cannot parse it (caller should raise ValueError so the example is
    dropped, not silently corrupted).
    """
    import ast
    import re

    value = value.strip()
    if not value.startswith("["):
        return None  # natural language assistant turn

    # Strip outer brackets (handles multi-call: [f1(...), f2(...)])
    inner = value[1:]
    if inner.endswith("]"):
        inner = inner[:-1]

    # Rare `=>` / `|` variant — cannot parse reliably; drop the example.
    if "=>" in inner or "|\"" in inner:
        raise ValueError(
            f"ToolACE call uses unsupported '=>'/'|' syntax: {value[:120]}"
        )

    # Split individual calls: look for "), " boundaries (greedy-safe because
    # we only split on "), " not ")," which appears inside dicts).
    # We walk character by character to handle nested parentheses/brackets.
    calls_raw: list[str] = []
    depth = 0
    start_idx = 0
    for ci, ch in enumerate(inner):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if depth == 0 and inner[ci: ci + 2] == ", " and ci > 0:
            calls_raw.append(inner[start_idx: ci])
            start_idx = ci + 2
    calls_raw.append(inner[start_idx:])

    results: list[dict] = []
    for idx, call_str in enumerate(calls_raw):
        call_str = call_str.strip()
        if not call_str:
            continue
        paren = call_str.find("(")
        if paren == -1:
            raise ValueError(f"Cannot find '(' in ToolACE call: {call_str[:80]}")
        func_name = call_str[:paren].strip()
        args_str = call_str[paren:]  # "(k=v, k2=v2)"

        # Wrap in a dummy function call so ast can parse it.
        try:
            tree = ast.parse(f"_f{args_str}", mode="eval")
        except SyntaxError as e:
            raise ValueError(f"ToolACE call syntax error: {e}") from e

        call_node = tree.body
        if not isinstance(call_node, ast.Call):
            raise ValueError(f"Expected ast.Call, got {type(call_node)}")

        kwargs: dict[str, Any] = {}
        for kw in call_node.keywords:
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                kwargs[kw.arg] = ast.unparse(kw.value)

        results.append({
            "id": f"call_{idx}",
            "type": "function",
            "function": {
                "name": func_name,
                "arguments": json.dumps(kwargs, ensure_ascii=False),
            },
        })
    return results


def _convert_toolace(row: dict) -> dict:
    """Team-ACE/ToolACE format -> unified schema.

    ToolACE stores tools inside the system prompt string. Each conversation
    turn uses {'from': role, 'value': text}. The assistant's value is a
    Python-style call string; we convert it to structured tool_calls. Tool
    result turns are matched to the preceding assistant call to synthesise
    tool_call_id.

    Multi-turn Type A (with 'tool' turns) and single-turn Type B (user →
    assistant only) are both handled.

    Raises ValueError for:
      - unparseable tool call syntax (drops the example)
      - tool turn without a preceding assistant call (schema violation)
    """
    system_text = row.get("system", "")
    tools = _extract_toolace_tools(system_text)

    conversations = row.get("conversations", [])
    messages: list[dict] = []

    # Strip the tool-list from the system prompt so it won't double-inject
    # when apply_chat_template also renders the tools= kwarg.
    # Find the line that begins "Here is a list of functions..." and remove
    # everything from there to the end of the JSON block. Keep any text before it.
    clean_system = _strip_toolace_system(system_text)
    if clean_system:
        messages.append({"role": "system", "content": clean_system})

    # Track the last assistant tool_call_id list so tool turns can reference them.
    last_call_ids: list[str] = []

    for turn in conversations:
        role_raw = turn.get("from", "")
        value = turn.get("value", "")

        if role_raw == "user":
            messages.append({"role": "user", "content": value})
            last_call_ids = []

        elif role_raw == "assistant":
            try:
                parsed_calls = _parse_toolace_call(value)
            except ValueError as e:
                raise ValueError(f"ToolACE call parse failed: {e}") from e

            if parsed_calls is None:
                # Natural language assistant turn (no tool call)
                messages.append({"role": "assistant", "content": value})
                last_call_ids = []
            elif len(parsed_calls) == 0:
                # Looks like a call but parsed to nothing — drop
                raise ValueError("ToolACE assistant turn parsed to zero calls")
            else:
                last_call_ids = [c["id"] for c in parsed_calls]
                messages.append({"role": "assistant", "tool_calls": parsed_calls})

        elif role_raw == "tool":
            # ToolACE tool results are JSON strings like:
            #   [{"name": "fn", "results": {...}}]
            # We synthesise tool_call_id from the last assistant call.
            if not last_call_ids:
                raise ValueError(
                    "ToolACE 'tool' turn with no preceding assistant tool_call"
                )
            # If there are multiple calls, try to match by parsing the result
            # name. Fall back to the first call_id.
            call_id = last_call_ids[0]
            try:
                result_list = json.loads(value)
                if isinstance(result_list, list) and result_list:
                    result_name = result_list[0].get("name", "")
                    for cid in last_call_ids:
                        # call_ids are "call_0", "call_1", etc. Match by index
                        # from the parsed calls on the parent assistant turn.
                        pass  # name-based matching not reliable; use first ID
            except (json.JSONDecodeError, TypeError):
                pass

            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": value,
            })

        # Ignore any other role (e.g. "system" inside conversations — rare)

    return {"tools": tools, "messages": messages}


def _strip_toolace_system(system: str) -> str:
    """Remove the embedded tool list from the ToolACE system prompt.

    Keeps any text before the 'Here is a list of functions...' line.
    Returns empty string if nothing meaningful precedes it.
    """
    idx = system.find(_TOOLACE_TOOLS_PREFIX)
    if idx == -1:
        return system.strip()
    preceding = system[:idx].strip()
    # The preceding text is typically the generic instruction ("You are an
    # expert in composing functions..."). Strip it if it's only boilerplate.
    # We keep it if it contains domain-specific instructions (heuristic: > 100 chars
    # of meaningful text excluding the standard opener).
    boilerplate_opener = "You are an expert in composing functions."
    if preceding.startswith(boilerplate_opener):
        remaining = preceding[len(boilerplate_opener):].strip()
        if len(remaining) < 50:
            return ""
        return remaining
    return preceding


def _short_reason(msg: str) -> str:
    """Squeeze a long validation error into a one-line bucket for stats."""
    first_line = msg.strip().splitlines()[0]
    return first_line[:120]
