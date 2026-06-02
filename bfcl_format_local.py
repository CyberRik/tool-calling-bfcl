"""BFCL-compatible format utilities for training data.

Converts structured tool_call objects to BFCL Python-style call strings so that
training and BFCL evaluation use exactly the same output format.

BFCL expects: [func_name1(param1=val1, param2=val2), func_name2(param=val)]
Training was producing: <tool_call>{"name": "func_name1", "arguments": {...}}</tool_call>

This module provides:
  format_tool_calls_as_bfcl_string()  - structured tool_calls -> "[f(p=v)]" string
  build_bfcl_system_message()         - system msg with tools + format instruction
  convert_row_to_bfcl_format()        - convert a processed row to BFCL format
  generate_completion_signal_rows()   - create turn-completion training examples
  make_synthetic_completion_examples() - standalone synthetic completion examples
  validate_bfcl_content()             - check a BFCL assistant content string
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# BFCL format instruction (matches the default prompt in bfcl_eval exactly)
# ---------------------------------------------------------------------------

BFCL_FORMAT_SPEC = (
    "[func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)]"
)

BFCL_SYSTEM_PROMPT_TEMPLATE = (
    "You are an expert in composing functions. "
    "You are given a question and a set of possible functions. "
    "Based on the question, you will need to make one or more function/tool calls "
    "to achieve the purpose. "
    "If none of the functions can be used, point it out. "
    "If the given question lacks the parameters required by the function, also point it out.\n\n"
    "You should only return the function calls in your response.\n\n"
    "If you decide to invoke any of the function(s), you MUST put it in the format of "
    "[func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)].  "
    "You SHOULD NOT include any other text in the response.\n\n"
    "Here is a list of functions in json format that you can invoke.\n"
    "{tools_json}\n"
)

# Completion signal: empty BFCL list means "no more calls; turn is done".
# BFCL decode_execute("[]") -> [] -> is_empty_execute_response([]) -> True -> next turn.
TURN_COMPLETION_SIGNAL = "[]"


# ---------------------------------------------------------------------------
# Core formatter
# ---------------------------------------------------------------------------

def _normalize_func_name(name: str) -> str:
    """Convert an API-style function name to a valid Python identifier.

    xLAM uses descriptive API names with spaces and special chars:
      "Get 52 Week Low by Country" -> "Get_52_Week_Low_by_Country"
      "/madlibs-diceware"          -> "madlibs_diceware"
      "stock-price/search"         -> "stock_price_search"
      "GorillaFileSystem.mv"       -> "GorillaFileSystem.mv"  (preserved, already valid)

    Dots are preserved because BFCL uses "ClassName.method" notation.
    """
    # Replace any non-identifier char (except dot) with underscore
    normalized = re.sub(r'[^a-zA-Z0-9_\.]', '_', name)
    # Collapse consecutive underscores
    normalized = re.sub(r'_+', '_', normalized)
    # Strip leading/trailing underscores (but not from dotted segments)
    parts = normalized.split('.')
    parts = [p.strip('_') for p in parts]
    normalized = '.'.join(p for p in parts if p)
    # Ensure doesn't start with a digit
    if normalized and normalized[0].isdigit():
        normalized = '_' + normalized
    return normalized or 'unknown_func'


def format_tool_calls_as_bfcl_string(tool_calls: list[dict[str, Any]]) -> str:
    """Convert a list of structured tool_call dicts to BFCL Python-style string.

    Input:
        [{"id": "call_0", "type": "function",
          "function": {"name": "mv", "arguments": '{"source": "a.txt", "destination": "b/"}'}}]

    Output:
        "[mv(source='a.txt', destination='b/')]"

    Rules:
    - Function names with spaces/special chars are normalized to valid Python identifiers.
    - String values use single-quoted Python repr.
    - Numeric/boolean/None values use Python repr directly.
    - Dict/list values use JSON-style repr.
    - Unparsable arguments fall back to bare func_name().
    """
    parts: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function", tc)
        name = _normalize_func_name(fn.get("name", "unknown"))
        args_raw = fn.get("arguments", "{}")

        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except (json.JSONDecodeError, ValueError):
                args = {}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}

        if not isinstance(args, dict):
            args = {}

        arg_parts: list[str] = []
        for k, v in args.items():
            if isinstance(v, str):
                # Use repr() directly — it chooses single vs double quotes based on
                # string content, correctly handling strings that contain single quotes.
                # Never force-convert double-quoted repr to single quotes; that breaks
                # strings like "Men's" which repr represents as "Men's".
                arg_parts.append(f"{k}={repr(v)}")
            elif isinstance(v, bool):
                arg_parts.append(f"{k}={v}")
            elif v is None:
                arg_parts.append(f"{k}=None")
            elif isinstance(v, (int, float)):
                arg_parts.append(f"{k}={v}")
            elif isinstance(v, (list, dict)):
                arg_parts.append(f"{k}={json.dumps(v)}")
            else:
                arg_parts.append(f"{k}={repr(v)}")

        parts.append(f"{name}({', '.join(arg_parts)})")

    return "[" + ", ".join(parts) + "]"


def build_bfcl_system_message(tools: list[dict[str, Any]]) -> dict[str, str]:
    """Build a system message embedding tool schemas and the BFCL format instruction.

    The returned message should be the FIRST message in the conversation.
    Do NOT also pass tools= to apply_chat_template — schemas are embedded here
    to prevent Qwen3 template from adding <tool_call> XML format instructions.
    """
    tools_json = json.dumps(tools, indent=4, ensure_ascii=False)
    content = BFCL_SYSTEM_PROMPT_TEMPLATE.format(tools_json=tools_json)
    return {"role": "system", "content": content}


# ---------------------------------------------------------------------------
# Row converter
# ---------------------------------------------------------------------------

def convert_row_to_bfcl_format(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a processed training row from tool_calls format to BFCL format.

    Input row:
      tools: [ToolSpec, ...]
      messages: [{role, content/tool_calls, ...}, ...]

    Output row:
      tools: []                          (empty; schemas embedded in system msg)
      messages: [{role, content, ...}]   (assistant msgs use "[func(p=v)]" content)

    Transformation rules:
    - Prepend/merge BFCL system message (with tool schemas + format instruction).
    - Assistant messages with tool_calls -> content = format_tool_calls_as_bfcl_string().
    - Tool messages: kept as-is (tool_call_id retained for schema compatibility).
    - User/system messages: kept as-is.
    """
    tools = row.get("tools", [])
    messages = row.get("messages", [])
    new_messages: list[dict[str, Any]] = []

    # Build system message with embedded tool schemas
    if tools:
        sys_content = BFCL_SYSTEM_PROMPT_TEMPLATE.format(
            tools_json=json.dumps(tools, indent=4, ensure_ascii=False)
        )
    else:
        sys_content = (
            "You are an expert in composing functions. "
            "You are given a question and you will need to answer it based on available tools."
        )

    # Merge or replace existing system message
    boilerplate_tokens = [
        "You are an expert in composing functions",
        "Here is a list of functions",
    ]

    if messages and messages[0].get("role") == "system":
        old_sys = messages[0].get("content", "")
        is_boilerplate = any(tok in old_sys for tok in boilerplate_tokens) or not old_sys.strip()
        if is_boilerplate:
            new_messages.append({"role": "system", "content": sys_content})
        else:
            new_messages.append({"role": "system", "content": sys_content + "\n\n" + old_sys})
        remaining = messages[1:]
    else:
        new_messages.append({"role": "system", "content": sys_content})
        remaining = messages

    for msg in remaining:
        role = msg.get("role")

        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            content = msg.get("content", "")

            if tool_calls:
                bfcl_str = format_tool_calls_as_bfcl_string(tool_calls)
                new_messages.append({"role": "assistant", "content": bfcl_str})
            elif content and content.strip():
                s = content.strip()
                if s.startswith("[") and s != "[]":
                    # Bracket-format content already in train.jsonl (e.g. ToolACE original).
                    # Validate and normalize: valid BFCL kept as-is; otherwise re-parse.
                    errs = validate_bfcl_content(s)
                    if not errs:
                        new_messages.append({"role": "assistant", "content": s})
                    else:
                        try:
                            from .preprocess import _parse_toolace_call
                            parsed_calls = _parse_toolace_call(s)
                            if parsed_calls:
                                reformatted = format_tool_calls_as_bfcl_string(parsed_calls)
                                new_messages.append({"role": "assistant", "content": reformatted})
                            # If parsed_calls is None or empty, fall through and skip
                        except Exception:
                            pass  # Unparseable non-standard format; skip this assistant turn
                else:
                    # Natural language response (acceptable for post-tool turns)
                    new_messages.append({"role": "assistant", "content": s})
            else:
                continue  # skip empty assistant turns

        elif role == "tool":
            tc_content = msg.get("content", "")
            tc_id = msg.get("tool_call_id", "call_0")
            new_messages.append({"role": "tool", "content": tc_content, "tool_call_id": tc_id})

        elif role in ("user", "system"):
            content = msg.get("content", "")
            new_messages.append({"role": role, "content": content})

        else:
            new_messages.append(dict(msg))

    return {
        "tools": [],
        "messages": new_messages,
        "source_dataset": row.get("source_dataset", "unknown"),
        "curriculum_tier": row.get("curriculum_tier"),
        "subset_type": row.get("subset_type"),
    }


# ---------------------------------------------------------------------------
# Turn-completion signal generator (Fix 3)
# ---------------------------------------------------------------------------

def generate_completion_signal_rows(
    rows: list[dict[str, Any]],
    max_rows: int = 2000,
) -> list[dict[str, Any]]:
    """Derive turn-completion training examples from existing multi-turn rows.

    Pattern: for each (tool result) turn in a conversation, build a variant
    where an explicit TURN_COMPLETION_SIGNAL ("[]") follows the tool result
    instead of whatever came next. This teaches the model:

        user -> [func_call()] -> tool result -> [] (done)

    Handles two patterns found in real data:
      A) tool -> user:             insert [] between tool and user
      B) tool -> assistant_text -> user:  replace assistant_text with []
         (the original row with natural language text is kept in main dataset;
          this row teaches the cleaner [] completion convention)

    Returns new rows already in BFCL format (tools=[]).
    """
    completion_rows: list[dict[str, Any]] = []

    for row in rows:
        messages = row.get("messages", [])
        n = len(messages)

        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if not has_tool_result:
            continue

        # Index-based scan so we can look ahead and skip messages
        new_msgs: list[dict[str, Any]] = []
        inserted = 0
        i = 0
        while i < n:
            msg = messages[i]
            new_msgs.append(msg)

            if msg.get("role") == "tool":
                # Look ahead
                next1 = messages[i + 1] if i + 1 < n else None
                next1_role = next1.get("role") if next1 else None
                next2 = messages[i + 2] if i + 2 < n else None
                next2_role = next2.get("role") if next2 else None

                if next1_role == "user" or next1 is None:
                    # Pattern A: tool -> user  =>  tool -> [] -> user
                    new_msgs.append({"role": "assistant", "content": TURN_COMPLETION_SIGNAL})
                    inserted += 1

                elif next1_role == "assistant":
                    asst_content = (next1.get("content") or "").strip()
                    # Only replace if the assistant text is NOT itself a BFCL call
                    # (natural language response after tool result)
                    if not asst_content.startswith("["):
                        # Pattern B: tool -> assistant_text -> user
                        # =>  tool -> [] -> user  (skip the assistant_text)
                        new_msgs.append({"role": "assistant", "content": TURN_COMPLETION_SIGNAL})
                        inserted += 1
                        i += 1  # skip the assistant_text message

            i += 1

        if inserted > 0:
            completion_rows.append({
                "tools": row.get("tools", []),
                "messages": new_msgs,
                "source_dataset": "completion_signal",
                "curriculum_tier": None,
                "subset_type": "turn_completion",
            })

        if len(completion_rows) >= max_rows:
            break

    return completion_rows


def make_synthetic_completion_examples(n: int = 500) -> list[dict[str, Any]]:
    """Generate synthetic single-step completion signal examples.

    Each example: system -> user -> [func()] -> tool result -> [].
    Teaches the model to output [] after receiving a tool result.
    """
    import random
    rng = random.Random(42)

    FUNCS = [
        ("ls", {"a": True}, {"files": ["report.pdf", "notes.txt", "data.csv"]}),
        ("pwd", {}, {"current_working_directory": "/home/user/workspace"}),
        ("mkdir", {"dir_name": "archive"}, {"created": True, "path": "archive/"}),
        ("mv", {"source": "report.pdf", "destination": "archive/"}, {"moved": True}),
        ("grep", {"file_name": "notes.txt", "pattern": "budget"},
         {"matches": ["Q1 budget: $12000", "Q2 budget: $15000"]}),
        ("sort", {"file_name": "data.csv"}, {"sorted": True}),
        ("cat", {"file_name": "notes.txt"}, {"content": "Meeting notes for Q3 review."}),
        ("echo", {"content": "Hello", "file_name": "hello.txt"}, {"written": True}),
        ("cp", {"source": "report.pdf", "destination": "backup/"}, {"copied": True}),
        ("rm", {"file_name": "tmp.txt"}, {"deleted": True}),
    ]

    USER_QUERIES = [
        "List all files in the current directory.",
        "What is the current working directory?",
        "Create a new directory called archive.",
        "Move report.pdf to the archive folder.",
        "Search for 'budget' in notes.txt.",
        "Sort data.csv by line.",
        "Show the contents of notes.txt.",
        "Write 'Hello' to hello.txt.",
        "Copy report.pdf to the backup directory.",
        "Delete tmp.txt.",
    ]

    TOOL_SPECS = [
        {"type": "function", "function": {
            "name": "ls", "description": "List directory contents.",
            "parameters": {"type": "object", "properties": {
                "a": {"type": "boolean", "description": "Show hidden files."}
            }}}},
        {"type": "function", "function": {
            "name": "pwd", "description": "Print working directory.",
            "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {
            "name": "mkdir", "description": "Create directory.",
            "parameters": {"type": "object", "properties": {
                "dir_name": {"type": "string", "description": "Directory name."}
            }, "required": ["dir_name"]}}},
        {"type": "function", "function": {
            "name": "mv", "description": "Move file.",
            "parameters": {"type": "object", "properties": {
                "source": {"type": "string"}, "destination": {"type": "string"}
            }, "required": ["source", "destination"]}}},
        {"type": "function", "function": {
            "name": "grep", "description": "Search in file.",
            "parameters": {"type": "object", "properties": {
                "file_name": {"type": "string"}, "pattern": {"type": "string"}
            }, "required": ["file_name", "pattern"]}}},
    ]

    sys_content = BFCL_SYSTEM_PROMPT_TEMPLATE.format(
        tools_json=json.dumps(TOOL_SPECS, indent=2, ensure_ascii=False)
    )

    rows: list[dict[str, Any]] = []
    for i in range(n):
        idx = i % len(FUNCS)
        fname, fargs, fresult = FUNCS[idx]
        query = USER_QUERIES[idx]

        arg_parts = []
        for k, v in fargs.items():
            if isinstance(v, str):
                arg_parts.append(f"{k}='{v}'")
            elif isinstance(v, bool):
                arg_parts.append(f"{k}={v}")
            else:
                arg_parts.append(f"{k}={v!r}")
        call_str = f"[{fname}({', '.join(arg_parts)})]"

        rows.append({
            "tools": [],
            "messages": [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": query},
                {"role": "assistant", "content": call_str},
                {"role": "tool", "content": json.dumps(fresult), "tool_call_id": "call_0"},
                {"role": "assistant", "content": TURN_COMPLETION_SIGNAL},
            ],
            "source_dataset": "synthetic_completion",
            "curriculum_tier": None,
            "subset_type": "turn_completion_synthetic",
        })

    return rows


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_BFCL_VALID_FUNC_RE = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_\.]*$')


def validate_bfcl_content(content: str) -> list[str]:
    """Check a BFCL assistant content string. Returns list of errors (empty = OK)."""
    errors: list[str] = []
    s = content.strip()

    if not s:
        errors.append("empty_content")
        return errors

    if not s.startswith("["):
        errors.append(f"no_leading_bracket: {s[:60]!r}")
        return errors

    if not s.endswith("]"):
        errors.append(f"no_trailing_bracket: {s[-60:]!r}")
        return errors

    if s == "[]":
        return []  # valid completion signal

    if "<tool_call>" in s:
        errors.append("xml_tool_call_tag_present")

    try:
        tree = ast.parse(s, mode="eval")
        if not isinstance(tree.body, ast.List):
            errors.append(f"not_a_list_expression: {type(tree.body).__name__}")
            return errors
        for elt in tree.body.elts:
            if not isinstance(elt, ast.Call):
                errors.append(f"non_call_element: {ast.dump(elt)[:60]}")
                continue
            func = elt.func
            if isinstance(func, ast.Attribute):
                func_name = f"{ast.unparse(func.value)}.{func.attr}"
            elif isinstance(func, ast.Name):
                func_name = func.id
            else:
                func_name = ast.unparse(func)
            clean_name = func_name.replace(".", "_")
            if not _BFCL_VALID_FUNC_RE.match(clean_name):
                errors.append(f"invalid_func_name: {func_name!r}")
    except SyntaxError as e:
        errors.append(f"syntax_error: {e}")

    return errors
