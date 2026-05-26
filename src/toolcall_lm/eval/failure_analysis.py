"""Classify BFCL failures into intelligible buckets.

Categories (the requested ones):
  - wrong_tool             called something other than the expected tool
  - missing_arguments      omitted a required parameter
  - hallucinated_arguments invented a parameter not in the schema
  - invalid_json           the output didn't parse as JSON
  - unnecessary_prose      tool call wrapped in extra explanation text
  - should_have_clarified  the example expected a clarifying question but model called a tool
  - should_have_refused    the example expected refusal but model called a tool

The classifier is rule-based. Each rule sets a single category; multiple
categories can apply per example. Designed to be edited as you discover
patterns specific to your model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable
import ast

from ..utils.io import write_json_atomic
from ..utils.logging import get_logger
from ..validators.json_parser import parse_tool_calls
from ..validators.tool_call_validator import validate_call

log = get_logger(__name__)

# A rough heuristic: anything outside the JSON span is "prose". If the prose
# is longer than this many characters, we flag unnecessary_prose.
_PROSE_THRESHOLD = 40


def analyze_results(
    results_dir: Path,
    out_path: Path,
) -> dict:
    """Walk every per-category result file from a BFCL run, classify failures.

    Args:
        results_dir: directory holding BFCL prediction JSONL files.
        out_path:    where to write the aggregated report (json).
    """
    counters: dict[str, int] = {}
    examples: list[dict] = []
    total = 0

    files = sorted(Path(results_dir).rglob("*.json"))
    if not files:
        log.warning("No prediction files under %s", results_dir)

    for f in files:
        try:
            with open(f) as fh:
                # Some BFCL files are JSONL; others are JSON arrays. Try both.
                first = fh.read(1)
                fh.seek(0)
                rows = (
                    [json.loads(line) for line in fh if line.strip()]
                    if first != "[" else json.load(fh)
                )
        except Exception as e:
            log.warning("Skipping %s: %s", f, e)
            continue

        for row in rows:
            total += 1
            categories = _classify_row(row)
            if not categories:
                continue
            for c in categories:
                counters[c] = counters.get(c, 0) + 1
            examples.append({
                "file": f.name,
                "id": row.get("id") or row.get("idx"),
                "categories": categories,
                "expected": row.get("ground_truth") or row.get("possible_answer"),
                "got": row.get("result") or row.get("model_response"),
            })

    report = {
        "total_examples_seen": total,
        "by_category": counters,
        "examples": examples[:200],          # cap so the file stays browsable
    }
    write_json_atomic(out_path, report)
    log.info("Wrote failure analysis to %s", out_path)
    return report


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


def classify_output(
    text: str,
    tools: list[dict] | None = None,
    expected: str | None = None,
) -> list[str]:
    """Classify a single model output string into failure categories.

    Designed for use during pipeline validation (e.g. tiny sanity finetune
    inspection) without needing full BFCL file infrastructure.

    Args:
        text:     The raw model output string.
        tools:    Available tool specs (OpenAI format) — used to check for
                  hallucinated tool names or schema violations.
        expected: Optional expected tool name string for wrong_tool detection.

    Returns:
        List of failure category strings. Empty = output appears valid.
    """
    row: dict = {"result": text}
    if tools:
        row["function"] = tools
    if expected:
        row["ground_truth"] = expected
    return _classify_row(row)


def _classify_row(row: dict) -> list[str]:
    """Return zero or more failure categories for one BFCL row.

    The "result" field is what the model produced; "possible_answer" or
    "ground_truth" is what BFCL considered correct. Schemas vary across
    BFCL versions so we accept several names.
    """
    raw = _get_model_text(row)
    if raw is None:
        return []

    candidates = parse_tool_calls(raw)
    expected = _get_expected(row)

    cats: list[str] = []

    if not candidates:
        # The model produced text but no parseable call.
        if expected and _expected_is_refusal(expected):
            return []                   # correct: refused
        cats.append("invalid_json")
        return cats

    # Sub-check: any parse failures among the candidates?
    if any(c.parsed is None for c in candidates):
        cats.append("invalid_json")

    if expected and _expected_is_clarification(expected):
        cats.append("should_have_clarified")
        return cats

    if expected and _expected_is_refusal(expected):
        cats.append("should_have_refused")
        return cats

    # Compare structurally against expected tool calls.
    expected_calls = _normalize_expected_calls(expected)
    available_tools = row.get("function") or row.get("functions") or []
    # `function` is the schema for the current example; wrap if needed.
    tools = _wrap_tools(available_tools)

    for c in candidates:
        if c.parsed is None:
            continue
        match = _best_expected_match(c.parsed, expected_calls)
        expected_name = match["name"] if match else None
        v = validate_call(c, tools, expected_tool_name=expected_name)
        for cat in v.categories:
            if cat not in cats:
                cats.append(cat)

    # Heuristic: if the model wrapped its call in long prose.
    if _has_unnecessary_prose(raw):
        cats.append("unnecessary_prose")

    return cats


# def _get_model_text(row: dict) -> str | None:
#     for key in ("result", "model_response", "response", "output"):
#         v = row.get(key)
#         if isinstance(v, str):
#             return v
#         if isinstance(v, dict) and "content" in v:
#             return v.get("content")
#     return None

def _get_model_text(row: dict) -> str | None:
    raw = None
    for key in ("result", "model_response", "response", "output"):
        v = row.get(key)
        if isinstance(v, str):
            raw = v
            break
        if isinstance(v, dict) and "content" in v:
            raw = v.get("content")
            break
            
    if not raw:
        return None
        
    raw = raw.strip()
    
    # 1. Translate BFCL Python AST format -> JSON
    if raw.startswith("[") and raw.endswith("]") and "(" in raw:
        try:
            tree = ast.parse(raw, mode='eval')
            if isinstance(tree.body, ast.List):
                tool_calls = []
                for node in tree.body.elts:
                    if isinstance(node, ast.Call):
                        # Extract function name (handles simple names and module.func)
                        def get_name(n):
                            if isinstance(n, ast.Name): return n.id
                            if isinstance(n, ast.Attribute): return get_name(n.value) + "." + n.attr
                            return ""
                        
                        func_name = get_name(node.func)
                        
                        # Extract arguments safely
                        args = {}
                        for kw in node.keywords:
                            if kw.arg:
                                try:
                                    args[kw.arg] = ast.literal_eval(kw.value)
                                except ValueError:
                                    # Fallback for unquoted booleans/nulls like 'true' instead of 'True'
                                    if isinstance(kw.value, ast.Name):
                                        if kw.value.id == 'true': args[kw.arg] = True
                                        elif kw.value.id == 'false': args[kw.arg] = False
                                        elif kw.value.id == 'null': args[kw.arg] = None
                                        else: args[kw.arg] = kw.value.id
                                    else:
                                        args[kw.arg] = str(kw.value)
                        tool_calls.append({"name": func_name, "arguments": args})
                return json.dumps(tool_calls)
        except Exception:
            pass # Fall through if AST parsing fails
            
    # 2. Check for XML <tool_call> tags
    if "<tool_call>" in raw:
        import re
        blocks = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', raw, re.DOTALL)
        if blocks:
            if len(blocks) > 1:
                return "[" + ", ".join(blocks) + "]"
            return blocks[0].strip()

    # 3. Check for standard Markdown blocks
    import re
    match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', raw)
    if match:
        return match.group(1).strip()
        
    return raw




def _get_expected(row: dict):
    return row.get("ground_truth") or row.get("possible_answer") or row.get("expected")


def _expected_is_refusal(expected) -> bool:
    text = json.dumps(expected) if not isinstance(expected, str) else expected
    return bool(re.search(r"\b(refuse|cannot|decline)\b", text, re.IGNORECASE))


def _expected_is_clarification(expected) -> bool:
    text = json.dumps(expected) if not isinstance(expected, str) else expected
    return bool(re.search(r"\b(clarif|ambiguous|ask)\b", text, re.IGNORECASE))


def _normalize_expected_calls(expected) -> list[dict]:
    """Best-effort extraction of expected tool calls from BFCL ground truth."""
    if expected is None:
        return []
    if isinstance(expected, list):
        out = []
        for item in expected:
            if isinstance(item, dict) and "name" in item:
                out.append(item)
        return out
    if isinstance(expected, dict) and "name" in expected:
        return [expected]
    return []


def _best_expected_match(parsed: dict, expected_calls: list[dict]) -> dict | None:
    if not expected_calls:
        return None
    for c in expected_calls:
        if c["name"] == parsed["name"]:
            return c
    return expected_calls[0]


def _wrap_tools(raw_tools) -> list[dict]:
    """BFCL stores tool specs without the {type: function, function: ...} wrapper."""
    if not raw_tools:
        return []
    if isinstance(raw_tools, dict):
        raw_tools = [raw_tools]
    out = []
    for t in raw_tools:
        if "function" in t:
            out.append(t)
        else:
            out.append({"type": "function", "function": t})
    return out


def _has_unnecessary_prose(raw: str) -> bool:
    """If the JSON span is much shorter than the full output, there's prose."""
    first = min((i for i in [raw.find("{"), raw.find("[")] if i >= 0), default=-1)
    last = max(raw.rfind("}"), raw.rfind("]"))
    if first < 0 or last <= first:
        return False
    json_len = last - first + 1
    return (len(raw) - json_len) > _PROSE_THRESHOLD
