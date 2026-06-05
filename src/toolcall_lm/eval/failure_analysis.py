"""Classify BFCL failures into intelligible buckets.

V1 categories (backwards-compatible, unchanged):
  - wrong_tool             called something other than the expected tool
  - missing_arguments      omitted a required parameter
  - hallucinated_arguments invented a parameter not in the schema
  - invalid_json           the output didn't parse as JSON
  - unnecessary_prose      tool call wrapped in extra explanation text
  - should_have_clarified  the example expected a clarifying question but model called a tool
  - should_have_refused    the example expected refusal but model called a tool

V2 taxonomy (FailureCategory enum, richer FailureRecord dataclass):
  See eval/taxonomy.py for the full category list.  The V2 path runs through
  _classify_row_v2() and the results are stored in ``failure_records`` on each
  example entry and aggregated in the ``taxonomy_v2`` section of the report.
  _classify_row() delegates to _classify_row_v2() and projects back to V1
  strings, so all existing callers continue to work unchanged.

The classifier is rule-based. Each rule produces one FailureRecord; multiple
records can apply per example. Designed to be edited as you discover patterns
specific to your model.

Optional event logging:
  Pass ``event_log`` (an EventLogger instance from eval/event_log.py) to
  analyze_results() to stream structured per-example events to JSONL files.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Iterable

from ..utils.io import write_json_atomic
from ..utils.logging import get_logger
from ..validators.json_parser import (
    PARSER_FAILURE_NO_TOOL_CALL,
    PARSER_FAILURE_PARTIAL_JSON,
    parse_tool_calls,
)
from ..validators.tool_call_validator import validate_call
from .event_log import EventLogger
from .taxonomy import (
    FailureCategory,
    FailureRecord,
    records_to_v1_categories,
    records_to_v2_counter,
)

log = get_logger(__name__)

# A rough heuristic: anything outside the JSON span is "prose". If the prose
# is longer than this many characters, we flag unnecessary_prose.
_PROSE_THRESHOLD = 40


def analyze_results(
    results_dir: Path,
    out_path: Path,
    event_log: EventLogger | None = None,
) -> dict:
    """Walk every per-category result file from a BFCL run, classify failures.

    Args:
        results_dir: directory holding BFCL prediction JSONL files.
        out_path:    where to write the aggregated report (json).
        event_log:   optional EventLogger for streaming JSONL event output.
                     Pass None (default) to skip structured event logging.

    Returns a dict with keys:
        total_examples_seen  : int
        by_category          : {v1_category: count}   (V1-compatible)
        examples             : list of per-example dicts (capped at 200)
        taxonomy_v2          : {by_v2_category: {category: count}}  (V2)
    """
    counters: dict[str, int] = {}
    v2_counters: dict[str, int] = {}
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
            example_id = str(row.get("id") or row.get("idx") or "")

            # Annotate with source file so _classify_row_v2 can use category context.
            row["_source_file"] = f.name

            # V2 classification (FailureRecord list)
            failure_records = _classify_row_v2(row)

            if not failure_records:
                continue

            # V1 counters (backwards-compatible by_category)
            v1_cats = records_to_v1_categories(failure_records)
            for c in v1_cats:
                counters[c] = counters.get(c, 0) + 1

            # V2 counters
            for k, n in records_to_v2_counter(failure_records).items():
                v2_counters[k] = v2_counters.get(k, 0) + n

            example_entry: dict = {
                "file": f.name,
                "id": example_id or None,
                "categories": v1_cats,           # V1-compatible
                "failure_records": [r.to_dict() for r in failure_records],  # V2
                "expected": row.get("ground_truth") or row.get("possible_answer"),
                "got": row.get("result") or row.get("model_response"),
            }
            examples.append(example_entry)

            # Optional event logging
            if event_log is not None:
                event_log.log_failure(
                    failure_records,
                    example_id=example_id or None,
                    source_file=f.name,
                )

    report = {
        "total_examples_seen": total,
        "by_category": counters,                     # V1-compatible (unchanged shape)
        "examples": examples[:200],                  # cap so the file stays browsable
        "taxonomy_v2": {"by_v2_category": v2_counters},  # V2 addition
    }
    write_json_atomic(out_path, report)
    log.info("Wrote failure analysis to %s", out_path)
    return report


# ---------------------------------------------------------------------------
# Classifier — V1 public API (unchanged return type)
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
        List of V1 failure category strings. Empty = output appears valid.
    """
    row: dict = {"result": text}
    if tools:
        row["function"] = tools
    if expected:
        row["ground_truth"] = expected
    return _classify_row(row)


def classify_output_v2(
    text: str,
    tools: list[dict] | None = None,
    expected: str | None = None,
) -> list[FailureRecord]:
    """V2 version of classify_output — returns structured FailureRecords.

    Same semantics as classify_output() but returns FailureRecord objects
    with richer metadata (tool_name, field_path, parser_strategy, etc.).
    """
    row: dict = {"result": text}
    if tools:
        row["function"] = tools
    if expected:
        row["ground_truth"] = expected
    return _classify_row_v2(row)


def _classify_row(row: dict) -> list[str]:
    """Return zero or more V1 failure category strings for one BFCL row.

    Delegates to _classify_row_v2() and projects the FailureRecord list back
    to V1 strings.  Return type and semantics are unchanged.
    """
    return records_to_v1_categories(_classify_row_v2(row))


# ---------------------------------------------------------------------------
# Classifier — V2 internal implementation
# ---------------------------------------------------------------------------


def _classify_row_v2(row: dict) -> list[FailureRecord]:
    """Return zero or more FailureRecords for one BFCL row.

    The "result" field is what the model produced; "possible_answer" or
    "ground_truth" is what BFCL considered correct. Schemas vary across
    BFCL versions so we accept several field names.

    Empty list means the output appears correct (or the row had no parseable
    content to classify).
    """
    raw = _get_model_text(row)
    if raw is None:
        return []

    candidates = parse_tool_calls(raw)
    expected = _get_expected(row)

    # BFCL irrelevance/live_relevance categories expect NO tool call — a missing
    # call is correct behavior there, not a failure.
    source_file = row.get("_source_file", "").lower()
    is_no_call_expected = bool(re.search(r"irrelevance|live_relevance", source_file))

    records: list[FailureRecord] = []

    if not candidates:
        # Model produced text but no parseable call.
        if is_no_call_expected:
            return []   # correct: refusal category, no call is the right answer
        if expected and _expected_is_refusal(expected):
            return []   # correct: the model correctly refused
        records.append(FailureRecord(
            category=FailureCategory.NO_TOOL_CALL,
            detail="model output contained no parseable tool call",
        ))
        return records

    # Collect parser-level failures (candidates where parsed is None).
    for c in candidates:
        if c.parsed is not None:
            continue
        # Distinguish partial JSON from fully malformed.
        if c.failure_type == PARSER_FAILURE_PARTIAL_JSON:
            cat = FailureCategory.PARTIAL_JSON
        else:
            cat = FailureCategory.MALFORMED_JSON
        records.append(FailureRecord(
            category=cat,
            detail=c.error,
            parser_strategy=c.strategy_used,
        ))

    # Behavioral checks — apply before schema checks; they short-circuit.
    if expected and _expected_is_clarification(expected):
        records.append(FailureRecord(
            category=FailureCategory.SHOULD_HAVE_CLARIFIED,
            detail="expected clarifying question, model produced tool call",
        ))
        return records

    if expected and _expected_is_refusal(expected):
        records.append(FailureRecord(
            category=FailureCategory.SHOULD_HAVE_REFUSED,
            detail="expected refusal, model produced tool call",
        ))
        return records

    # Schema / semantic checks on each successfully parsed candidate.
    # BFCL result files (e.g. BFCL_v4_parallel_result.json) only contain
    # {id, result, latency, ...} — the 'function' schema field is absent.
    # Without schemas, validate_call marks every named tool as hallucinated,
    # producing ~90% false-positive tool_hallucination counts on a well-trained
    # model. Skip schema checks entirely when no tool specs are available.
    expected_calls = _normalize_expected_calls(expected)
    available_tools = row.get("function") or row.get("functions") or []
    tools = _wrap_tools(available_tools)

    seen_cats: set[str] = set()

    if tools:
        for c in candidates:
            if c.parsed is None:
                continue
            match = _best_expected_match(c.parsed, expected_calls)
            expected_name = match["name"] if match else None
            v = validate_call(c, tools, expected_tool_name=expected_name)

            for v_cat, v_msg in zip(v.categories, v.messages):
                if v_cat in seen_cats:
                    continue
                seen_cats.add(v_cat)

                # Map V1 validator category → V2 FailureCategory with richer context.
                if v_cat == "wrong_tool":
                    if v.hallucinated_tool_name is not None:
                        # The tool was not in the available list at all.
                        fc = FailureCategory.TOOL_HALLUCINATION
                        tool_name = v.hallucinated_tool_name
                    else:
                        fc = FailureCategory.WRONG_TOOL
                        tool_name = c.parsed["name"]
                    records.append(FailureRecord(
                        category=fc,
                        detail=v_msg,
                        tool_name=tool_name,
                        parser_strategy=c.strategy_used,
                    ))
                elif v_cat == "missing_arguments":
                    records.append(FailureRecord(
                        category=FailureCategory.MISSING_ARGUMENTS,
                        detail=v_msg,
                        tool_name=v.normalized_tool_name or c.parsed["name"],
                        field_path=_extract_field_path(v_msg),
                        parser_strategy=c.strategy_used,
                    ))
                elif v_cat == "hallucinated_arguments":
                    records.append(FailureRecord(
                        category=FailureCategory.ARGUMENT_DRIFT,
                        detail=v_msg,
                        tool_name=v.normalized_tool_name or c.parsed["name"],
                        field_path=_extract_field_path(v_msg),
                        parser_strategy=c.strategy_used,
                    ))
                elif v_cat == "type_mismatch":
                    records.append(FailureRecord(
                        category=FailureCategory.TYPE_MISMATCH,
                        detail=v_msg,
                        tool_name=v.normalized_tool_name or c.parsed["name"],
                        field_path=_extract_field_path(v_msg),
                        parser_strategy=c.strategy_used,
                    ))
                elif v_cat == "invalid_json":
                    records.append(FailureRecord(
                        category=FailureCategory.MALFORMED_JSON,
                        detail=v_msg,
                        parser_strategy=c.strategy_used,
                    ))
                else:
                    # Unknown V1 category — preserve as UNKNOWN.
                    records.append(FailureRecord(
                        category=FailureCategory.UNKNOWN,
                        detail=f"{v_cat}: {v_msg}",
                        parser_strategy=c.strategy_used,
                    ))

    # Heuristic: if the model wrapped its call in long prose → FORMAT_DRIFT.
    if _has_unnecessary_prose(raw):
        if FailureCategory.FORMAT_DRIFT.value not in {r.category.value for r in records}:
            records.append(FailureRecord(
                category=FailureCategory.FORMAT_DRIFT,
                detail="tool call wrapped in unnecessary prose",
            ))

    return records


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


def _extract_field_path(message: str) -> str | None:
    """Pull the leading field path from a jsonschema error message string.

    ValidationResult.messages entries follow the format "<path>: <detail>"
    produced by _format_error() in tool_call_validator.py.  Returns the path
    portion, or None if it cannot be found.
    """
    if ": " in message:
        path = message.split(": ", 1)[0].strip()
        return path if path and path != "<root>" else None
    return None
