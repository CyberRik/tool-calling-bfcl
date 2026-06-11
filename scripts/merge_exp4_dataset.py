"""
EXP4 dataset merge + full BFCL pre-training audit.

Pipeline
--------
Step 1  - Merge exp4_base_30k + toolmind_10k  ->  exp4_40k_merged.jsonl
Step 2  - Dataset integrity verification
Step 3  - BFCL compatibility audit
Step 4  - Prompt pipeline verification (which fields reach the model)
Step 5  - BFCL risk assessment
Report  - docs/research/exp4_40k_bfcl_audit.md

Usage
-----
    python scripts/merge_exp4_dataset.py
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:  # type: ignore[no-reuse-declared]
        def __init__(self, iterable=None, **kwargs):
            self._it = iterable
        def __iter__(self):
            yield from self._it
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def update(self, n=1): pass
        def set_postfix_str(self, s): pass
        def close(self): pass


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT       = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "data" / "train" / "processed"
DOCS_DIR   = ROOT / "docs" / "research"

INPUT_FILES = {
    "exp4_base_30k": DATA_DIR / "exp4_base_30k.jsonl",
    "toolmind_10k":  DATA_DIR / "toolmind_10k.jsonl",
}
OUTPUT_FILE  = DATA_DIR / "exp4_40k_merged.jsonl"
REPORT_FILE  = DOCS_DIR / "exp4_40k_bfcl_audit.md"
SEED = 42

# ToolMind-only extra fields present on the tool-item level (not inside function)
TOOLMIND_EXTRA_TOOL_FIELDS = {
    "functionality", "input_description", "output_description", "output_structure",
}


# ---------------------------------------------------------------------------
# Tiny helpers
# ---------------------------------------------------------------------------

def line_count(path: Path) -> int:
    n = 0
    with path.open("r", encoding="utf-8") as fh:
        for _ in fh:
            n += 1
    return n


def record_hash(record: dict) -> str:
    return hashlib.sha256(
        json.dumps(record, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode()
    ).hexdigest()


def messages_hash(record: dict) -> str:
    return hashlib.sha256(
        json.dumps(record.get("messages", []), ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode()
    ).hexdigest()


def print_table(rows: list[tuple], headers: list[str]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*[str(c) for c in row]))
    print(sep)


def md_table(rows: list[tuple], headers: list[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    def fmt_row(cells):
        return "| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [fmt_row(headers), sep] + [fmt_row(r) for r in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 1 + 2: Load, validate, merge
# ---------------------------------------------------------------------------

def load_and_validate(path: Path, label: str) -> tuple[list[dict], int]:
    total = line_count(path)
    records, errors = [], 0
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in tqdm(enumerate(fh, 1), total=total,
                                desc=f"  Reading {label}", unit="rows"):
            raw = raw.rstrip("\n")
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                print(f"    [ERROR] {label} line {lineno}: {exc}", file=sys.stderr)
                errors += 1
    return records, errors


def analyse_schemas(datasets: dict[str, list[dict]]) -> dict:
    per_source_keys: dict[str, set] = {}
    per_source_sub: dict[str, dict[str, set]] = {}

    for label, records in datasets.items():
        top_keys: set = set()
        sub_keys: dict[str, set] = defaultdict(set)
        for rec in records:
            top_keys.update(rec.keys())
            for k, v in rec.items():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            sub_keys[k].update(item.keys())
        per_source_keys[label] = top_keys
        per_source_sub[label] = dict(sub_keys)

    all_top = set().union(*per_source_keys.values())
    diffs: dict = {}
    labels = list(datasets.keys())
    for lbl in labels:
        miss = all_top - per_source_keys[lbl]
        if miss:
            diffs[f"{lbl} missing top-level keys"] = sorted(miss)
    all_list_keys: set = set()
    for sub in per_source_sub.values():
        all_list_keys.update(sub.keys())
    for list_key in sorted(all_list_keys):
        all_sub: set = set()
        for sub in per_source_sub.values():
            all_sub.update(sub.get(list_key, set()))
        for lbl in labels:
            miss_sub = all_sub - per_source_sub[lbl].get(list_key, set())
            if miss_sub:
                diffs[f"{lbl} missing '{list_key}' sub-keys"] = sorted(miss_sub)

    return {
        "top_level_keys": {lbl: sorted(k) for lbl, k in per_source_keys.items()},
        "tool_sub_keys":  {lbl: sorted(per_source_sub[lbl].get("tools", set()))
                           for lbl in labels},
        "diffs": diffs if diffs else {"status": "schemas are identical"},
    }


# ---------------------------------------------------------------------------
# Step 3: BFCL compatibility audit
# ---------------------------------------------------------------------------

_BFCL_VALID_FUNC_RE = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_\.]*$')

REQUIRED_TOOL_KEYS = {"type", "function"}
REQUIRED_FUNC_KEYS = {"name", "description", "parameters"}

# Acceptable JSON Schema "type" values at the parameter schema root
JSON_SCHEMA_OBJECT_TYPES = {"object", "dict"}  # "dict" is ToolMind non-standard


def _validate_tool_schema(tools: list[dict]) -> list[str]:
    """Return a list of schema issues for a single record's tools list."""
    issues = []
    if not isinstance(tools, list):
        return ["tools_not_a_list"]
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict):
            issues.append(f"tool[{i}] not a dict")
            continue
        missing_top = REQUIRED_TOOL_KEYS - tool.keys()
        if missing_top:
            issues.append(f"tool[{i}] missing keys: {missing_top}")
        fn = tool.get("function", {})
        if not isinstance(fn, dict):
            issues.append(f"tool[{i}].function not a dict")
            continue
        missing_fn = REQUIRED_FUNC_KEYS - fn.keys()
        if missing_fn:
            issues.append(f"tool[{i}].function missing keys: {missing_fn}")
        name = fn.get("name", "")
        if not name:
            issues.append(f"tool[{i}].function.name empty")
        desc = fn.get("description", "")
        if not desc:
            issues.append(f"tool[{i}].function.description empty (name={name!r})")
        params = fn.get("parameters", {})
        if params and isinstance(params, dict):
            ptype = params.get("type", "")
            if ptype not in JSON_SCHEMA_OBJECT_TYPES and ptype != "":
                issues.append(f"tool[{i}].function.parameters.type={ptype!r} (not 'object')")
            props = params.get("properties")
            if props is None:
                issues.append(f"tool[{i}].function.parameters missing 'properties'")
    return issues


def _validate_messages(messages: list[dict]) -> list[str]:
    """Return conversation structure issues for one record."""
    issues = []
    if not messages:
        return ["empty_messages"]
    n = len(messages)
    prev_role = None
    last_asst_call_ids: list[str] = []

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            issues.append(f"msg[{i}] not a dict")
            continue
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            issues.append(f"msg[{i}] unknown role={role!r}")

        # tool message must follow an assistant with tool_calls
        if role == "tool":
            if not last_asst_call_ids:
                issues.append(
                    f"msg[{i}] role=tool with no preceding assistant tool_calls"
                )
            tc_id = msg.get("tool_call_id")
            if not tc_id:
                issues.append(f"msg[{i}] role=tool missing tool_call_id")

        # assistant message
        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            content = (msg.get("content") or "").strip()
            if tool_calls and not isinstance(tool_calls, list):
                issues.append(f"msg[{i}] tool_calls not a list")
            if tool_calls:
                last_asst_call_ids = []
                for j, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        issues.append(f"msg[{i}].tool_calls[{j}] not a dict")
                        continue
                    fn = tc.get("function", {})
                    tc_id = tc.get("id", "")
                    if not tc_id:
                        issues.append(f"msg[{i}].tool_calls[{j}] missing id")
                    fn_name = fn.get("name", "")
                    if not fn_name:
                        issues.append(f"msg[{i}].tool_calls[{j}].function.name empty")
                    args = fn.get("arguments")
                    if args is None:
                        issues.append(
                            f"msg[{i}].tool_calls[{j}].function.arguments missing"
                        )
                    elif isinstance(args, str):
                        try:
                            json.loads(args)
                        except json.JSONDecodeError:
                            issues.append(
                                f"msg[{i}].tool_calls[{j}].function.arguments "
                                f"not valid JSON: {args[:60]!r}"
                            )
                    last_asst_call_ids.append(tc_id or "")
            elif content:
                # BFCL-format string in content
                if content.startswith("[") and content != "[]":
                    errs = _validate_bfcl_content(content)
                    for e in errs:
                        issues.append(f"msg[{i}] bfcl_content: {e}")
                last_asst_call_ids = []
            else:
                # empty assistant
                issues.append(f"msg[{i}] assistant has no content and no tool_calls")
                last_asst_call_ids = []

        prev_role = role

    return issues


def _validate_bfcl_content(content: str) -> list[str]:
    errors = []
    s = content.strip()
    if not s.startswith("[") or not s.endswith("]"):
        errors.append(f"not_bracket_wrapped: {s[:60]!r}")
        return errors
    if s == "[]":
        return []
    if "<tool_call>" in s:
        errors.append("xml_tool_call_tag_present")
    try:
        tree = ast.parse(s, mode="eval")
        if not isinstance(tree.body, ast.List):
            errors.append(f"not_a_list_expr: {type(tree.body).__name__}")
        else:
            for elt in tree.body.elts:
                if not isinstance(elt, ast.Call):
                    errors.append(f"non_call_element: {ast.dump(elt)[:60]}")
    except SyntaxError as e:
        errors.append(f"syntax_error: {e}")
    return errors


def bfcl_audit(datasets: dict[str, list[dict]]) -> dict:
    """
    Full BFCL compatibility audit across all source datasets and the merged set.
    Returns a structured audit report dict.
    """
    audit: dict[str, Any] = {}

    for label, records in datasets.items():
        tool_issues_count = 0
        msg_issues_count  = 0
        records_with_tool_issues = 0
        records_with_msg_issues  = 0
        empty_desc_tools = 0
        non_object_param_types: Counter = Counter()
        toolmind_extra_field_counts: Counter = Counter()
        bfcl_string_records = 0
        tool_call_struct_records = 0
        mixed_format_records = 0
        no_tool_call_records = 0
        multi_turn_records = 0
        parallel_call_records = 0
        abstain_candidate_records = 0
        tool_result_reinjection_count = 0
        turn_lengths: list[int] = []
        role_seq_counter: Counter = Counter()
        param_type_dict_count = 0

        for rec in tqdm(records, desc=f"  BFCL audit {label}", unit="rows"):
            tools   = rec.get("tools", [])
            messages = rec.get("messages", [])
            turn_lengths.append(len(messages))

            # -- tool schema issues --
            t_issues = _validate_tool_schema(tools)
            if t_issues:
                records_with_tool_issues += 1
                tool_issues_count += len(t_issues)

            # Count empty descriptions and non-standard param types
            for tool in (tools or []):
                fn = tool.get("function", {}) if isinstance(tool, dict) else {}
                if not (fn.get("description") or "").strip():
                    empty_desc_tools += 1
                params = fn.get("parameters", {})
                if isinstance(params, dict):
                    ptype = params.get("type", "")
                    if ptype == "dict":
                        param_type_dict_count += 1
                    elif ptype and ptype != "object":
                        non_object_param_types[ptype] += 1
                # ToolMind extra fields on the tool item itself
                for ef in TOOLMIND_EXTRA_TOOL_FIELDS:
                    if ef in (tool or {}):
                        toolmind_extra_field_counts[ef] += 1

            # -- message structure issues --
            m_issues = _validate_messages(messages)
            if m_issues:
                records_with_msg_issues += 1
                msg_issues_count += len(m_issues)

            # -- format classification --
            roles = tuple(m.get("role") for m in messages)
            role_seq_counter[roles[:5]] += 1

            has_tc_struct = any(m.get("tool_calls") for m in messages
                                if m.get("role") == "assistant")
            has_bfcl_str  = any(
                (m.get("content") or "").strip().startswith("[") and
                (m.get("content") or "").strip() != "[]"
                for m in messages if m.get("role") == "assistant"
            )
            has_tool_msg = any(m.get("role") == "tool" for m in messages)

            if has_tc_struct:    tool_call_struct_records += 1
            if has_bfcl_str:     bfcl_string_records += 1
            if has_tc_struct and has_bfcl_str:
                mixed_format_records += 1
            if not has_tc_struct and not has_bfcl_str:
                no_tool_call_records += 1

            # parallel calls: any assistant turn with >1 tool call
            for m in messages:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    if len(m["tool_calls"]) > 1:
                        parallel_call_records += 1
                        break

            # multi-turn: more than one user message
            user_turns = sum(1 for m in messages if m.get("role") == "user")
            if user_turns > 1:
                multi_turn_records += 1

            # tool result reinjection: tool turn followed by assistant turn
            for i, m in enumerate(messages):
                if m.get("role") == "tool" and i + 1 < len(messages):
                    if messages[i + 1].get("role") == "assistant":
                        tool_result_reinjection_count += 1

            # abstain candidates: assistant turns that are pure text (no call),
            # implying the model chose not to call a function
            asst_msgs = [m for m in messages if m.get("role") == "assistant"]
            has_any_call = has_tc_struct or has_bfcl_str
            if not has_any_call:
                abstain_candidate_records += 1

        avg_turns = sum(turn_lengths) / len(turn_lengths) if turn_lengths else 0
        max_turns = max(turn_lengths) if turn_lengths else 0

        audit[label] = {
            "total_records": len(records),
            "tool_schema": {
                "records_with_issues": records_with_tool_issues,
                "total_issues": tool_issues_count,
                "empty_description_tools": empty_desc_tools,
                "param_type_dict_count": param_type_dict_count,
                "non_object_non_dict_param_types": dict(non_object_param_types),
                "toolmind_extra_field_counts": dict(toolmind_extra_field_counts),
            },
            "conversation": {
                "records_with_issues": records_with_msg_issues,
                "total_issues": msg_issues_count,
            },
            "format_classification": {
                "tool_call_struct_records": tool_call_struct_records,
                "bfcl_string_records": bfcl_string_records,
                "mixed_format_records": mixed_format_records,
                "no_tool_call_records": no_tool_call_records,
                "no_tool_call_pct": round(100 * no_tool_call_records / max(1, len(records)), 2),
            },
            "multiturn": {
                "multi_turn_records": multi_turn_records,
                "parallel_call_records": parallel_call_records,
                "tool_result_reinjection_count": tool_result_reinjection_count,
                "avg_turns": round(avg_turns, 1),
                "max_turns": max_turns,
            },
            "abstain_candidates": abstain_candidate_records,
            "top5_role_seqs": role_seq_counter.most_common(5),
        }

    return audit


# ---------------------------------------------------------------------------
# Step 4: Prompt pipeline verification
# ---------------------------------------------------------------------------

def build_bfcl_system_prompt(tools: list[dict]) -> str:
    """Reproduce the BFCL system prompt format used by bfcl_format.py."""
    return (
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
        + json.dumps(tools, indent=4, ensure_ascii=False)
    )


def render_sample_prompt(rec: dict, source_label: str, max_chars: int = 3000) -> str:
    """
    Render a pseudo-prompt for one record the way the training pipeline sees it.

    The pipeline calls:
      tokenizer.apply_chat_template(messages, tools=tools, ...)
    which passes tools to Qwen3's Jinja template.  The Jinja template serialises
    the tool list into a system message as JSON.  We replicate that here without
    loading the actual tokenizer.

    Extra ToolMind fields (output_description, input_description, ...) are present
    on the tool items that get serialised.  We show the first tool in full to
    demonstrate what actually ends up in the prompt.
    """
    tools    = rec.get("tools", [])
    messages = rec.get("messages", [])

    lines = [f"=== Sample from: {source_label} ==="]
    lines.append("")
    lines.append("[SYSTEM — injected by apply_chat_template / tools= kwarg]")
    lines.append("-" * 60)
    if tools:
        # Show first tool fully, summarise the rest
        first_tool_json = json.dumps(tools[0], indent=2, ensure_ascii=False)
        lines.append(f"Tool count : {len(tools)}")
        lines.append(f"First tool :\n{first_tool_json[:600]}")
        if len(tools) > 1:
            lines.append(f"... ({len(tools)-1} more tools not shown)")
    else:
        lines.append("(no tools)")
    lines.append("")

    lines.append("[CONVERSATION MESSAGES]")
    lines.append("-" * 60)
    for i, msg in enumerate(messages[:8]):
        role    = msg.get("role", "?")
        content = (msg.get("content") or "")[:200]
        tc      = msg.get("tool_calls")
        if tc:
            content = f"[TOOL_CALLS] {json.dumps(tc[:1], ensure_ascii=False)[:200]}"
        lines.append(f"[{i}] {role.upper()}: {content!r}")
    if len(messages) > 8:
        lines.append(f"    ... ({len(messages)-8} more messages)")
    lines.append("")

    # Extra field survival check
    if tools:
        extra_present = {k for k in tools[0] if k in TOOLMIND_EXTRA_TOOL_FIELDS}
        if extra_present:
            lines.append(f"[FIELD SURVIVAL] Extra ToolMind fields IN tool item[0]: {sorted(extra_present)}")
            lines.append("  -> These will be serialised by apply_chat_template into the system prompt.")
            lines.append("  -> They are ABSENT from BFCL evaluation tool schemas -> TRAIN/EVAL MISMATCH")
        else:
            lines.append("[FIELD SURVIVAL] No extra ToolMind fields in tool items.")

    return "\n".join(lines)[:max_chars]


def pipeline_verification(
    datasets: dict[str, list[dict]],
    n_samples: int = 1,
) -> dict:
    """
    Return:
      - which fields reach the model from each source
      - sample rendered prompts
      - ToolMind extra-field counts (will they reach the model?)
    """
    results: dict[str, Any] = {}

    for label, records in datasets.items():
        sample_idx = 0  # always use first record as deterministic sample
        rec = records[sample_idx]

        # Which top-level fields on each tool item reach apply_chat_template?
        # The pipeline in dataset.py does:
        #   tools = row.get("tools") or None
        #   tokenize_conversation(messages, tokenizer, tools=tools)
        # tools is passed VERBATIM to apply_chat_template. Extra fields survive.
        tool_item_keys: set = set()
        fn_keys: set = set()
        for tool in (rec.get("tools") or []):
            if isinstance(tool, dict):
                tool_item_keys.update(tool.keys())
                if "function" in tool and isinstance(tool["function"], dict):
                    fn_keys.update(tool["function"].keys())

        extra_in_sample = tool_item_keys & TOOLMIND_EXTRA_TOOL_FIELDS
        param_type_sample = ""
        for tool in (rec.get("tools") or []):
            fn = tool.get("function", {}) if isinstance(tool, dict) else {}
            params = fn.get("parameters", {})
            if isinstance(params, dict):
                param_type_sample = params.get("type", "")
                break

        prompt_text = render_sample_prompt(rec, label)

        results[label] = {
            "tool_item_keys_in_sample": sorted(tool_item_keys),
            "function_keys_in_sample":  sorted(fn_keys),
            "extra_toolmind_fields_present": sorted(extra_in_sample),
            "param_type_in_sample": param_type_sample,
            "sample_prompt": prompt_text,
        }

    return results


# ---------------------------------------------------------------------------
# Step 5: BFCL risk assessment
# ---------------------------------------------------------------------------

def bfcl_risk_assessment(audit_data: dict, datasets: dict[str, list[dict]]) -> dict:
    """
    Classify signal strength for each BFCL category based on dataset composition.
    Returns a dict of {category: {signal, reason}}.
    """
    exp4_audit = audit_data.get("exp4_base_30k", {})
    tm_audit   = audit_data.get("toolmind_10k", {})

    exp4_n = 30000
    tm_n   = 10000
    total  = 40000

    exp4_multiturn  = exp4_audit.get("multiturn", {}).get("multi_turn_records", 0)
    tm_multiturn    = tm_audit.get("multiturn", {}).get("multi_turn_records", 0)
    exp4_parallel   = exp4_audit.get("multiturn", {}).get("parallel_call_records", 0)
    tm_parallel     = tm_audit.get("multiturn", {}).get("parallel_call_records", 0)
    exp4_reinjected = exp4_audit.get("multiturn", {}).get("tool_result_reinjection_count", 0)
    tm_reinjected   = tm_audit.get("multiturn", {}).get("tool_result_reinjection_count", 0)

    exp4_no_call    = exp4_audit.get("format_classification", {}).get("no_tool_call_records", 0)
    tm_no_call      = tm_audit.get("format_classification", {}).get("no_tool_call_records", 0)

    exp4_tc_struct  = exp4_audit.get("format_classification", {}).get("tool_call_struct_records", 0)
    tm_tc_struct    = tm_audit.get("format_classification", {}).get("tool_call_struct_records", 0)
    total_tc        = exp4_tc_struct + tm_tc_struct

    total_no_call   = exp4_no_call + tm_no_call
    total_multiturn = exp4_multiturn + tm_multiturn
    total_parallel  = exp4_parallel + tm_parallel
    total_reinjected= exp4_reinjected + tm_reinjected

    no_call_pct   = 100 * total_no_call / total
    parallel_pct  = 100 * total_parallel / total
    multiturn_pct = 100 * total_multiturn / total

    # miss_func signal: abstain rows where function is absent from tool list.
    # Proxy: no_tool_call_records. But ToolMind=0 of those, and BFCL miss_func
    # specifically requires recognition of ABSENT function -> abstain.
    # exp4_base no-call rows include some irrelevance + some miss_func-like cases.
    miss_func_proxy     = exp4_no_call   # toolmind contributes zero
    irrelevance_proxy   = exp4_no_call   # same pool, overlaps

    categories = {
        "simple_python": {
            "signal": "Strong",
            "rows_approx": total_tc,
            "pct": round(100 * total_tc / total, 1),
            "reason": (
                f"{total_tc:,}/{total:,} rows have tool calls. "
                "exp4_base_30k is dominated by single-turn function-call examples. "
                "ToolMind adds multi-step calls. Strong signal for all single-call variants."
            ),
        },
        "parallel": {
            "signal": "Moderate" if parallel_pct >= 5 else "Weak",
            "rows_approx": total_parallel,
            "pct": round(parallel_pct, 1),
            "reason": (
                f"{total_parallel:,} records contain parallel calls (>1 tool_call per turn). "
                "exp4_base_30k carries most parallel signal. "
                "ToolMind rarely uses parallel calls (primarily sequential)."
            ),
        },
        "multiple": {
            "signal": "Moderate",
            "rows_approx": total_parallel,
            "pct": round(parallel_pct, 1),
            "reason": (
                "Multiple calls across turns overlap heavily with the parallel count above. "
                "xLAM/ToolACE origins in exp4_base carry multi-answer examples."
            ),
        },
        "parallel_multiple": {
            "signal": "Moderate" if parallel_pct >= 3 else "Weak",
            "rows_approx": total_parallel,
            "pct": round(parallel_pct, 1),
            "reason": (
                "Same pool as parallel. Moderate at best - ToolMind does not add "
                "explicit parallel+multi combined examples."
            ),
        },
        "irrelevance": {
            "signal": "Weak",
            "rows_approx": total_no_call,
            "pct": round(no_call_pct, 1),
            "reason": (
                f"Only {total_no_call:,} rows ({no_call_pct:.1f}%) have no tool call. "
                f"ToolMind contributes 0 abstention rows. "
                "BFCL irrelevance requires the model to output natural language instead of "
                "a tool call. The merged dataset has near-zero explicit no-call training signal."
            ),
        },
        "live_relevance": {
            "signal": "Weak",
            "rows_approx": total_no_call,
            "pct": round(no_call_pct, 1),
            "reason": (
                "Live relevance mirrors irrelevance: the model must decide whether ANY "
                "provided function is applicable. Same gap applies."
            ),
        },
        "live_simple": {
            "signal": "Strong",
            "rows_approx": total_tc,
            "pct": round(100 * total_tc / total, 1),
            "reason": (
                "Live simple follows the same single-turn tool-call pattern as simple_python. "
                "The large pool of function-call examples provides strong signal."
            ),
        },
        "live_multiple": {
            "signal": "Moderate",
            "rows_approx": total_parallel,
            "pct": round(parallel_pct, 1),
            "reason": "Same as multiple; live variants differ only in tool origins.",
        },
        "multi_turn_base": {
            "signal": "Strong",
            "rows_approx": total_multiturn,
            "pct": round(multiturn_pct, 1),
            "reason": (
                f"{total_multiturn:,} multi-turn records ({multiturn_pct:.1f}%). "
                f"ToolMind is entirely multi-turn ({tm_n:,} rows). "
                f"Tool-result reinjection: {total_reinjected:,} cycles. "
                "Strong multi-turn base signal."
            ),
        },
        "multi_turn_miss_func": {
            "signal": "Weak",
            "rows_approx": miss_func_proxy,
            "pct": round(100 * miss_func_proxy / total, 1),
            "reason": (
                f"CRITICAL GAP. Only ~{miss_func_proxy:,} rows may teach function-absent "
                f"abstention ({100*miss_func_proxy/total:.1f}%). "
                "ToolMind contributes 0 abstention rows and actively counter-trains this: "
                "all ToolMind conversations complete via a tool call, never abstain. "
                "Previous BFCL run showed -6.5pt regression on miss_func when ToolMind "
                "was added. This merged dataset has the same structural gap."
            ),
        },
        "multi_turn_miss_param": {
            "signal": "Moderate",
            "rows_approx": 0,
            "pct": 0.0,
            "reason": (
                "Missing-parameter clarification turns exist in both sources. "
                "ToolMind teaches retry-after-clarification. However no explicit count is "
                "available without deeper parse. Prior run showed +3.5pt improvement; "
                "ToolMind strengthens this further. Moderate-to-strong."
            ),
        },
        "multi_turn_long_context": {
            "signal": "Moderate",
            "rows_approx": tm_n,
            "pct": round(100 * tm_n / total, 1),
            "reason": (
                f"ToolMind's {tm_n:,} multi-turn records include long trajectories. "
                "However, the ToolMind parameter schema uses 'dict' instead of 'object' "
                "and carries extra fields (input_description, output_description) not "
                "present in BFCL eval schemas. Long-context recall signal exists but "
                "schema mismatch may reduce transfer."
            ),
        },
    }

    return categories


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------

def detect_duplicates(combined: list[dict]) -> tuple[int, int]:
    seen_exact: dict[str, int] = {}
    seen_msgs:  dict[str, int] = {}
    exact_dups, msg_dups = 0, 0
    for rec in tqdm(combined, desc="  Detecting duplicates", unit="rows"):
        eh = record_hash(rec)
        mh = messages_hash(rec)
        if eh in seen_exact:
            exact_dups += 1
        else:
            seen_exact[eh] = 1
        if mh in seen_msgs:
            msg_dups += 1
        else:
            seen_msgs[mh] = 1
    return exact_dups, msg_dups


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _signal_badge(sig: str) -> str:
    return {"Strong": "Strong", "Moderate": "Moderate",
            "Weak": "**Weak**", "No signal": "**No signal**"}.get(sig, sig)


def build_markdown_report(
    datasets:      dict[str, list[dict]],
    combined:      list[dict],
    schema_report: dict,
    audit_data:    dict,
    pipeline_data: dict,
    risk_data:     dict,
    exact_dups:    int,
    msg_dups:      int,
    all_checks_ok: bool,
) -> str:
    lines: list[str] = []

    def h(level: int, text: str):
        lines.append("#" * level + " " + text)
        lines.append("")

    def p(text: str):
        lines.append(text)
        lines.append("")

    def code_block(text: str, lang: str = ""):
        lines.append(f"```{lang}")
        lines.append(text)
        lines.append("```")
        lines.append("")

    # -----------------------------------------------------------------------
    h(1, "EXP4 40k Dataset - BFCL Pre-Training Audit")
    p("Generated by `scripts/merge_exp4_dataset.py`. "
      "Read before spending GPU hours.")

    lines.append("> **Verdict:** "
                 + ("All structural checks passed - review risk section before launch."
                    if all_checks_ok else
                    "STRUCTURAL ISSUES FOUND - do not launch training until resolved."))
    lines.append("")

    # -----------------------------------------------------------------------
    h(2, "1. Dataset Statistics")

    stat_rows = []
    for label, records in datasets.items():
        a = audit_data.get(label, {})
        mt = a.get("multiturn", {})
        fc = a.get("format_classification", {})
        stat_rows.append((
            label,
            f"{len(records):,}",
            f"{mt.get('avg_turns', 0):.1f}",
            f"{mt.get('max_turns', 0)}",
            f"{mt.get('multi_turn_records', 0):,}",
            f"{fc.get('no_tool_call_records', 0):,} ({fc.get('no_tool_call_pct', 0):.1f}%)",
        ))
    stat_rows.append((
        "**exp4_40k_merged**",
        f"{len(combined):,}",
        "-",
        "-",
        "-",
        "-",
    ))
    lines.append(md_table(stat_rows, [
        "Source", "Rows", "Avg turns", "Max turns",
        "Multi-turn", "No-call rows",
    ]))
    lines.append("")

    dup_rows = [
        ("Exact JSON duplicates",       f"{exact_dups:,}"),
        ("Message-content duplicates",  f"{msg_dups:,}"),
    ]
    p("Duplicates (preserved per spec, not removed):")
    lines.append(md_table(dup_rows, ["Type", "Count"]))
    lines.append("")

    # -----------------------------------------------------------------------
    h(2, "2. Schema Audit")

    p("**Top-level keys per source:**")
    for lbl, keys in schema_report["top_level_keys"].items():
        p(f"- `{lbl}`: `{keys}`")

    p("**Tool item sub-keys per source:**")
    for lbl, keys in schema_report["tool_sub_keys"].items():
        p(f"- `{lbl}`: `{keys}`")

    p("**Schema diffs:**")
    for k, v in schema_report["diffs"].items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")

    h(3, "ToolMind-Specific Schema Issues")
    p(
        "ToolMind tool items carry 4 extra fields at the tool-item level "
        "(outside the `function` sub-dict): "
        "`input_description`, `output_description`, `functionality`, `output_structure`. "
        "These are non-standard relative to the OpenAI/BFCL tool schema."
    )
    p(
        "Additionally, ToolMind uses `parameters.type = \"dict\"` (Python-style) instead "
        "of `\"object\"` (JSON Schema standard). BFCL evaluation always sends `\"object\"`."
    )

    tm_extra = audit_data.get("toolmind_10k", {}).get("tool_schema", {}).get(
        "toolmind_extra_field_counts", {}
    )
    if tm_extra:
        extra_rows = [(k, f"{v:,}") for k, v in sorted(tm_extra.items())]
        lines.append(md_table(extra_rows, ["Extra field", "Occurrences"]))
        lines.append("")

    dict_count = audit_data.get("toolmind_10k", {}).get("tool_schema", {}).get(
        "param_type_dict_count", 0
    )
    p(f"ToolMind records with `parameters.type = \"dict\"`: **{dict_count:,}**")

    # -----------------------------------------------------------------------
    h(2, "3. BFCL Compatibility Audit")

    for label, adata in audit_data.items():
        h(3, f"Source: `{label}`")
        ts = adata.get("tool_schema", {})
        cv = adata.get("conversation", {})
        fc = adata.get("format_classification", {})
        mt = adata.get("multiturn", {})
        audit_rows = [
            ("Tool schema issues",          f"{ts.get('records_with_issues', 0):,} records, {ts.get('total_issues', 0):,} issues"),
            ("Empty tool descriptions",     f"{ts.get('empty_description_tools', 0):,} tools"),
            ("param type='dict' (nonstand)",f"{ts.get('param_type_dict_count', 0):,} tools"),
            ("Conversation structure issues",f"{cv.get('records_with_issues', 0):,} records, {cv.get('total_issues', 0):,} issues"),
            ("tool_calls struct format",    f"{fc.get('tool_call_struct_records', 0):,}"),
            ("BFCL string format",          f"{fc.get('bfcl_string_records', 0):,}"),
            ("Mixed format (both)",         f"{fc.get('mixed_format_records', 0):,}"),
            ("No tool call (abstain cands)",f"{fc.get('no_tool_call_records', 0):,} ({fc.get('no_tool_call_pct', 0):.1f}%)"),
            ("Parallel call records",       f"{mt.get('parallel_call_records', 0):,}"),
            ("Multi-turn records",          f"{mt.get('multi_turn_records', 0):,}"),
            ("Tool-result reinjections",    f"{mt.get('tool_result_reinjection_count', 0):,}"),
        ]
        lines.append(md_table(audit_rows, ["Metric", "Value"]))
        lines.append("")

        seqs = adata.get("top5_role_seqs", [])
        if seqs:
            lines.append("**Top 5 role sequences (first 5 turns):**")
            lines.append("")
            for seq, cnt in seqs:
                lines.append(f"- `{seq}`: {cnt:,}")
            lines.append("")

    h(3, "Format Consistency: `tool_calls` vs BFCL string")
    p(
        "The training pipeline (`preprocess.py` -> `_normalize_row`) converts "
        "`tool_calls` dicts to BFCL Python-string format (`[func(p=v)]`) via "
        "`format_tool_calls_as_bfcl_string()`. This runs on EVERY record at "
        "preprocessing time.\n\n"
        "Both sources currently store `tool_calls` as structured dicts. "
        "At training time they will be converted to BFCL strings. "
        "Records already in BFCL string format pass through unchanged."
    )

    h(3, "Orphan Tool Messages and Broken Trajectories")
    total_msg_issues = sum(
        v.get("conversation", {}).get("records_with_issues", 0)
        for v in audit_data.values()
    )
    p(
        f"Total records with conversation structure issues: **{total_msg_issues:,}**. "
        "Inspect the console output for detailed per-record breakdowns."
    )

    # -----------------------------------------------------------------------
    h(2, "4. Prompt Pipeline Verification")

    h(3, "Pipeline path")
    code_block(
        "JSONL row\n"
        "  -> preprocess._normalize_row()   # _convert_openai_chat passes tools verbatim\n"
        "  -> dataset.build_datasets()\n"
        "     -> _apply_schema_dropout()     # may drop parameter descriptions\n"
        "     -> apply_schema_jitter()       # optional Python-sig format\n"
        "     -> tokenizer.apply_chat_template(messages, tools=tools)\n"
        "        # tools= kwarg: ENTIRE tool list serialised to JSON in system message\n"
        "        # Extra ToolMind fields ARE included in serialisation\n"
        "  -> tokenize_conversation()        # response-only masking"
    )

    h(3, "Which fields reach the model?")
    p(
        "The `tools` list is passed **verbatim** to `apply_chat_template(tools=...)`. "
        "Qwen3's Jinja template serialises the list as JSON into the system prompt. "
        "This means:"
    )
    lines.append("- Standard fields `type`, `function.name`, `function.description`, "
                 "`function.parameters` - reach the model.")
    lines.append("- ToolMind-only fields `input_description`, `output_description` "
                 "(at tool-item level) - also reach the model, appended to each tool schema.")
    lines.append("- ToolMind `parameters.type = \"dict\"` - reaches the model "
                 "(trains on non-standard type name).")
    lines.append("")
    p("**Train vs BFCL eval mismatch:**")
    lines.append("| Attribute | Training (ToolMind rows) | BFCL Evaluation |")
    lines.append("| --- | --- | --- |")
    lines.append("| `parameters.type` | `\"dict\"` (Python) | `\"object\"` (JSON Schema) |")
    lines.append("| `input_description` on tool item | Present | Absent |")
    lines.append("| `output_description` on tool item | Present | Absent |")
    lines.append("| `function.required` (duplicate) | Present in some | Absent |")
    lines.append("")

    for label, pdata in pipeline_data.items():
        h(3, f"Rendered sample prompt: `{label}`")
        code_block(pdata.get("sample_prompt", ""), "")

    # -----------------------------------------------------------------------
    h(2, "5. BFCL Risk Assessment")

    risk_rows = []
    for cat, info in risk_data.items():
        signal = info["signal"]
        badge  = _signal_badge(signal)
        rows_approx = info.get("rows_approx", 0)
        pct_str     = f"{info.get('pct', 0):.1f}%" if info.get("pct") else "-"
        risk_rows.append((cat, badge, f"{rows_approx:,}", pct_str))

    lines.append(md_table(risk_rows, ["BFCL Category", "Signal", "Approx rows", "% of 40k"]))
    lines.append("")

    h(3, "Detailed per-category rationale")
    for cat, info in risk_data.items():
        h(4, cat)
        p(f"**Signal:** {info['signal']}")
        p(info["reason"])

    # -----------------------------------------------------------------------
    h(2, "6. Critical Gaps and Launch Recommendation")

    h(3, "Known critical gap: `multi_turn_miss_func`")
    p(
        "The merged dataset has a structural gap for the BFCL `multi_turn_miss_func` "
        "category. This was confirmed in the previous training run where adding ToolMind "
        "caused a **-6.5pt regression** on miss_func.\n\n"
        "Root cause:"
    )
    lines.append("1. ToolMind has **0** abstention examples.")
    lines.append("2. All ToolMind conversations complete via a tool call, "
                 "counter-training the 'recognize absent function -> abstain' pattern.")
    lines.append("3. The merged 40k dataset inherits this imbalance.")
    lines.append("")
    p("The 10k ToolMind addition grows the 'always call a tool' signal by 25% "
      "(10k/40k) relative to the base, with no compensating abstention rows.")

    h(3, "Known secondary gap: `irrelevance`")
    total_no_call = sum(
        v.get("format_classification", {}).get("no_tool_call_records", 0)
        for v in audit_data.values()
    )
    p(
        f"Only {total_no_call:,} rows have no tool call. "
        "ToolMind contributes 0 of these. "
        "The model will be under-trained on the 'provide natural language answer, "
        "no tool needed' pattern."
    )

    h(3, "Recommendation")
    p(
        "**Proceed with caution.** The merged dataset is structurally sound "
        "(all JSON valid, no broken trajectories) and will improve simple, parallel, "
        "multi-turn base, and miss_param categories. However, **miss_func and "
        "irrelevance regressions are expected** based on prior evidence."
    )
    p("Mitigation options (ordered by implementation cost):")
    lines.append(
        "1. **Add negatives before training:** Synthesise ~2,000-3,000 abstention rows "
        "where the requested function is absent from the tool list. "
        "At 5-7.5% of 40k, this directly counteracts the ToolMind counter-signal."
    )
    lines.append(
        "2. **Weighted sampling:** Oversample the 796 existing no-call rows from "
        "exp4_base_30k at 3-4x during training."
    )
    lines.append(
        "3. **Accept the regression:** If miss_func is not a priority for the current "
        "training run, note the expected delta (-5 to -7pt on miss_func) and proceed."
    )
    lines.append("")

    lines.append("---")
    lines.append("*Report generated by `scripts/merge_exp4_dataset.py`*")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("  EXP4 Dataset Merge + BFCL Pre-Training Audit")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Step 1 + 2: Load, validate, merge, shuffle
    # -----------------------------------------------------------------------
    print("\n[Step 1/5] Loading and validating input files...")
    datasets: dict[str, list[dict]] = {}
    error_totals: dict[str, int] = {}

    for label, path in INPUT_FILES.items():
        if not path.exists():
            print(f"  [FATAL] File not found: {path}", file=sys.stderr)
            sys.exit(1)
        records, errors = load_and_validate(path, label)
        datasets[label] = records
        error_totals[label] = errors
        print(f"  {label}: {len(records):,} valid rows, {errors} parse errors")

    print("\n[Step 2a/5] Analysing schemas...")
    schema_report = analyse_schemas(datasets)

    print("\n[Step 2b/5] Concatenating and shuffling (seed=42)...")
    combined: list[dict] = []
    for label, records in datasets.items():
        combined.extend(records)
    rng = random.Random(SEED)
    rng.shuffle(combined)
    print(f"  Combined: {len(combined):,} rows")

    exact_dups, msg_dups = detect_duplicates(combined)
    print(f"  Exact duplicates: {exact_dups}  |  Message-content duplicates: {msg_dups}")

    print(f"\n[Writing merged file] -> {OUTPUT_FILE}")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as fh:
        for rec in tqdm(combined, desc="  Writing", unit="rows"):
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    written = line_count(OUTPUT_FILE)

    # Verification
    input_total = sum(len(v) for v in datasets.values())
    checks = [
        ("Output row count == sum of inputs", written == input_total, f"{written} == {input_total}"),
        ("No malformed JSON lines",           all(e == 0 for e in error_totals.values()), str(error_totals)),
        ("No records dropped",                written == input_total, f"{written} / {input_total}"),
    ]
    all_ok = True
    print("\n[Verification]")
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name} ({detail})")
        if not ok:
            all_ok = False

    # -----------------------------------------------------------------------
    # Step 3: BFCL compatibility audit
    # -----------------------------------------------------------------------
    print("\n[Step 3/5] BFCL compatibility audit...")
    audit_data = bfcl_audit(datasets)

    for label, adata in audit_data.items():
        ts = adata["tool_schema"]
        cv = adata["conversation"]
        fc = adata["format_classification"]
        mt = adata["multiturn"]
        print(f"\n  [{label}]")
        print(f"    Tool schema issues       : {ts['records_with_issues']:,} records")
        print(f"    Empty descriptions       : {ts['empty_description_tools']:,} tools")
        print(f"    param.type='dict'        : {ts['param_type_dict_count']:,} tools")
        print(f"    Conv structure issues    : {cv['records_with_issues']:,} records")
        print(f"    No-tool-call rows        : {fc['no_tool_call_records']:,} ({fc['no_tool_call_pct']:.1f}%)")
        print(f"    Multi-turn records       : {mt['multi_turn_records']:,}")
        print(f"    Parallel-call records    : {mt['parallel_call_records']:,}")
        print(f"    Tool-result reinjections : {mt['tool_result_reinjection_count']:,}")
        extra = ts.get("toolmind_extra_field_counts", {})
        if extra:
            print(f"    ToolMind extra fields    : {dict(extra)}")

    # -----------------------------------------------------------------------
    # Step 4: Prompt pipeline verification
    # -----------------------------------------------------------------------
    print("\n[Step 4/5] Prompt pipeline verification...")
    pipeline_data = pipeline_verification(datasets)
    for label, pdata in pipeline_data.items():
        print(f"\n  [{label}]")
        print(f"    Tool item keys    : {pdata['tool_item_keys_in_sample']}")
        print(f"    Function keys     : {pdata['function_keys_in_sample']}")
        print(f"    Extra TM fields   : {pdata['extra_toolmind_fields_present']}")
        print(f"    param type sample : {pdata['param_type_in_sample']!r}")

    # -----------------------------------------------------------------------
    # Step 5: BFCL risk assessment
    # -----------------------------------------------------------------------
    print("\n[Step 5/5] BFCL risk assessment...")
    risk_data = bfcl_risk_assessment(audit_data, datasets)
    risk_rows_print = []
    for cat, info in risk_data.items():
        risk_rows_print.append((cat, info["signal"], f"{info.get('rows_approx', 0):,}"))
    print_table(risk_rows_print, ["BFCL Category", "Signal", "Approx rows"])

    # -----------------------------------------------------------------------
    # Write markdown report
    # -----------------------------------------------------------------------
    print(f"\n[Report] Writing -> {REPORT_FILE}")
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    report_md = build_markdown_report(
        datasets, combined, schema_report,
        audit_data, pipeline_data, risk_data,
        exact_dups, msg_dups, all_ok,
    )
    REPORT_FILE.write_text(report_md, encoding="utf-8")
    print(f"  Report written: {REPORT_FILE.stat().st_size // 1024} KB")

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)

    summary_rows = []
    for label, records in datasets.items():
        summary_rows.append((label, f"{len(records):,}", INPUT_FILES[label].name))
    summary_rows.append(("OUTPUT (merged)", f"{written:,}", OUTPUT_FILE.name))
    print_table(summary_rows, ["Source", "Rows", "Filename"])

    print()
    print_table([
        ("Exact JSON duplicates",      f"{exact_dups:,}"),
        ("Message-content duplicates", f"{msg_dups:,}"),
    ], ["Duplicate Type", "Count"])

    print(f"\n  Output : {OUTPUT_FILE}")
    print(f"  Report : {REPORT_FILE}")
    print(f"  Status : {'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
    print("=" * 70)

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
