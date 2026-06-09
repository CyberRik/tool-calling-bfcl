"""
Deep analysis of train_with_toolmind_10k.jsonl for BFCL signal investigation.
Data format: tool calls stored in OpenAI tool_calls field (not BFCL strings).
Run from project root: python scripts/analyze_dataset_patterns.py
"""

import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict

DATA_PATH = Path("data/train/processed/train_with_toolmind_10k.jsonl")
TOOLMIND_PATH = Path("data/train/processed/toolmind_10k.jsonl")


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# structural helpers (OpenAI tool_calls format)

def has_tool_call(msg):
    return bool(msg.get("tool_calls"))


def get_func_names(msg):
    tc = msg.get("tool_calls") or []
    return [t.get("function", {}).get("name", "") for t in tc]


def is_nl_assistant(msg):
    if msg.get("role") != "assistant":
        return False
    content = (msg.get("content") or "").strip()
    return bool(content) and not has_tool_call(msg)


def n_user_turns(msgs):
    return sum(1 for m in msgs if m.get("role") == "user")


def depth_bucket(msgs):
    d = n_user_turns(msgs)
    if d <= 0: return "0-turn"
    if d == 1: return "1-turn"
    if d == 2: return "2-turn"
    if d == 3: return "3-turn"
    if d == 4: return "4-turn"
    return "5+-turn"


# pattern detectors

def p_clarification_before_tool(msgs):
    """NL assistant response appears anywhere before the first tool call."""
    seen_nl = False
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        if is_nl_assistant(m):
            seen_nl = True
        elif has_tool_call(m) and seen_nl:
            return True
    return False


def p_asst_question(msgs):
    """Assistant turn containing '?' before the first tool call."""
    first_tc = next(
        (i for i, m in enumerate(msgs)
         if m.get("role") == "assistant" and has_tool_call(m)), None
    )
    if first_tc is None:
        return False
    for i in range(first_tc):
        m = msgs[i]
        if m.get("role") == "assistant" and "?" in (m.get("content") or ""):
            return True
    return False


def p_user_provides_missing_info(msgs):
    """assistant(NL+?) -> user -> assistant(tool_call) -- user filled in requested info."""
    for i in range(len(msgs) - 2):
        a = msgs[i]; u = msgs[i + 1]
        if (a.get("role") == "assistant"
                and is_nl_assistant(a)
                and "?" in (a.get("content") or "")
                and u.get("role") == "user"):
            for j in range(i + 2, len(msgs)):
                if msgs[j].get("role") == "assistant" and has_tool_call(msgs[j]):
                    return True
    return False


def p_tool_error_retry(msgs):
    """Tool result with error keywords -> assistant retries with another tool call."""
    ERROR_KW = [
        "error", "missing", "required", "invalid", "not found",
        "failed", "exception", "undefined", "null",
        "parameter", "argument", "must provide", "does not exist",
        "not available", "no function", "unknown function",
    ]
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        content = (m.get("content") or "").lower()
        if any(kw in content for kw in ERROR_KW):
            for j in range(i + 1, len(msgs)):
                if msgs[j].get("role") == "user":
                    break
                if msgs[j].get("role") == "assistant" and has_tool_call(msgs[j]):
                    return True
    return False


def p_missing_param_signal(msgs):
    """Tool result contains param-specific error text."""
    PARAM_KW = ["missing", "required", "parameter", "argument",
                "must provide", "provide", "specify", "field",
                "expected", "invalid argument", "invalid type"]
    for m in msgs:
        if m.get("role") != "tool":
            continue
        content = (m.get("content") or "").lower()
        if any(kw in content for kw in PARAM_KW):
            return True
    return False


def p_missing_func_signal(msgs):
    """Tool result contains function-not-found text."""
    FUNC_KW = ["not exist", "not available", "no function", "unknown function",
               "invalid function", "cannot find", "does not exist",
               "not defined", "not supported", "not implemented",
               "no such function", "function not found", "method not found"]
    for m in msgs:
        if m.get("role") != "tool":
            continue
        content = (m.get("content") or "").lower()
        if any(kw in content for kw in FUNC_KW):
            return True
    return False


def p_different_func_retry(msgs):
    """After a tool result, assistant calls a different function name (switched tools)."""
    last_tc_funcs = set()
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant" and has_tool_call(m):
            funcs = set(get_func_names(m))
            if last_tc_funcs and funcs and funcs != last_tc_funcs:
                between = msgs[max(0, i - 4):i]
                if any(b.get("role") == "tool" for b in between):
                    return True
            last_tc_funcs = funcs
    return False


def p_tool_result_reinjection(msgs):
    """Tool result followed by another assistant tool call (multi-step chaining)."""
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        for j in range(i + 1, len(msgs)):
            if msgs[j].get("role") == "user":
                break
            if msgs[j].get("role") == "assistant" and has_tool_call(msgs[j]):
                return True
    return False


def p_long_context(msgs):
    """10+ non-system messages (proxy for multi_turn_long_context BFCL category)."""
    non_sys = [m for m in msgs if m.get("role") != "system"]
    return len(non_sys) >= 10


def p_negation_irrelevance(msgs):
    """Assistant declines tool use despite tools being in context."""
    DECLINE_KW = ["cannot", "can't", "unable to", "i don't have",
                  "not possible", "outside my", "beyond my",
                  "not applicable", "no appropriate", "don't have access",
                  "i'm not able", "no tool", "no function available"]
    for m in msgs:
        if m.get("role") == "assistant" and is_nl_assistant(m):
            c = (m.get("content") or "").lower()
            if any(kw in c for kw in DECLINE_KW):
                return True
    return False


def p_parallel_tool_calls(msgs):
    """Any assistant turn with 2+ simultaneous tool calls."""
    for m in msgs:
        if m.get("role") == "assistant":
            tc = m.get("tool_calls") or []
            if len(tc) >= 2:
                return True
    return False


def p_sequential_multi_turn_calls(msgs):
    """Multiple separate assistant turns with tool calls (sequential, not parallel)."""
    tc_turns = sum(1 for m in msgs if m.get("role") == "assistant" and has_tool_call(m))
    return tc_turns >= 2


def p_explicit_missing_param(msgs):
    """
    Stricter missing-param proxy: tool result JSON contains an 'error' key
    with 'Invalid argument' or 'must be' or 'Expected'.
    """
    STRICT_KW = ["invalid argument", "must be", "expected string, got",
                 "expected number, got", "invalid type", "invalid value",
                 "missing required", "required field"]
    for m in msgs:
        if m.get("role") != "tool":
            continue
        content = (m.get("content") or "").lower()
        if any(kw in content for kw in STRICT_KW):
            return True
    return False


PATTERN_FUNCS = {
    "clarification_before_tool":  p_clarification_before_tool,
    "asst_question_before_tool":  p_asst_question,
    "user_provides_missing_info": p_user_provides_missing_info,
    "tool_error_retry":           p_tool_error_retry,
    "missing_param_signal":       p_missing_param_signal,
    "explicit_missing_param":     p_explicit_missing_param,
    "missing_func_signal":        p_missing_func_signal,
    "different_func_retry":       p_different_func_retry,
    "tool_result_reinjection":    p_tool_result_reinjection,
    "parallel_tool_calls":        p_parallel_tool_calls,
    "sequential_multi_calls":     p_sequential_multi_turn_calls,
    "long_context (>=10 msgs)":   p_long_context,
    "negation_irrelevance":       p_negation_irrelevance,
}


def fingerprint(row):
    for m in row.get("messages", []):
        if m.get("role") == "user":
            return (m.get("content") or "")[:120]
    return ""


def analyze(rows, label):
    n = len(rows)
    if n == 0:
        print(f"\n[{label}] -- 0 rows, skipping")
        return {"depth": Counter(), "patterns": Counter(), "n": 0}

    print(f"\n{'='*72}")
    print(f"  {label}  (n={n:,})")
    print(f"{'='*72}")

    depth_ctr = Counter()
    pat_ctr = Counter()
    tc_ctr = Counter()
    ex = defaultdict(list)

    for row in rows:
        msgs = row.get("messages", [])
        depth_ctr[depth_bucket(msgs)] += 1

        has_any_tc = any(m.get("role") == "assistant" and has_tool_call(m) for m in msgs)
        if has_any_tc:
            tc_ctr["has_tool_call"] += 1
        else:
            tc_ctr["no_tool_call"] += 1

        for pat, fn in PATTERN_FUNCS.items():
            if fn(msgs):
                pat_ctr[pat] += 1
                if len(ex[pat]) < 2:
                    ex[pat].append(row)

    print("\n-- Conversation Depth (by #user-turns) --")
    for k in ["1-turn", "2-turn", "3-turn", "4-turn", "5+-turn", "0-turn"]:
        c = depth_ctr[k]
        if c > 0:
            print(f"  {k:12s}: {c:7,d}  ({100*c/n:5.1f}%)")

    print("\n-- Pattern Counts --")
    print(f"  {'Pattern':<45} {'Count':>7}  {'%':>6}")
    print(f"  {'-'*45} {'-'*7}  {'-'*6}")
    for pat in PATTERN_FUNCS:
        c = pat_ctr[pat]
        print(f"  {pat:<45} {c:7,d}  {100*c/n:5.2f}%")

    print(f"\n  has_any_tool_call               : {tc_ctr['has_tool_call']:7,d}  "
          f"({100*tc_ctr['has_tool_call']/n:5.1f}%)")
    print(f"  no_tool_call (negatives/NL only): {tc_ctr['no_tool_call']:7,d}  "
          f"({100*tc_ctr['no_tool_call']/n:5.1f}%)")

    print("\n-- Representative Examples --")
    for pat in PATTERN_FUNCS:
        ex_list = ex[pat]
        if not ex_list:
            print(f"\n  [{pat}] --- NO examples found")
            continue
        print(f"\n  [{pat}]  ({pat_ctr[pat]:,} total)")
        for row in ex_list[:1]:
            msgs = row.get("messages", [])
            src = row.get("source_dataset", "?")
            print(f"    source={src}  depth={depth_bucket(msgs)}  msgs={len(msgs)}")
            for m in msgs[:10]:
                role = m.get("role", "?")
                content = (m.get("content") or "")[:200].replace("\n", " ").strip()
                tc = m.get("tool_calls") or []
                tc_names = [t.get("function", {}).get("name", "?") for t in tc]
                safe_content = content.encode("ascii", errors="replace").decode("ascii")
                if tc_names:
                    print(f"      [{role}] tc={tc_names}")
                else:
                    print(f"      [{role}] {safe_content[:150]}")
            if len(msgs) > 10:
                print(f"      ... ({len(msgs)-10} more messages)")

    return {"depth": depth_ctr, "patterns": pat_ctr, "n": n}


def main():
    print("Loading blended dataset...")
    all_rows = load_jsonl(DATA_PATH)
    print(f"  {len(all_rows):,} rows from {DATA_PATH}")

    print("Loading ToolMind for fingerprinting...")
    tm_rows = load_jsonl(TOOLMIND_PATH)
    tm_fps = set(fingerprint(r) for r in tm_rows)
    print(f"  {len(tm_fps):,} unique ToolMind fingerprints from {len(tm_rows):,} rows")

    toolmind_subset = [r for r in all_rows if fingerprint(r) in tm_fps]
    base_subset     = [r for r in all_rows if fingerprint(r) not in tm_fps]
    print(f"  Split: {len(toolmind_subset):,} ToolMind, {len(base_subset):,} base-blend")

    r_all      = analyze(all_rows,        "ALL ROWS (50,497)")
    r_toolmind = analyze(toolmind_subset, "TOOLMIND ONLY (10,000)")
    r_base     = analyze(base_subset,     "BASE BLEND (40,497) -- xLAM + ToolACE")

    print(f"\n\n{'='*72}")
    print("SUMMARY COMPARISON")
    print(f"{'='*72}")
    print(f"  {'Pattern':<45} {'All%':>6}  {'TM%':>6}  {'Base%':>6}")
    print(f"  {'-'*45} {'-'*6}  {'-'*6}  {'-'*6}")
    for pat in PATTERN_FUNCS:
        pa = 100 * r_all["patterns"][pat]      / r_all["n"]
        pt = (100 * r_toolmind["patterns"][pat] / r_toolmind["n"]
              if r_toolmind["n"] else 0)
        pb = (100 * r_base["patterns"][pat]     / r_base["n"]
              if r_base["n"] else 0)
        print(f"  {pat:<45} {pa:5.1f}%  {pt:5.1f}%  {pb:5.1f}%")

    print("\n-- Depth distribution comparison --")
    print(f"  {'Depth':<12} {'All%':>6}  {'TM%':>6}  {'Base%':>6}")
    for k in ["1-turn", "2-turn", "3-turn", "4-turn", "5+-turn"]:
        pa = 100 * r_all["depth"][k]      / r_all["n"]
        pt = (100 * r_toolmind["depth"][k] / r_toolmind["n"]
              if r_toolmind["n"] else 0)
        pb = (100 * r_base["depth"][k]     / r_base["n"]
              if r_base["n"] else 0)
        print(f"  {k:<12} {pa:5.1f}%  {pt:5.1f}%  {pb:5.1f}%")

    print("\nDone.")


if __name__ == "__main__":
    main()
