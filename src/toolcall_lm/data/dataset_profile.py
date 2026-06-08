"""Pure-computation dataset profiler for processed JSONL training files.

Call `profile(path)` to get a typed dict of stats across 8 analysis sections.
Nothing is printed here — all rendering is the caller's responsibility.

Sections returned:
  overview         — total rows, schema validity, source breakdown
  depth_dist       — user-turn count distribution
  bfcl_types       — BFCL task category (simple/parallel/multi_turn/error_recovery/irrelevance)
  tool_cardinality — tools-per-example histogram, top-15 tools, unique count
  call_patterns    — calls-per-example, parallel depth, error-recovery rate, tool-reuse rate
  arg_complexity   — argument type distribution, required/optional ratio, args-per-tool stats
  token_lengths    — percentile table, truncation risk counts, histogram by bucket
  health_flags     — zero-tool rows, very-short rows, empty content, duplicate first-user msgs
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any

from ..utils.io import read_jsonl
from .schema import validate_example

# Matches `funcname(` anywhere in a BFCL call string like `[f1(a=1), f2(b=2)]`
_FUNC_RE = re.compile(r'\b\w[\w.]*\s*\(')

# Token buckets for length histogram (half-open intervals [lo, hi))
_TOK_BUCKETS = [0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 99_999_999]
_TOK_LABELS = [f"{_TOK_BUCKETS[i]}–{_TOK_BUCKETS[i+1]-1}"
               for i in range(len(_TOK_BUCKETS) - 1)]


def _safe_str(val: Any) -> str:
    """Coerce any value to a safe string key (guards against 'list' type in schemas)."""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return ", ".join(str(v) for v in val)
    return str(val)


def _count_calls(content: str | None) -> int:
    """Count BFCL function calls in an assistant content string."""
    if not content:
        return 0
    s = content.strip()
    if not s.startswith('[') or s == '[]':
        return 0
    return len(_FUNC_RE.findall(s))


def _token_estimate(msgs: list[dict], tools: list[dict]) -> int:
    """Rough token count via char/3.8 heuristic."""
    chars = sum(len(m.get('content', '') or '') for m in msgs if isinstance(m, dict))
    chars += sum(len(json.dumps(t)) for t in tools)
    return int(chars / 3.8)


def _percentile(sorted_vals: list[int], p: float) -> int:
    n = len(sorted_vals)
    if n == 0:
        return 0
    return sorted_vals[min(int(p / 100 * n), n - 1)]


def profile(path: Path, max_rows: int | None = None) -> dict:
    """Profile a processed JSONL dataset file.

    Parameters
    ----------
    path:     Path to the processed .jsonl file.
    max_rows: If set, only the first N rows are read (useful for quick checks).

    Returns
    -------
    Dict with keys: total, overview, depth_dist, bfcl_types, tool_cardinality,
    call_patterns, arg_complexity, token_lengths, health_flags.
    """
    rows: list[dict] = []
    for row in read_jsonl(path):
        rows.append(row)
        if max_rows and len(rows) >= max_rows:
            break

    total = len(rows)

    # ---------- running accumulators ----------
    schema_ok = 0
    schema_bad = 0
    schema_errors: dict[str, int] = {}

    source_dist: collections.Counter[str] = collections.Counter()
    depth_dist: collections.Counter[int] = collections.Counter()
    bfcl_type_dist: collections.Counter[str] = collections.Counter()
    tool_card: collections.Counter[int] = collections.Counter()
    tool_name_freq: collections.Counter[str] = collections.Counter()
    calls_per_ex: collections.Counter[int] = collections.Counter()
    parallel_depth_dist: collections.Counter[int] = collections.Counter()

    error_recovery_count = 0
    tool_reuse_count = 0

    arg_types: collections.Counter[str] = collections.Counter()
    req_args = 0
    opt_args = 0
    args_per_tool_counts: list[int] = []

    token_lens: list[int] = []
    zero_tool_rows = 0
    very_short_rows = 0          # < 30 estimated tokens
    empty_content_count = 0      # user/assistant messages with blank content
    seen_hashes: set[str] = set()
    duplicate_count = 0

    for row in rows:
        msgs: list[dict] = row.get('messages', []) or []
        tools: list[dict] = row.get('tools', []) or []

        source_dist[row.get('source_dataset') or 'unknown'] += 1

        # ---- schema validation ----
        try:
            validate_example(row)
            schema_ok += 1
        except Exception as exc:
            schema_bad += 1
            key = str(exc).splitlines()[0][:120]
            schema_errors[key] = schema_errors.get(key, 0) + 1

        # ---- conversation depth ----
        user_turns = sum(1 for m in msgs
                         if isinstance(m, dict) and m.get('role') == 'user')
        depth_dist[user_turns] += 1

        # ---- tool cardinality ----
        n_tools = len(tools)
        tool_card[n_tools] += 1
        if n_tools == 0:
            zero_tool_rows += 1

        # ---- per-tool argument complexity ----
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get('function', {})
            if not isinstance(fn, dict):
                continue
            name = fn.get('name', '')
            if name:
                tool_name_freq[_safe_str(name)] += 1

            params = fn.get('parameters', {}) or {}
            if not isinstance(params, dict):
                params = {}
            props = params.get('properties', {}) or {}
            if not isinstance(props, dict):
                props = {}
            raw_req = params.get('required', []) or []
            req_set: set[str] = (
                {_safe_str(r) for r in raw_req}
                if isinstance(raw_req, list) else set()
            )
            n_args = 0
            for pname, pdef in props.items():
                if not isinstance(pdef, dict):
                    continue
                ptype = pdef.get('type', 'unknown')
                if isinstance(ptype, list):
                    ptype = ptype[0] if ptype else 'unknown'
                arg_types[_safe_str(ptype) if ptype else 'unknown'] += 1
                if _safe_str(pname) in req_set:
                    req_args += 1
                else:
                    opt_args += 1
                n_args += 1
            args_per_tool_counts.append(n_args)

        # ---- token estimate ----
        tok = _token_estimate(msgs, tools)
        token_lens.append(tok)
        if tok < 30:
            very_short_rows += 1

        # ---- empty content messages ----
        for m in msgs:
            if not isinstance(m, dict):
                continue
            if m.get('role') in ('user', 'assistant'):
                c = m.get('content', '')
                if c is not None and str(c).strip() == '':
                    empty_content_count += 1

        # ---- duplicate detection (first user message hash) ----
        first_user_content = ''
        for m in msgs:
            if isinstance(m, dict) and m.get('role') == 'user':
                first_user_content = m.get('content', '') or ''
                break
        h = hashlib.md5(first_user_content.encode('utf-8')).hexdigest()
        if h in seen_hashes:
            duplicate_count += 1
        else:
            seen_hashes.add(h)

        # ---- BFCL call pattern analysis ----
        call_counts_per_turn: list[int] = []
        has_error_recovery = False
        called_names: list[str] = []

        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            role = m.get('role', '')
            content: str = m.get('content', '') or ''

            if role == 'assistant':
                n = _count_calls(content)
                if n > 0:
                    call_counts_per_turn.append(n)
                    for match in _FUNC_RE.finditer(content.strip()):
                        called_names.append(match.group(0).rstrip('( ').strip())

            # error recovery: tool response followed immediately by another assistant call
            if role == 'tool' and i + 1 < len(msgs):
                nxt = msgs[i + 1]
                if isinstance(nxt, dict) and nxt.get('role') == 'assistant':
                    if _count_calls(nxt.get('content', '') or '') > 0:
                        has_error_recovery = True

        total_calls = sum(call_counts_per_turn)
        max_parallel = max(call_counts_per_turn) if call_counts_per_turn else 0

        calls_per_ex[min(total_calls, 10)] += 1
        parallel_depth_dist[min(max_parallel, 5)] += 1

        if has_error_recovery:
            error_recovery_count += 1
        if len(called_names) != len(set(called_names)):
            tool_reuse_count += 1

        # ---- BFCL type (priority order, non-overlapping) ----
        if total_calls == 0:
            btype = 'irrelevance'
        elif has_error_recovery:
            btype = 'error_recovery'
        elif user_turns > 1 and max_parallel > 1:
            btype = 'multi_turn_parallel'
        elif user_turns > 1:
            btype = 'multi_turn_simple'
        elif max_parallel > 1:
            btype = 'parallel'
        else:
            btype = 'simple'
        bfcl_type_dist[btype] += 1

    # ---------- token percentiles & histogram ----------
    token_lens_sorted = sorted(token_lens)

    _tok_raw: dict[str, int] = {}
    for t in token_lens:
        for j in range(len(_TOK_BUCKETS) - 1):
            if _TOK_BUCKETS[j] <= t < _TOK_BUCKETS[j + 1]:
                _tok_raw[_TOK_LABELS[j]] = _tok_raw.get(_TOK_LABELS[j], 0) + 1
                break
    # Preserve canonical bucket order (smallest → largest)
    tok_hist = {lbl: _tok_raw.get(lbl, 0) for lbl in _TOK_LABELS}

    # ---------- assemble result ----------
    return {
        "total": total,
        "overview": {
            "total": total,
            "schema_ok": schema_ok,
            "schema_bad": schema_bad,
            "schema_errors": dict(schema_errors),
            "source_dist": dict(source_dist),
        },
        "depth_dist": dict(sorted(depth_dist.items())),
        "bfcl_types": dict(bfcl_type_dist),
        "tool_cardinality": {
            "dist": dict(sorted(tool_card.items())),
            "top_tools": dict(tool_name_freq.most_common(15)),
            "unique_tool_count": len(tool_name_freq),
        },
        "call_patterns": {
            "calls_per_ex": dict(sorted(calls_per_ex.items())),
            "parallel_depth_dist": dict(sorted(parallel_depth_dist.items())),
            "error_recovery_count": error_recovery_count,
            "error_recovery_rate": error_recovery_count / total if total else 0.0,
            "tool_reuse_count": tool_reuse_count,
            "tool_reuse_rate": tool_reuse_count / total if total else 0.0,
        },
        "arg_complexity": {
            "arg_types": dict(arg_types.most_common()),
            "req_args": req_args,
            "opt_args": opt_args,
            "total_args": req_args + opt_args,
            "req_ratio": req_args / (req_args + opt_args) if (req_args + opt_args) > 0 else 0.0,
            "args_per_tool_mean": (
                statistics.mean(args_per_tool_counts) if args_per_tool_counts else 0.0
            ),
            "args_per_tool_median": (
                statistics.median(args_per_tool_counts) if args_per_tool_counts else 0.0
            ),
        },
        "token_lengths": {
            "p50": _percentile(token_lens_sorted, 50),
            "p75": _percentile(token_lens_sorted, 75),
            "p90": _percentile(token_lens_sorted, 90),
            "p95": _percentile(token_lens_sorted, 95),
            "p99": _percentile(token_lens_sorted, 99),
            "max": max(token_lens) if token_lens else 0,
            "over_4096": sum(1 for t in token_lens if t > 4096),
            "over_8192": sum(1 for t in token_lens if t > 8192),
            "histogram": tok_hist,
        },
        "health_flags": {
            "zero_tool_rows": zero_tool_rows,
            "very_short_rows": very_short_rows,
            "empty_content_messages": empty_content_count,
            "duplicate_first_user_msg": duplicate_count,
        },
    }
