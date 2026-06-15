"""Probe a tool-calling dataset for the autonomous error-recovery behaviour.

Reproduces the EXP5-audit metric (docs/EXP5_MULTITURN_AUDIT.md §3c) on any
JSONL of `{"messages": [...]}` rows — works on raw synthetic files (structured
`tool_calls`) and on processed/blended files (XLAM `[func(...)]` content).

For every tool result that contains an error, classify the NEXT assistant turn:
  * corrected_call  — issues a tool call (the recovery we want)
  * prose           — narrates / asks the user (the failure mode)
  * empty           — gives up with "[]"
Also reports structural invariants for recovery-style files.

Usage:
    python scripts/probe_recovery_rate.py data/train/raw/synthetic_recovery_multistep.jsonl
    python scripts/probe_recovery_rate.py data/train/processed/exp6_recovery_blend.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ERR_RE = re.compile(r"error|cannot|invalid|no such|not found|failed|missing|must be", re.I)
# XLAM call in assistant content, e.g. [mv(source='a', destination='b')]
XLAM_RE = re.compile(r"\[[a-zA-Z_][\w.]*\(")


def _has_call(msg: dict) -> bool:
    if msg.get("tool_calls"):
        return True
    content = msg.get("content")
    if isinstance(content, str) and content.strip() not in ("", "[]"):
        return bool(XLAM_RE.search(content))
    return False


def _is_empty(msg: dict) -> bool:
    return not msg.get("tool_calls") and str(msg.get("content", "")).strip() == "[]"


def _classify_after_error(msgs: list[dict]) -> dict:
    counts = {"corrected_call": 0, "prose": 0, "empty": 0}
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        if not ERR_RE.search(str(m.get("content", ""))):
            continue
        nxt = next((msgs[j] for j in range(i + 1, len(msgs))
                    if msgs[j].get("role") == "assistant"), None)
        if nxt is None:
            continue
        if _has_call(nxt):
            counts["corrected_call"] += 1
        elif _is_empty(nxt):
            counts["empty"] += 1
        else:
            counts["prose"] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.path.read_text().splitlines() if l.strip()]
    total = {"corrected_call": 0, "prose": 0, "empty": 0}
    n_with_err = 0
    inv = {"ends_empty": 0, "has_error": 0, "final_success": 0}
    for r in rows:
        msgs = r["messages"]
        c = _classify_after_error(msgs)
        for k in total:
            total[k] += c[k]
        if sum(c.values()):
            n_with_err += 1
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if any(ERR_RE.search(str(m.get("content", ""))) for m in tool_msgs):
            inv["has_error"] += 1
        if tool_msgs and not ERR_RE.search(str(tool_msgs[-1].get("content", ""))):
            inv["final_success"] += 1
        if msgs and _is_empty(msgs[-1]):
            inv["ends_empty"] += 1

    grand = sum(total.values())
    print(f"file: {args.path}")
    print(f"rows: {len(rows)}  | rows with >=1 tool error: {n_with_err}")
    print(f"post-error assistant turns: {grand}")
    if grand:
        for k in ("corrected_call", "prose", "empty"):
            print(f"  {k:16s} {total[k]:6d}  ({100*total[k]/grand:5.1f}%)")
        print(f"\nRECOVERY RATE (corrected_call): {100*total['corrected_call']/grand:.1f}%  (target >=70%, EXP5 baseline 26%)")
    n = len(rows) or 1
    print(f"\nstructural invariants (share of rows):")
    print(f"  has an error result : {100*inv['has_error']/n:5.1f}%")
    print(f"  final result success: {100*inv['final_success']/n:5.1f}%")
    print(f"  ends with []        : {100*inv['ends_empty']/n:5.1f}%")


if __name__ == "__main__":
    main()
