"""Diff two BFCL summary.json files and highlight regressions / wins.

Usage:
    python scripts/compare_runs.py --baseline outputs/bfcl_metrics/run_a/summary.json \
                                   --candidate outputs/bfcl_metrics/run_b/summary.json
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.table import Table

from ..utils.io import read_json

console = Console()


def compare(baseline_path: Path, candidate_path: Path) -> dict:
    """Return a delta dict and pretty-print a side-by-side table."""
    baseline = read_json(baseline_path)
    candidate = read_json(candidate_path)

    table = Table(title="BFCL: candidate vs. baseline")
    table.add_column("Category")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Δ", justify="right")

    deltas: dict[str, float] = {}
    cats = sorted(set(baseline["per_category"]) | set(candidate["per_category"]))
    for cat in cats:
        b = baseline["per_category"].get(cat, {}).get("accuracy")
        c = candidate["per_category"].get(cat, {}).get("accuracy")
        d = (c - b) if (b is not None and c is not None) else None
        deltas[cat] = d
        table.add_row(
            cat,
            _fmt(b),
            _fmt(c),
            _fmt(d, signed=True, style=True),
        )

    b_avg = baseline.get("average_accuracy")
    c_avg = candidate.get("average_accuracy")
    avg_delta = (c_avg - b_avg) if (b_avg is not None and c_avg is not None) else None
    table.add_row(
        "[bold]AVERAGE[/bold]",
        _fmt(b_avg),
        _fmt(c_avg),
        _fmt(avg_delta, signed=True, style=True),
    )

    console.print(table)
    return {"per_category": deltas, "average_delta": avg_delta}


def _fmt(x, signed: bool = False, style: bool = False) -> str:
    if x is None:
        return "—"
    s = (f"{x:+.3f}" if signed else f"{x:.3f}")
    if style:
        color = "green" if x > 0 else ("red" if x < 0 else "yellow")
        return f"[{color}]{s}[/{color}]"
    return s
