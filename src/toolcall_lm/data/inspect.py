"""Pretty-print processed examples and run a schema sanity sweep.

Used by `scripts/inspect_data.py`. Call this BEFORE every training run to
catch dataset regressions early. A common failure mode: you preprocess once,
edit your raw data, forget to re-run preprocess, and then train on stale data.
This script's output is the single best place to spot that.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from ..utils.io import read_jsonl
from .schema import validate_example

console = Console()


def inspect_processed(path: Path, n: int = 3) -> dict:
    """Print n examples, validate every row, return summary stats."""
    rows = list(read_jsonl(path))
    n = min(n, len(rows))

    console.rule(f"[bold]Inspecting {path}[/bold]  ({len(rows)} rows)")

    # Show n random-ish examples (use evenly-spaced indices so you see the
    # head and tail of the file, not just the first n rows).
    if rows:
        if n == 1:
            indices = [0]
        else:
            indices = [int(i * (len(rows) - 1) / (n - 1)) for i in range(n)]
        for i in indices:
            _render_example(i, rows[i])

    stats = _sweep_validate(rows)
    _render_stats(stats)
    return stats


def _render_example(idx: int, row: dict) -> None:
    panel_body = Syntax(
        json.dumps(row, indent=2, ensure_ascii=False),
        "json",
        word_wrap=True,
        line_numbers=False,
    )
    console.print(Panel(panel_body, title=f"Example #{idx}", border_style="cyan"))


def _sweep_validate(rows: Iterable[dict]) -> dict:
    """Validate every row, count by failure category."""
    stats = {"total": 0, "ok": 0, "bad": 0, "with_tool_calls": 0,
             "no_tools_available": 0, "errors": {}}
    for row in rows:
        stats["total"] += 1
        try:
            ex = validate_example(row)
            stats["ok"] += 1
            if not ex.tools:
                stats["no_tools_available"] += 1
            for m in ex.messages:
                if m.role == "assistant" and m.tool_calls:
                    stats["with_tool_calls"] += 1
                    break
        except ValueError as e:
            stats["bad"] += 1
            key = str(e).splitlines()[0][:120]
            stats["errors"][key] = stats["errors"].get(key, 0) + 1
    return stats


def _render_stats(stats: dict) -> None:
    console.rule("[bold]Summary[/bold]")
    console.print(f"Total examples       : {stats['total']}")
    console.print(f"Schema OK            : {stats['ok']}")
    console.print(f"Schema FAILED        : {stats['bad']}")
    console.print(f"With assistant tool  : {stats['with_tool_calls']}")
    console.print(f"Without tool specs   : {stats['no_tools_available']}")
    if stats["errors"]:
        console.print("\n[red]Validation errors:[/red]")
        for msg, count in sorted(stats["errors"].items(), key=lambda x: -x[1]):
            console.print(f"  {count:5d}  {msg}")
