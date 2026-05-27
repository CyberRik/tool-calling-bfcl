"""Compare failure_analysis.json reports (V1 + V2 taxonomy) between two runs.

Usage:
    python scripts/compare_taxonomy_deltas.py \\
        --baseline outputs/bfcl_metrics_baseline/failure_analysis.json \\
        --candidate outputs/bfcl_metrics_xlam_exp1/failure_analysis.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

console = Console()
app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(
    baseline: Path = typer.Option(..., "--baseline", "-b"),
    candidate: Path = typer.Option(..., "--candidate", "-c"),
) -> None:
    b = json.loads(baseline.read_text(encoding="utf-8"))
    cand = json.loads(candidate.read_text(encoding="utf-8"))

    console.print(f"\n[bold]Baseline[/bold]  {baseline}")
    console.print(f"[bold]Candidate[/bold] {candidate}\n")

    # V1 by_category
    t1 = Table(title="V1 failure categories (by_category)")
    t1.add_column("Category")
    t1.add_column("Baseline", justify="right")
    t1.add_column("Candidate", justify="right")
    t1.add_column("Delta", justify="right")

    b_v1 = b.get("by_category", {})
    c_v1 = cand.get("by_category", {})
    for cat in sorted(set(b_v1) | set(c_v1)):
        bv = b_v1.get(cat, 0)
        cv = c_v1.get(cat, 0)
        t1.add_row(cat, str(bv), str(cv), str(cv - bv))
    console.print(t1)

    # V2 taxonomy_v2
    b_v2 = (b.get("taxonomy_v2") or {}).get("by_v2_category", {})
    c_v2 = (cand.get("taxonomy_v2") or {}).get("by_v2_category", {})
    if b_v2 or c_v2:
        t2 = Table(title="V2 taxonomy (by_v2_category)")
        t2.add_column("Category")
        t2.add_column("Baseline", justify="right")
        t2.add_column("Candidate", justify="right")
        t2.add_column("Delta", justify="right")
        for cat in sorted(set(b_v2) | set(c_v2)):
            bv = b_v2.get(cat, 0)
            cv = c_v2.get(cat, 0)
            t2.add_row(cat, str(bv), str(cv), str(cv - bv))
        console.print(t2)
    else:
        console.print("[yellow]No taxonomy_v2 section in one or both reports.[/yellow]")

    console.print()


if __name__ == "__main__":
    sys.exit(app())
