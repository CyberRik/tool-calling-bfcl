"""Inspect raw xLAM samples BEFORE any normalization or preprocessing.

This script works on the raw format (query / tools / answers JSON strings)
exactly as it exists in the downloaded JSONL or the HuggingFace dataset.
It does NOT use preprocess.py, masking.py, schema.py, or the tokenizer.
All length statistics use character counts as a lightweight proxy.

Usage:
    # Inspect from the cached JSONL (download first):
    python scripts/inspect_xlam.py

    # Inspect directly from HuggingFace (no local file needed):
    python scripts/inspect_xlam.py --source hf

    # Show more samples:
    python scripts/inspect_xlam.py --n 10

    # Show token-length histogram only:
    python scripts/inspect_xlam.py --stats-only

    # Override the JSONL path:
    python scripts/inspect_xlam.py --file data/xlam/raw/xlam-function-calling-60k.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterator

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = REPO_ROOT / "data" / "xlam" / "raw" / "xlam-function-calling-60k.jsonl"
HF_DATASET = "Salesforce/xlam-function-calling-60k"

console = Console()
app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(
    file: Path = typer.Option(
        None,
        "--file",
        "-f",
        help="Path to the downloaded JSONL. Defaults to data/xlam/raw/xlam-function-calling-60k.jsonl.",
    ),
    source: str = typer.Option(
        "jsonl",
        "--source",
        help="'jsonl' (local file) or 'hf' (stream from HuggingFace).",
    ),
    n: int = typer.Option(
        5,
        "--n",
        help="Number of sample rows to print in detail.",
    ),
    stats_only: bool = typer.Option(
        False,
        "--stats-only",
        help="Skip sample printing; only show aggregate statistics.",
    ),
    max_rows: int = typer.Option(
        0,
        "--max-rows",
        help="Cap total rows scanned for statistics (0 = all).",
    ),
) -> None:
    jsonl_path = file or DEFAULT_JSONL

    if source == "hf":
        rows = _stream_from_hf()
    elif jsonl_path.exists():
        rows = _stream_from_jsonl(jsonl_path)
    else:
        typer.echo(
            f"ERROR: Local JSONL not found: {jsonl_path}\n"
            "Run: python scripts/download_xlam.py\n"
            "Or use: python scripts/inspect_xlam.py --source hf",
            err=True,
        )
        raise typer.Exit(code=1)

    console.rule("[bold cyan]xLAM Raw Dataset Inspector[/bold cyan]")
    console.print(
        f"[dim]Source:[/dim] {'HuggingFace streaming' if source == 'hf' else str(jsonl_path)}\n"
    )

    _run_inspection(rows, n=n, stats_only=stats_only, max_rows=max_rows)


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------


def _stream_from_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _stream_from_hf() -> Iterator[dict]:
    import os

    from dotenv import load_dotenv

    load_dotenv()
    token = None
    for key in ("HUGGINGFACE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key, "").strip()
        if value:
            token = value
            break
    if not token:
        typer.echo(
            "ERROR: xLAM is gated. Set HUGGINGFACE_TOKEN in .env "
            "(accept license on HuggingFace first).",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        from datasets import load_dataset  # type: ignore[import]
    except ImportError:
        typer.echo("ERROR: 'datasets' not installed. Run: pip install datasets", err=True)
        raise typer.Exit(code=1)
    console.print("[dim]Streaming from HuggingFace (may be slow on first run)...[/dim]\n")
    ds = load_dataset(HF_DATASET, split="train", streaming=True, token=token)
    yield from ds


# ---------------------------------------------------------------------------
# Inspection logic
# ---------------------------------------------------------------------------


def _run_inspection(rows: Iterator[dict], n: int, stats_only: bool, max_rows: int) -> None:
    samples: list[dict] = []
    stats = _fresh_stats()

    for row in rows:
        if max_rows > 0 and stats["total"] >= max_rows:
            break
        _accumulate_stats(stats, row)
        if len(samples) < n:
            samples.append(row)

    if stats["total"] == 0:
        console.print("[red]No rows found.[/red]")
        return

    if not stats_only:
        _print_schema(samples[0] if samples else {})
        for i, sample in enumerate(samples):
            _print_sample(i, sample)

    _print_aggregate_stats(stats)


def _fresh_stats() -> dict:
    return {
        "total": 0,
        "query_chars": [],
        "tools_count": [],
        "answers_count": [],
        "answer_chars": [],
        "total_chars": [],
        "single_call": 0,
        "multi_call": 0,
        "parse_errors": 0,
    }


def _accumulate_stats(stats: dict, row: dict) -> None:
    stats["total"] += 1

    query = row.get("query", "")
    stats["query_chars"].append(len(query))

    tools_raw = row.get("tools", "[]")
    answers_raw = row.get("answers", "[]")

    try:
        tools = json.loads(tools_raw) if isinstance(tools_raw, str) else tools_raw
        stats["tools_count"].append(len(tools) if isinstance(tools, list) else 0)
    except (json.JSONDecodeError, TypeError):
        stats["tools_count"].append(0)
        stats["parse_errors"] += 1

    try:
        answers = json.loads(answers_raw) if isinstance(answers_raw, str) else answers_raw
        n_ans = len(answers) if isinstance(answers, list) else 0
        stats["answers_count"].append(n_ans)
        if n_ans == 1:
            stats["single_call"] += 1
        elif n_ans > 1:
            stats["multi_call"] += 1
        ans_str = json.dumps(answers, ensure_ascii=False)
        stats["answer_chars"].append(len(ans_str))
    except (json.JSONDecodeError, TypeError):
        stats["answers_count"].append(0)
        stats["parse_errors"] += 1

    total = len(query) + len(str(tools_raw)) + len(str(answers_raw))
    stats["total_chars"].append(total)


def _print_schema(row: dict) -> None:
    console.rule("[bold]Raw Row Schema[/bold]")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Field", style="cyan")
    table.add_column("Python type")
    table.add_column("Value type")
    table.add_column("Preview (first 80 chars)")

    for key, value in row.items():
        py_type = type(value).__name__
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                val_type = f"JSON-encoded {type(parsed).__name__}"
            except (json.JSONDecodeError, ValueError):
                val_type = "plain string"
        else:
            val_type = py_type
        preview = repr(value)[:80]
        table.add_row(key, py_type, val_type, preview)

    console.print(table)
    console.print()


def _print_sample(idx: int, row: dict) -> None:
    """Print a single raw row with its parsed sub-structures."""
    console.rule(f"[bold]Sample #{idx}[/bold]")

    # Query
    query = row.get("query", "")
    console.print(Panel(query, title="query", border_style="green"))

    # Tools (parse and pretty-print)
    tools_raw = row.get("tools", "[]")
    _print_json_field("tools", tools_raw)

    # Answers (parse and pretty-print)
    answers_raw = row.get("answers", "[]")
    _print_json_field("answers", answers_raw)

    # Character lengths
    console.print(
        f"[dim]Char lengths: query={len(query)}  "
        f"tools={len(str(tools_raw))}  "
        f"answers={len(str(answers_raw))}[/dim]\n"
    )


def _print_json_field(label: str, raw: Any) -> None:
    """Parse a JSON string field and display it pretty-printed."""
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
        rendered = json.dumps(parsed, indent=2, ensure_ascii=False)
        syntax = Syntax(rendered, "json", word_wrap=True, line_numbers=False)
        console.print(Panel(syntax, title=label, border_style="blue"))
    except (json.JSONDecodeError, TypeError) as e:
        console.print(
            Panel(f"[red]Parse error: {e}[/red]\n{raw!r}", title=label, border_style="red")
        )


def _print_aggregate_stats(stats: dict) -> None:
    console.rule("[bold]Aggregate Statistics[/bold]")

    total = stats["total"]
    console.print(f"Total rows scanned : {total:,}")
    console.print(f"Parse errors       : {stats['parse_errors']}")
    console.print(f"Single tool calls  : {stats['single_call']:,}  "
                  f"({stats['single_call']/total*100:.1f}%)")
    console.print(f"Multi tool calls   : {stats['multi_call']:,}  "
                  f"({stats['multi_call']/total*100:.1f}%)")
    console.print()

    _print_percentile_table(
        "Query character lengths", stats["query_chars"]
    )
    _print_percentile_table(
        "Number of tools per row", stats["tools_count"]
    )
    _print_percentile_table(
        "Number of answers (tool calls) per row", stats["answers_count"]
    )
    _print_percentile_table(
        "Total character length per row", stats["total_chars"]
    )

    # Rough token estimate: chars / 4 is a standard BPE approximation
    console.print(
        "\n[dim]Token-length estimate (chars / 4 approximation):[/dim]"
    )
    _print_percentile_table(
        "Estimated tokens per row", [c // 4 for c in stats["total_chars"]]
    )


def _print_percentile_table(title: str, values: list[int]) -> None:
    if not values:
        return
    values_sorted = sorted(values)
    n = len(values_sorted)

    def pct(p: float) -> int:
        idx = min(int(p / 100 * n), n - 1)
        return values_sorted[idx]

    table = Table(title=title, show_header=True, header_style="bold")
    table.add_column("Stat", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("min", str(values_sorted[0]))
    table.add_row("p25", str(pct(25)))
    table.add_row("median", str(pct(50)))
    table.add_row("p75", str(pct(75)))
    table.add_row("p90", str(pct(90)))
    table.add_row("p99", str(pct(99)))
    table.add_row("max", str(values_sorted[-1]))
    table.add_row("mean", str(int(sum(values) / n)))
    console.print(table)
    console.print()


if __name__ == "__main__":
    sys.exit(app())
