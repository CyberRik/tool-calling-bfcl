"""Inspect raw ToolACE trajectories BEFORE any normalization or preprocessing.

This script works on the raw format (system / conversations) exactly as it
exists in the downloaded JSONL. It does NOT use preprocess.py, masking.py,
schema.py, or the tokenizer. All length statistics use character counts as a
lightweight proxy; token estimates use chars/4 (standard BPE approximation).

What this script measures:
  - Trajectory depth (turns per conversation)
  - Role ordering and sequence patterns
  - Tool-call syntax format (Python-style function calls)
  - Tool-result reinjection structure
  - Assistant continuation behavior (text responses after tool results)
  - Parallel / multi-call patterns
  - System prompt size and embedded tool count
  - Character and estimated token length distributions
  - Long-context trajectory identification

Usage:
    python scripts/inspect_toolace.py                  # 5 samples + full stats
    python scripts/inspect_toolace.py --n 10           # more samples
    python scripts/inspect_toolace.py --stats-only     # aggregate stats only
    python scripts/inspect_toolace.py --deep           # show full deep trajectories
    python scripts/inspect_toolace.py --min-turns 8    # only show long trajectories
    python scripts/inspect_toolace.py --max-rows 1000  # limit scan for quick checks
    python scripts/inspect_toolace.py --file path/to/toolace.jsonl

Windows PowerShell:
    .\\scripts\\inspect_toolace.ps1
    .\\scripts\\inspect_toolace.ps1 -Deep
    .\\scripts\\inspect_toolace.ps1 -MinTurns 8
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterator

import typer
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = REPO_ROOT / "data" / "toolace" / "raw" / "toolace.jsonl"

console = Console()
app = typer.Typer(add_completion=False, no_args_is_help=False)

# Characters-per-token approximation (rough BPE baseline).
CHARS_PER_TOKEN = 4


@app.command()
def main(
    file: Path = typer.Option(
        None,
        "--file",
        "-f",
        help="Path to the downloaded JSONL. Defaults to data/toolace/raw/toolace.jsonl.",
    ),
    n: int = typer.Option(5, "--n", help="Number of sample trajectories to print."),
    stats_only: bool = typer.Option(
        False, "--stats-only", help="Skip sample printing; show aggregate stats only."
    ),
    deep: bool = typer.Option(
        False, "--deep", help="Print full content of the deepest trajectories."
    ),
    min_turns: int = typer.Option(
        0,
        "--min-turns",
        help="When printing samples, only select trajectories with at least this many turns.",
    ),
    max_rows: int = typer.Option(
        0, "--max-rows", help="Cap rows scanned for stats (0 = all rows)."
    ),
) -> None:
    jsonl_path = file or DEFAULT_JSONL

    if not jsonl_path.exists():
        typer.echo(
            f"ERROR: JSONL not found: {jsonl_path}\n"
            "Run: python scripts/download_toolace.py",
            err=True,
        )
        raise typer.Exit(code=1)

    console.rule("[bold cyan]ToolACE Raw Trajectory Inspector[/bold cyan]")
    console.print(f"[dim]Source:[/dim] {jsonl_path}\n")

    rows = list(_stream_jsonl(jsonl_path))
    if max_rows > 0:
        rows = rows[:max_rows]

    if not rows:
        console.print("[red]No rows found.[/red]")
        raise typer.Exit(code=1)

    stats = _compute_stats(rows)

    if not stats_only:
        _print_schema(rows[0])
        _print_samples(rows, n=n, min_turns=min_turns)
        if deep:
            _print_deep_trajectories(rows, top_n=3)

    _print_aggregate_stats(stats)
    _print_risks(stats)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _stream_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# Statistics computation (no normalization - raw fields only)
# ---------------------------------------------------------------------------

def _compute_stats(rows: list[dict]) -> dict:
    s = {
        "total": len(rows),
        "turn_depths": [],
        "role_sequences": [],
        "tool_call_counts": [],
        "parallel_call_rows": 0,
        "has_tool_result": 0,
        "has_asst_continuation": 0,
        "system_chars": [],
        "system_tool_counts": [],
        "total_chars": [],
        "query_chars": [],
        "toolcall_parse_errors": 0,
        "empty_conversations": 0,
        "role_counts": {"user": 0, "assistant": 0, "tool": 0, "other": 0},
        "depth_buckets": {1: 0, 2: 0, 3: 0, 4: 0, "5-8": 0, "9-12": 0, "13+": 0},
    }

    for row in rows:
        system = row.get("system", "")
        convs = row.get("conversations", [])

        s["system_chars"].append(len(system))
        s["system_tool_counts"].append(_count_tools_in_system(system))

        depth = len(convs)
        s["turn_depths"].append(depth)
        _bucket_depth(s["depth_buckets"], depth)

        if depth == 0:
            s["empty_conversations"] += 1
            continue

        roles = [t.get("from", "") for t in convs]
        s["role_sequences"].append(tuple(roles))

        for r in roles:
            if r in s["role_counts"]:
                s["role_counts"][r] += 1
            else:
                s["role_counts"]["other"] += 1

        # Tool call analysis
        n_calls = 0
        max_parallel = 0
        has_tool_result = False
        has_asst_continuation = False
        prev_role = None

        for turn in convs:
            role = turn.get("from", "")
            value = str(turn.get("value", ""))

            if role == "assistant":
                calls = _count_tool_calls_in_value(value)
                n_calls += calls
                max_parallel = max(max_parallel, calls)
                if prev_role == "tool":
                    has_asst_continuation = True

            if role == "tool":
                has_tool_result = True

            prev_role = role

        s["tool_call_counts"].append(n_calls)
        if max_parallel > 1:
            s["parallel_call_rows"] += 1
        if has_tool_result:
            s["has_tool_result"] += 1
        if has_asst_continuation:
            s["has_asst_continuation"] += 1

        total_chars = len(system) + sum(len(str(t.get("value", ""))) for t in convs)
        s["total_chars"].append(total_chars)

        user_chars = sum(
            len(str(t.get("value", "")))
            for t in convs if t.get("from") == "user"
        )
        s["query_chars"].append(user_chars)

    return s


def _count_tools_in_system(system: str) -> int:
    """Count tool definitions in the system prompt (heuristic: count 'name:' entries)."""
    marker = "Here is a list of functions in JSON format that you can invoke:"
    if marker not in system:
        return 0
    idx = system.find("[", system.find(marker))
    if idx == -1:
        return 0
    try:
        depth = 0
        for i, ch in enumerate(system[idx:], idx):
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    raw = system[idx: i + 1]
                    parsed = json.loads(raw)
                    return len(parsed) if isinstance(parsed, list) else 0
    except (json.JSONDecodeError, ValueError):
        pass
    # fallback: count occurrences of '"name"' inside the tool block
    return max(0, system[idx:].count('"name"') - 1)


def _count_tool_calls_in_value(value: str) -> int:
    """Count Python-style tool calls in an assistant turn value.

    ToolACE format: [FuncName(k=v, k2=v2), AnotherFunc(k=v)]
    Returns 0 if the value does not look like a tool call.
    """
    value = value.strip()
    if not value.startswith("["):
        return 0
    # Each call boundary: word chars followed by '('
    return len(re.findall(r'\b\w+\s*\(', value))


def _bucket_depth(buckets: dict, depth: int) -> None:
    if depth <= 4:
        buckets[depth] = buckets.get(depth, 0) + 1
    elif depth <= 8:
        buckets["5-8"] += 1
    elif depth <= 12:
        buckets["9-12"] += 1
    else:
        buckets["13+"] += 1


# ---------------------------------------------------------------------------
# Printing: schema, samples, deep trajectories, aggregate stats
# ---------------------------------------------------------------------------

def _print_schema(row: dict) -> None:
    console.rule("[bold]Raw Row Schema[/bold]")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Field", style="cyan")
    table.add_column("Type")
    table.add_column("Preview (first 100 chars)")

    for key, value in row.items():
        py_type = type(value).__name__
        if isinstance(value, list):
            inner = f"list[{type(value[0]).__name__}]  len={len(value)}" if value else "list (empty)"
        else:
            inner = py_type
        preview = repr(str(value))[:100]
        table.add_row(key, inner, preview)
    console.print(table)

    # Show conversation turn schema
    convs = row.get("conversations", [])
    if convs:
        console.print("\n[bold]Conversation turn schema (first turn):[/bold]")
        turn_table = Table(show_header=True, header_style="bold blue")
        turn_table.add_column("Key", style="cyan")
        turn_table.add_column("Type")
        turn_table.add_column("Preview")
        for k, v in convs[0].items():
            turn_table.add_row(k, type(v).__name__, repr(str(v))[:100])
        console.print(turn_table)
    console.print()


def _print_samples(rows: list[dict], n: int, min_turns: int) -> None:
    if min_turns > 0:
        candidates = [r for r in rows if len(r.get("conversations", [])) >= min_turns]
        if not candidates:
            console.print(f"[yellow]No rows with >= {min_turns} turns.[/yellow]")
            candidates = rows
    else:
        candidates = rows

    count = min(n, len(candidates))
    if count <= 1:
        indices = [0]
    else:
        indices = [int(i * (len(candidates) - 1) / (count - 1)) for i in range(count)]

    for idx in indices:
        _print_trajectory(idx, candidates[idx])


def _print_trajectory(idx: int, row: dict) -> None:
    system = row.get("system", "")
    convs = row.get("conversations", [])
    depth = len(convs)

    console.rule(f"[bold]Trajectory #{idx}  ({depth} turns)[/bold]")

    # System prompt (truncated)
    sys_preview = system[:400] + (" ..." if len(system) > 400 else "")
    console.print(Panel(sys_preview, title="system", border_style="dim"))

    # Turns
    ROLE_COLOR = {
        "user": "green",
        "assistant": "yellow",
        "tool": "blue",
    }
    for i, turn in enumerate(convs):
        role = turn.get("from", "?")
        value = str(turn.get("value", ""))
        color = ROLE_COLOR.get(role, "white")
        preview = value[:500] + (" ..." if len(value) > 500 else "")

        # For tool turns try to pretty-print as JSON
        if role == "tool":
            try:
                parsed = json.loads(value)
                preview = json.dumps(parsed, indent=2, ensure_ascii=False)[:600]
                if len(json.dumps(parsed, ensure_ascii=False)) > 600:
                    preview += "\n..."
                console.print(
                    Panel(
                        Syntax(preview, "json", word_wrap=True),
                        title=f"[{color}]turn {i}: {role}[/{color}]",
                        border_style=color,
                    )
                )
                continue
            except (json.JSONDecodeError, TypeError):
                pass

        console.print(
            Panel(
                preview,
                title=f"[{color}]turn {i}: {role}[/{color}]",
                border_style=color,
            )
        )

    total_chars = len(system) + sum(len(str(t.get("value", ""))) for t in convs)
    console.print(
        f"[dim]Total chars: {total_chars:,}  |  "
        f"Est. tokens: {total_chars // CHARS_PER_TOKEN:,}[/dim]\n"
    )


def _print_deep_trajectories(rows: list[dict], top_n: int) -> None:
    console.rule(f"[bold]Top {top_n} Deepest Trajectories (full content)[/bold]")
    sorted_rows = sorted(
        enumerate(rows),
        key=lambda x: len(x[1].get("conversations", [])),
        reverse=True,
    )
    for orig_idx, row in sorted_rows[:top_n]:
        _print_trajectory(orig_idx, row)


def _print_aggregate_stats(stats: dict) -> None:
    console.rule("[bold]Aggregate Statistics[/bold]")
    total = stats["total"]
    console.print(f"Total trajectories     : {total:,}")
    console.print(f"Empty conversations    : {stats['empty_conversations']}")
    console.print(f"Has tool results       : {stats['has_tool_result']:,}  "
                  f"({stats['has_tool_result']/total*100:.1f}%)")
    console.print(f"Has asst continuation  : {stats['has_asst_continuation']:,}  "
                  f"({stats['has_asst_continuation']/total*100:.1f}%)")
    console.print(f"Parallel tool calls    : {stats['parallel_call_rows']:,}  "
                  f"({stats['parallel_call_rows']/total*100:.1f}%)")
    console.print()

    # Turn depth distribution
    depth_table = Table(title="Turn Depth Distribution", show_header=True, header_style="bold")
    depth_table.add_column("Turns", style="cyan", justify="right")
    depth_table.add_column("Count", justify="right")
    depth_table.add_column("Fraction", justify="right")
    for bucket, count in stats["depth_buckets"].items():
        depth_table.add_row(str(bucket), str(count), f"{count/total*100:.1f}%")
    console.print(depth_table)
    console.print()

    # Role turn counts
    role_table = Table(title="Turn Counts by Role", show_header=True, header_style="bold")
    role_table.add_column("Role", style="cyan")
    role_table.add_column("Total turns", justify="right")
    for role, count in stats["role_counts"].items():
        role_table.add_row(role, f"{count:,}")
    console.print(role_table)
    console.print()

    _print_percentile_table("Turn depth per trajectory", stats["turn_depths"])
    _print_percentile_table("Tool calls per trajectory", stats["tool_call_counts"])
    _print_percentile_table("System prompt chars", stats["system_chars"])
    _print_percentile_table("Embedded tools per row", stats["system_tool_counts"])
    _print_percentile_table("Total chars per trajectory", stats["total_chars"])
    _print_percentile_table(
        "Estimated tokens per trajectory (chars/4)",
        [c // CHARS_PER_TOKEN for c in stats["total_chars"]],
    )

    # Context-length risk bands
    if stats["total_chars"]:
        token_estimates = [c // CHARS_PER_TOKEN for c in stats["total_chars"]]
        over_4k = sum(1 for t in token_estimates if t > 4096)
        over_8k = sum(1 for t in token_estimates if t > 8192)
        over_16k = sum(1 for t in token_estimates if t > 16384)
        console.print("\n[bold]Context-length risk bands (estimated tokens):[/bold]")
        console.print(f"  > 4096  tokens : {over_4k:,}  ({over_4k/total*100:.1f}%)")
        console.print(f"  > 8192  tokens : {over_8k:,}  ({over_8k/total*100:.1f}%)")
        console.print(f"  > 16384 tokens : {over_16k:,}  ({over_16k/total*100:.1f}%)")


def _print_risks(stats: dict) -> None:
    console.rule("[bold red]Immediately Obvious Distribution Risks[/bold red]")
    total = stats["total"]
    risks = []

    asst_frac = stats["has_asst_continuation"] / total if total else 0
    if asst_frac < 0.05:
        risks.append(
            "Very few trajectories have assistant continuation after tool results "
            f"({asst_frac*100:.1f}%). Multi-turn stability signal may be sparse."
        )

    tool_result_frac = stats["has_tool_result"] / total if total else 0
    if tool_result_frac < 0.1:
        risks.append(
            f"Only {tool_result_frac*100:.1f}% of rows contain tool results. "
            "Tool-result reinjection training signal is limited."
        )

    if stats["total_chars"]:
        token_estimates = [c // CHARS_PER_TOKEN for c in stats["total_chars"]]
        over_4k_frac = sum(1 for t in token_estimates if t > 4096) / total
        if over_4k_frac > 0.30:
            risks.append(
                f"{over_4k_frac*100:.1f}% of trajectories exceed 4096 estimated tokens. "
                "A large fraction will be truncated or dropped at max_seq_length=4096."
            )

    depth_vals = stats["turn_depths"]
    if depth_vals:
        shallow = sum(1 for d in depth_vals if d <= 2) / total
        if shallow > 0.70:
            risks.append(
                f"{shallow*100:.1f}% of trajectories have <= 2 turns. "
                "Dataset is largely single-turn despite multi-turn capability."
            )

    sys_tool_counts = stats["system_tool_counts"]
    if sys_tool_counts:
        zero_tools = sum(1 for c in sys_tool_counts if c == 0) / total
        if zero_tools > 0.10:
            risks.append(
                f"{zero_tools*100:.1f}% of rows have no parseable tools in system prompt. "
                "The _convert_toolace() converter may drop or misparse these."
            )

    if not risks:
        console.print("[green]No obvious distribution risks detected.[/green]")
    else:
        for i, risk in enumerate(risks, 1):
            console.print(f"[red]RISK {i}:[/red] {risk}\n")


def _print_percentile_table(title: str, values: list[int]) -> None:
    if not values:
        return
    vs = sorted(values)
    n = len(vs)

    def p(pct: float) -> int:
        return vs[min(int(pct / 100 * n), n - 1)]

    table = Table(title=title, show_header=True, header_style="bold")
    table.add_column("Stat", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("min", str(vs[0]))
    table.add_row("p25", str(p(25)))
    table.add_row("median", str(p(50)))
    table.add_row("p75", str(p(75)))
    table.add_row("p90", str(p(90)))
    table.add_row("p99", str(p(99)))
    table.add_row("max", str(vs[-1]))
    table.add_row("mean", str(int(sum(values) / n)))
    console.print(table)
    console.print()


if __name__ == "__main__":
    sys.exit(app())
