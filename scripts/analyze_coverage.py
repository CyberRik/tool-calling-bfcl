"""Analyzer: Map the semantic and structural coverage of a base dataset.

This script identifies what the model 'already knows' by extracting:
  - Domain Map: Key clusters of tool categories/names.
  - Structural Profile: Distribution of turn counts and parallel calls.
  - Failure Profile: Presence of error-recovery patterns.

The output is used by the Intelligent Blender to prioritize novel examples.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from toolcall_lm.utils.config import resolve_path

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()

# Common keywords used to bucket tools into domains
DOMAIN_KEYWORDS = {
    "weather": ["weather", "forecast", "temperature", "rain", "humidity"],
    "finance": ["stock", "price", "crypto", "trading", "finance", "bank", "exchange"],
    "communication": ["email", "gmail", "message", "slack", "notification", "mail"],
    "media": ["music", "video", "youtube", "play", "spotify", "media", "album"],
    "commerce": ["order", "cart", "product", "price", "shipping", "ecommerce", "buy"],
    "travel": ["flight", "hotel", "booking", "reservation", "travel", "map", "destination"],
    "system": ["file", "system", "os", "process", "memory", "disk", "hardware"],
    "productivity": ["calendar", "event", "meeting", "task", "todo", "reminder"],
    "creative": ["image", "generate", "stable-diffusion", "pixel", "canvas", "draw"],
}

def identify_domain(text: str) -> str:
    text = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(k in text for k in keywords):
            return domain
    return "other"

@app.command()
def main(
    input_path: str = typer.Option("./data/xlam/raw/xlam-function-calling-60k.jsonl", "--input", "-i"),
    output_path: str = typer.Option("data/train/coverage_report.json", "--output", "-o"),
):
    """Analyze the base dataset to create a coverage baseline."""
    input_file = resolve_path(input_path)
    output_file = resolve_path(output_path)
    
    if not input_file.exists():
        console.print(f"[red]Error: Input file not found at {input_file}[/red]")
        raise typer.Exit(code=1)

    domains = Counter()
    turn_counts = Counter()
    parallel_calls = 0
    error_recovery = 0
    total_examples = 0
    tool_names = Counter()

    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    with Progress() as progress:
        task = progress.add_task("[cyan]Analyzing coverage...", total=len(lines))
        for line in lines:
            try:
                row = json.loads(line)
                total_examples += 1
                
                # Analyze Tools
                tools = row.get("tools", [])
                if isinstance(tools, str): # Handle some raw formats
                    try: tools = json.loads(tools)
                    except: tools = []
                
                for t in tools:
                    name = t.get("name") or t.get("function", {}).get("name")
                    if name:
                        tool_names[name] += 1
                        domains[identify_domain(name + " " + t.get("description", ""))] += 1

                # Analyze Conversation Structure
                msgs = row.get("messages") or row.get("conversations") or []
                turn_counts[len(msgs)] += 1
                
                # Detect parallel calls & error patterns
                text_content = json.dumps(row).lower()
                if text_content.count("tool_call") > 1 or text_content.count("call_") > 1:
                    parallel_calls += 1
                
                if any(k in text_content for k in ["error", "invalid", "exception", "failed", "not found"]):
                    error_recovery += 1

            except Exception:
                pass
            progress.update(task, advance=1)

    # Compile baseline
    baseline = {
        "total_examples": total_examples,
        "domains": dict(domains.most_common(20)),
        "top_tools": [t for t, _ in tool_names.most_common(50)],
        "avg_turns": sum(k * v for k, v in turn_counts.items()) / total_examples if total_examples > 0 else 0,
        "parallel_ratio": parallel_calls / total_examples if total_examples > 0 else 0,
        "error_recovery_ratio": error_recovery / total_examples if total_examples > 0 else 0,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(baseline, f, indent=2)

    # Display Report
    console.print(f"\n[bold green]Analysis Complete. Report saved to {output_file}[/bold green]\n")
    
    table = Table(title="Base Dataset Coverage Baseline")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    
    table.add_row("Total Examples", str(total_examples))
    table.add_row("Top Domain", domains.most_common(1)[0][0] if domains else "N/A")
    table.add_row("Avg Turns", f"{baseline['avg_turns']:.2f}")
    table.add_row("Parallel Call %", f"{baseline['parallel_ratio']*100:.1f}%")
    table.add_row("Error Recovery %", f"{baseline['error_recovery_ratio']*100:.1f}%")
    
    console.print(table)

if __name__ == "__main__":
    sys.exit(app())
