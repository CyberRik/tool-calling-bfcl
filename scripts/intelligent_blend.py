"""Intelligent Blender: Diversity-based sampling for training mixtures.

This script uses a 'coverage_report.json' (created by analyze_coverage.py)
to score a candidate dataset (e.g. ToolACE) and pick only the most 
valuable examples that fill 'knowledge gaps' in the base dataset.

Scoring Criteria:
  1. Domain Novelty: Is the tool in a domain the base lacks?
  2. Structural Novelty: Is the conversation deeper than the average?
  3. Complexity: Does it feature parallel calls?
  4. Resilience: Does it contain error-recovery loops?
"""

from __future__ import annotations

import json
import random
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

# Reuse domain identification from analyzer for consistency
from scripts.analyze_coverage import identify_domain

@app.command()
def main(
    recipe: str = typer.Option("configs/blend_recipe.yaml", "--recipe", "-r"),
    baseline_path: str = typer.Option("data/train/coverage_report.json", "--baseline", "-b"),
):
    """Perform intelligent diversity-based sampling."""
    recipe_p = resolve_path(recipe)
    baseline_p = resolve_path(baseline_path)
    
    if not baseline_p.exists():
        console.print(f"[red]Error: Baseline report not found at {baseline_p}. Run analyze_coverage.py first.[/red]")
        raise typer.Exit(code=1)

    with open(recipe_p, "r") as f:
        cfg = yaml.safe_load(f)
    with open(baseline_p, "r") as f:
        baseline = json.load(f)

    random.seed(cfg.get("seed", 42))
    
    output_file = resolve_path(cfg["output_file"])
    if cfg.get("clear_output_dir", False) and output_file.parent.exists():
        for f in output_file.parent.glob("*.jsonl"):
            f.unlink()

    blended_data = []
    summary_table = Table(title="Intelligent Blending Summary")
    summary_table.add_column("Dataset", style="cyan")
    summary_table.add_column("Original", justify="right")
    summary_table.add_column("Sampled", justify="right", style="green")
    summary_table.add_column("Strategy")

    for ds in cfg.get("datasets", []):
        path = resolve_path(ds["path"])
        if not path.exists():
            console.print(f"[yellow]Warning: Skipping {path}[/yellow]")
            continue

        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        orig_count = len(lines)
        target_count = ds.get("count") or int(orig_count * ds.get("weight", 1.0))
        
        # Strategy selection
        strategy = ds.get("strategy", "random")
        
        if strategy == "random" or ds.get("weight", 0) >= 1.0:
            sampled = random.sample(lines, target_count)
            rule = "Random/Full"
        else:
            # INTELLIGENT SCORING
            console.print(f"[cyan]Intelligently scoring {ds['name']}...[/cyan]")
            scored_lines = []
            
            with Progress() as progress:
                task = progress.add_task(f"Scoring {ds['name']}", total=len(lines))
                for line in lines:
                    try:
                        row = json.loads(line)
                        score = calculate_diversity_score(row, baseline)
                        scored_lines.append((score, line))
                    except:
                        pass
                    progress.update(task, advance=1)
            
            # Sort by score descending and take top N
            scored_lines.sort(key=lambda x: x[0], reverse=True)
            sampled = [line for score, line in scored_lines[:target_count]]
            rule = f"Diversity-First (Top {target_count})"

        blended_data.extend(sampled)
        summary_table.add_row(ds.get("name", path.name), str(orig_count), str(len(sampled)), rule)

    # Final shuffle & write
    random.shuffle(blended_data)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        for line in blended_data:
            f.write(line)

    console.print(summary_table)
    console.print(f"\n[bold green]Successfully wrote {len(blended_data)} mixed examples to {output_file}[/bold green]")


def calculate_diversity_score(row: dict, baseline: dict) -> float:
    """Calculate how 'novel' an example is relative to the baseline."""
    score = 0.0
    text_content = json.dumps(row).lower()
    
    # 1. Domain Novelty (Weight: 2.0)
    # Give high score if the tool domain is NOT in the top of the baseline
    tools = row.get("tools", [])
    if isinstance(tools, str): 
        try: tools = json.loads(tools)
        except: tools = []
    
    row_domains = []
    for t in tools:
        name = t.get("name") or t.get("function", {}).get("name", "")
        desc = t.get("description", "")
        domain = identify_domain(name + " " + desc)
        row_domains.append(domain)
        
    # If the domain is rare in the baseline, boost score
    for domain in set(row_domains):
        baseline_freq = baseline["domains"].get(domain, 0)
        if baseline_freq < (baseline["total_examples"] * 0.05): # Rare = <5%
            score += 2.0
            
    # 2. Structural Novelty (Weight: 1.5)
    # Give higher score for deeper conversations
    msgs = row.get("messages") or row.get("conversations") or []
    turn_count = len(msgs)
    if turn_count > baseline["avg_turns"]:
        score += min((turn_count - baseline["avg_turns"]) * 0.5, 2.0)
        
    # 3. Complexity (Weight: 1.0)
    # Reward parallel tool calls
    if text_content.count("tool_call") > 1 or text_content.count("call_") > 1:
        if baseline["parallel_ratio"] < 0.1: # If base is weak on parallel
            score += 1.0
            
    # 4. Resilience (Weight: 2.0)
    # Reward error recovery patterns
    if any(k in text_content for k in ["error", "invalid", "exception", "failed", "not found"]):
        score += 2.0

    return score

if __name__ == "__main__":
    sys.exit(app())
