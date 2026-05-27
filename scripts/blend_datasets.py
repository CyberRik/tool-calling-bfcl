"""CLI: Blend multiple raw JSONL datasets according to a recipe."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from toolcall_lm.utils.config import resolve_path

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()

@app.command()
def main(recipe: str = typer.Option("configs/blend_recipe.yaml", "--recipe", "-r")):
    """Blend multiple raw JSONL datasets according to a recipe."""
    recipe_path = resolve_path(recipe)
    if not recipe_path.exists():
        console.print(f"[red]Error: Recipe file not found at {recipe_path}[/red]")
        raise typer.Exit(code=1)

    with open(recipe_path, "r") as f:
        cfg = yaml.safe_load(f)

    random.seed(cfg.get("seed", 42))

    output_file = resolve_path(cfg["output_file"])
    output_dir = output_file.parent

    # Clear output directory if requested, to prevent mixing with old files
    if cfg.get("clear_output_dir", False) and output_dir.exists():
        for file in output_dir.glob("*.jsonl"):
            file.unlink()
            console.print(f"[dim]Removed old file: {file.name}[/dim]")
            
    output_dir.mkdir(parents=True, exist_ok=True)

    blended_data = []
    table = Table(title="Dataset Blending Summary")
    table.add_column("Dataset", style="cyan")
    table.add_column("Original Count", justify="right")
    table.add_column("Sampled Count", justify="right", style="green")
    table.add_column("Rule Applied")

    for ds in cfg.get("datasets", []):
        path = resolve_path(ds["path"])
        if not path.exists():
            console.print(f"[yellow]Warning: Dataset not found {path}[/yellow]")
            continue

        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        orig_count = len(lines)
        if "count" in ds:
            target_count = min(ds["count"], orig_count)
            rule = f"Exact count ({ds['count']})"
        else:
            weight = float(ds.get("weight", 1.0))
            target_count = int(orig_count * weight)
            rule = f"Weight ({weight})"

        sampled = random.sample(lines, target_count)
        blended_data.extend(sampled)

        table.add_row(ds.get("name", path.name), str(orig_count), str(target_count), rule)

    console.print("\nShuffling mixed dataset...")
    random.shuffle(blended_data)

    with open(output_file, "w", encoding="utf-8") as f:
        for line in blended_data:
            f.write(line)

    console.print(table)
    console.print(f"\n[bold green]Successfully wrote {len(blended_data)} mixed examples to {output_file}[/bold green]")
    console.print("You can now run [bold]make preprocess[/bold] to parse, normalize, and validate the blended dataset.")

if __name__ == "__main__":
    sys.exit(app())
