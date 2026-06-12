"""CLI: print a few processed examples and run schema validation across all."""

from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

from toolcall_lm.data.inspect import inspect_processed
from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    config: str = typer.Option("configs/base.yaml", "--config", "-c"),
    n: int = typer.Option(3, "--n", help="how many examples to print"),
):
    cfg = apply_env_overrides(load_config(config))
    path = resolve_path(cfg.paths.train_processed) / "train_with_synthetic_exp4_50k.jsonl"
    if not path.exists():
        typer.echo(f"ERROR: no processed dataset at {path}. Run preprocess first.",
                   err=True)
        raise typer.Exit(code=1)
    stats = inspect_processed(path, n=n)
    if stats["bad"]:
        typer.echo("Some rows failed schema — exiting non-zero.", err=True)
        raise typer.Exit(code=2)


if __name__ == "__main__":
    sys.exit(app())
