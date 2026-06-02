"""CLI: convert raw training JSONL -> unified processed JSONL.

Reads `paths.train_raw` (default: ./data/train/raw) and writes
`paths.train_processed/train.jsonl`.

Each raw .jsonl file may use any of the input shapes that
`toolcall_lm.data.preprocess._normalize_row` understands. Rows that fail
schema validation are dropped, and the script prints a summary so you
notice when a non-trivial fraction is being thrown out.
"""

from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

from toolcall_lm.data.preprocess import preprocess_directory
from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(config: str = typer.Option("configs/base.yaml", "--config", "-c")):
    setup_logging()
    cfg = apply_env_overrides(load_config(config))
    input_dir = resolve_path(cfg.paths.train_raw)
    output_file = resolve_path(cfg.paths.train_processed) / "train.jsonl"

    if not input_dir.exists():
        typer.echo(
            f"ERROR: raw training dir does not exist: {input_dir}\n"
            f"Create it and drop your .jsonl files in.",
            err=True,
        )
        raise typer.Exit(code=1)

    stats = preprocess_directory(input_dir, output_file)

    typer.echo("\n=== Preprocess summary ===")
    typer.echo(f"  input files     : {stats['files']}")
    typer.echo(f"  total rows in   : {stats['total_in']}")
    typer.echo(f"  kept            : {stats['kept']}")
    typer.echo(f"  rejected        : {stats['rejected']}")
    if stats["rejection_reasons"]:
        typer.echo("  rejection reasons:")
        for reason, count in sorted(
            stats["rejection_reasons"].items(), key=lambda kv: -kv[1]
        ):
            typer.echo(f"    {count:6d}  {reason}")

    if stats["kept"] == 0:
        typer.echo("No examples passed validation — exiting non-zero.", err=True)
        raise typer.Exit(code=2)


if __name__ == "__main__":
    sys.exit(app())
