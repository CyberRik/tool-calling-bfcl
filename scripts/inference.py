"""CLI: run inference. Two modes: `interactive` and `batch`.

Examples:
    python scripts/inference.py --config configs/inference.yaml --mode batch
    python scripts/inference.py --config configs/inference.yaml --mode interactive

To use a trained adapter, edit configs/inference.yaml -> inference.adapter_path
or pass --adapter <path> here.
"""

from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

from toolcall_lm.inference.cli import run_batch, run_interactive
from toolcall_lm.inference.engine import InferenceEngine
from toolcall_lm.utils.config import apply_env_overrides, load_config
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    config: str = typer.Option("configs/inference.yaml", "--config", "-c"),
    mode: str = typer.Option("batch", "--mode", "-m",
                             help="batch | interactive"),
    adapter: str | None = typer.Option(None, "--adapter",
                                       help="override inference.adapter_path"),
):
    setup_logging()
    cfg = apply_env_overrides(load_config(config))
    if adapter is not None:
        cfg.inference.adapter_path = adapter

    engine = InferenceEngine(cfg)
    if mode == "batch":
        run_batch(engine)
    elif mode == "interactive":
        run_interactive(engine)
    else:
        typer.echo(f"unknown mode: {mode}", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    sys.exit(app())
