"""CLI: launch a fine-tuning run.

Usage:
    python scripts/train.py --config configs/train_lora_bf16.yaml
    python scripts/train.py --config configs/train_dry_run.yaml
"""

from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

from toolcall_lm.utils.config import apply_env_overrides, load_config
from toolcall_lm.utils.env_sanitize import sanitize_process_env
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
sanitize_process_env()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    config: str = typer.Option(..., "--config", "-c"),
    resume: str = typer.Option(
        "auto",
        "--resume",
        "-r",
        help=(
            "Checkpoint resume mode. "
            "'auto'/'latest': resume from the highest checkpoint-N in output_dir. "
            "'none': always start fresh. "
            "'<path>': resume from that specific directory."
        ),
    ),
):
    setup_logging()
    cfg = apply_env_overrides(load_config(config))

    # Engine dispatch. Default 'trl' preserves the legacy TRL/PEFT path; set
    # `engine: unsloth` in the config for the NF4 QLoRA production path. The
    # import is lazy so legacy runs never import unsloth (and vice-versa).
    engine = str(cfg.get("engine", "trl")).lower()
    if engine in ("unsloth", "nf4", "qlora_unsloth"):
        from toolcall_lm.training.unsloth_trainer import run_training
        typer.echo("Engine: unsloth (NF4 QLoRA)")
    elif engine in ("trl", "peft", "te", "fp8"):
        from toolcall_lm.training.trainer import run_training
        typer.echo(f"Engine: {engine} (legacy TRL/PEFT)")
    else:
        raise typer.BadParameter(
            f"Unknown engine {engine!r}. Use 'unsloth' or 'trl'."
        )

    adapter_path = run_training(cfg, resume=resume)
    typer.echo(f"\nDone. Adapter saved to: {adapter_path}")
    typer.echo("Next: point inference.yaml's adapter_path at this directory.")


if __name__ == "__main__":
    sys.exit(app())
