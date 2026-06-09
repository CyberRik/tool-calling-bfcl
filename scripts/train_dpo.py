"""CLI: launch a DPO (Stage-2 preference alignment) run.

Optional add-on. Mirrors scripts/train.py.

Usage:
    python scripts/train_dpo.py --config configs/train_dpo.yaml
    python scripts/train_dpo.py --config configs/train_dpo_dry_run.yaml
"""

from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

from toolcall_lm.training.dpo_trainer import run_dpo_training
from toolcall_lm.utils.config import apply_env_overrides, load_config
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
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
    cfg = load_config(config)
    # DPO starts from the MERGED SFT checkpoint named explicitly in the config.
    # apply_env_overrides() honors the SFT-oriented BASE_MODEL env override (correct
    # for train.py), which would clobber model.name and point DPO at the bare base
    # model instead — the wrong experiment. Apply env overrides for secrets/notify,
    # but preserve the configured merged-checkpoint path.
    configured_model = cfg.model.name
    cfg = apply_env_overrides(cfg)
    cfg.model.name = configured_model
    adapter_path = run_dpo_training(cfg, resume=resume)
    typer.echo(f"\nDone. DPO adapter saved to: {adapter_path}")
    typer.echo(
        "Next: merge onto the base, then eval:\n"
        f"  python scripts/merge_adapter.py {cfg.model.name} {adapter_path} "
        "outputs/merged_dpo_toolmind_exp3"
    )


if __name__ == "__main__":
    sys.exit(app())
