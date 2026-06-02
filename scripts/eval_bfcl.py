"""CLI: run BFCL evaluation.

Usage:
    python scripts/eval_bfcl.py --config configs/eval_bfcl.yaml

Reads cfg.eval to decide whether to drive the model locally or via the API
server. Saves predictions + per-category scores under outputs/.
"""

from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

from toolcall_lm.eval.bfcl_runner import run_bfcl
from toolcall_lm.eval.event_log import EventLogger
from toolcall_lm.eval.failure_analysis import analyze_results
from toolcall_lm.tracking import wandb_setup
from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(config: str = typer.Option("configs/eval_bfcl.yaml", "--config", "-c")):
    setup_logging()
    cfg = apply_env_overrides(load_config(config))
    
    # Initialize wandb
    wandb_setup.init_run(
        project="toolcall_lm", 
        name=f"eval_{cfg.eval.metrics_subdir}", 
        config=dict(cfg) if hasattr(cfg, 'keys') else cfg
    )

    metrics = run_bfcl(cfg)

    typer.echo("\n=== BFCL summary ===")
    if metrics["average_accuracy"] is not None:
        typer.echo(f"Average accuracy: {metrics['average_accuracy']:.3f}")
    for cat, info in metrics["per_category"].items():
        typer.echo(f"  {cat:20s}  {info.get('accuracy')}")

    # Log top-level metrics to wandb
    log_data = {"average_accuracy": metrics.get("average_accuracy")}
    for cat, info in metrics.get("per_category", {}).items():
        log_data[f"accuracy/{cat}"] = info.get("accuracy")

    if cfg.eval.run_failure_analysis:
        results_dir = resolve_path(cfg.paths.output_dir) / cfg.eval.results_subdir
        metrics_dir = resolve_path(cfg.paths.output_dir) / cfg.eval.metrics_subdir
        out_path = metrics_dir / "failure_analysis.json"
        events_dir = metrics_dir / "events"
        event_log = EventLogger(log_dir=events_dir)
        report = analyze_results(results_dir, out_path, event_log=event_log)
        typer.echo(f"Failure event logs: {events_dir}")
        typer.echo("\n=== Failure analysis ===")
        for cat, count in sorted(report["by_category"].items(), key=lambda kv: -kv[1]):
            typer.echo(f"  {count:5d}  {cat}")
            log_data[f"failure_count/{cat}"] = count

    wandb_setup.log_metrics(log_data)
    wandb_setup.finish_run()

if __name__ == "__main__":
    sys.exit(app())
