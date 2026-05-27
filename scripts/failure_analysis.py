"""CLI: standalone failure analysis on an existing BFCL run.
#Faulty script have to fix
Use this when you've already produced BFCL results and want to re-categorize
the failures (e.g. after editing the rules in
toolcall_lm.eval.failure_analysis).
"""

from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

from toolcall_lm.eval.event_log import EventLogger
from toolcall_lm.eval.failure_analysis import analyze_results
from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    config: str = typer.Option("configs/eval_bfcl.yaml", "--config", "-c"),
    results: str | None = typer.Option(None, "--results",
                                       help="override results dir"),
    out: str | None = typer.Option(None, "--out",
                                   help="override output report path"),
    events_dir: str | None = typer.Option(
        None,
        "--events-dir",
        help="optional directory for JSONL failure event logs",
    ),
):
    setup_logging()
    cfg = apply_env_overrides(load_config(config))
    results_dir = (
        resolve_path(results) if results
        else resolve_path(cfg.paths.output_dir) / cfg.eval.results_subdir
    )
    out_path = (
        resolve_path(out) if out
        else resolve_path(cfg.paths.output_dir) / cfg.eval.metrics_subdir / "failure_analysis.json"
    )

    event_log = EventLogger(log_dir=events_dir) if events_dir else None
    report = analyze_results(results_dir, out_path, event_log=event_log)
    typer.echo(f"\nReport written to {out_path}")
    typer.echo(f"Total examples : {report['total_examples_seen']}")
    typer.echo("By category:")
    for cat, count in sorted(report["by_category"].items(), key=lambda kv: -kv[1]):
        typer.echo(f"  {count:5d}  {cat}")


if __name__ == "__main__":
    sys.exit(app())
