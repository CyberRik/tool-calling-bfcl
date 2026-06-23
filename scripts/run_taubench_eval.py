"""TauBench evaluation entry point.

Prerequisites:
    pip install "git+https://github.com/sierra-research/tau-bench.git"
    # model must be a merged checkpoint (not a LoRA adapter)
    # use merge_and_save_full() if you only have a LoRA checkpoint

Usage — smoke test (1 task, fastest path):
    python scripts/run_taubench_eval.py \\
        --model-path outputs/merged_qwen3_xlam \\
        --smoke-test

Usage — full retail baseline:
    python scripts/run_taubench_eval.py \\
        --model-path outputs/merged_qwen3_xlam \\
        --domain retail

Usage — both domains:
    python scripts/run_taubench_eval.py \\
        --model-path outputs/merged_qwen3_xlam \\
        --domain both

Usage — pass^3 reliability estimate:
    python scripts/run_taubench_eval.py \\
        --model-path outputs/merged_qwen3_xlam \\
        --domain retail \\
        --num-trials 3

Results are written to:
    outputs/taubench/summary.json              (aggregate)
    outputs/taubench/{domain}/summary.json     (per-domain)
    outputs/taubench/{domain}/*.json           (raw tau-bench trajectories)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from toolcall_lm.eval.taubench_runner import run_taubench
from toolcall_lm.tracking import wandb_setup
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


def _flatten_for_wandb(summary: dict) -> dict:
    """Flatten the TauBench summary dict into a flat metric namespace for W&B."""
    flat: dict[str, float] = {}
    for domain, metrics in summary.get("domains", {}).items():
        sr = metrics.get("success_rate")
        if sr is not None:
            flat[f"taubench/{domain}/success_rate"] = sr
        flat[f"taubench/{domain}/n_tasks"] = metrics.get("n_tasks", 0)
        flat[f"taubench/{domain}/n_results"] = metrics.get("n_results", 0)
        for k_label, score in metrics.get("pass_hat_k", {}).items():
            flat[f"taubench/{domain}/pass_hat_{k_label}"] = score
    avg = summary.get("aggregate", {}).get("avg_success_rate")
    if avg is not None:
        flat["taubench/aggregate/avg_success_rate"] = avg
    if summary.get("runtime_seconds") is not None:
        flat["taubench/runtime_seconds"] = summary["runtime_seconds"]
    return flat


@app.command()
def main(
    model_path: str = typer.Option(
        ..., "--model-path", "-m",
        help="Path to a merged HuggingFace model dir (output of merge_and_save_full).",
    ),
    domain: str = typer.Option(
        "retail", "--domain", "-d",
        help="Domain to evaluate: retail | airline | both.",
    ),
    num_trials: int = typer.Option(
        1, "--num-trials", "-n",
        help="Number of independent trials per task (used for pass^k). 1 = quick baseline.",
    ),
    output_dir: str = typer.Option(
        "outputs/taubench", "--output-dir", "-o",
        help="Directory for results and summary.json.",
    ),
    port: int = typer.Option(
        8765, "--port", "-p",
        help="Port for the local inference server.",
    ),
    user_model: Optional[str] = typer.Option(
        None, "--user-model",
        help="Model name for the user simulator. Defaults to the agent model (same endpoint).",
    ),
    user_provider: str = typer.Option(
        "openai", "--user-provider",
        help="LiteLLM provider for the user simulator. Use 'openai' for any OpenAI-compatible endpoint.",
    ),
    smoke_test: bool = typer.Option(
        False, "--smoke-test",
        help="Run only task 0 on retail. Verifies server + TauBench connectivity. ~2 min.",
    ),
    no_wandb: bool = typer.Option(
        False, "--no-wandb",
        help="Disable Weights & Biases logging for this run (e.g. for smoke tests).",
    ),
    run_name: Optional[str] = typer.Option(
        None, "--run-name",
        help="W&B run name. Defaults to taubench_<model>_<domains>.",
    ),
    weave_project: Optional[str] = typer.Option(
        None, "--weave-project",
        help="Enable W&B Weave tracing under this project (e.g. 'toolcall_lm') "
             "to capture every agent/user-simulator turn. Off by default; "
             "requires `pip install weave`.",
    ),
) -> None:
    """Evaluate a ToolCallLM model on TauBench.

    Starts the inference server automatically, runs TauBench, collects scores,
    and shuts the server down. The model must be a merged checkpoint.
    """
    setup_logging()

    if domain == "both":
        domains = ["retail", "airline"]
    elif domain in ("retail", "airline"):
        domains = [domain]
    else:
        typer.echo(f"[error] Unknown domain '{domain}'. Use: retail | airline | both", err=True)
        raise typer.Exit(1)

    # --no-wandb (or a smoke test) flips WANDB_MODE so wandb_setup degrades to no-ops.
    if no_wandb or smoke_test:
        os.environ["WANDB_MODE"] = "disabled"

    wandb_name = run_name or f"taubench_{Path(model_path).name}_{'-'.join(domains)}"
    wandb_setup.init_run(
        project="toolcall_lm",
        name=wandb_name,
        config={
            "model_path": model_path,
            "domains": domains,
            "num_trials": num_trials,
            "user_provider": user_provider,
            "smoke_test": smoke_test,
        },
        tags=["taubench"],
    )

    summary = run_taubench(
        model_path=model_path,
        domains=domains,
        num_trials=num_trials,
        output_dir=output_dir,
        port=port,
        user_model=user_model,
        user_provider=user_provider,
        smoke_test=smoke_test,
        weave_project=weave_project,
    )

    wandb_setup.log_metrics(_flatten_for_wandb(summary))
    wandb_setup.finish_run()

    typer.echo("\n=== TauBench Results ===")
    for domain_name, metrics in summary.get("domains", {}).items():
        typer.echo(f"\n{domain_name.upper()}")
        sr = metrics.get("success_rate")
        typer.echo(f"  success_rate : {sr:.3f}" if sr is not None else "  success_rate : N/A")
        typer.echo(f"  n_tasks      : {metrics.get('n_tasks', '?')}")
        for k_label, score in metrics.get("pass_hat_k", {}).items():
            typer.echo(f"  pass^{k_label[1:]}        : {score:.4f}")

    agg = summary.get("aggregate", {})
    avg = agg.get("avg_success_rate")
    if avg is not None:
        typer.echo(f"\nAggregate avg_success_rate : {avg:.3f}")

    typer.echo(f"Runtime                    : {summary.get('runtime_seconds')}s")
    typer.echo(f"\nFull results → {output_dir}/summary.json")


if __name__ == "__main__":
    sys.exit(app())
