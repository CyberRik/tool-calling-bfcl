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

import json
import sys
from pathlib import Path
from typing import Optional

import typer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from toolcall_lm.eval.taubench_runner import run_taubench
from toolcall_lm.utils.logging import setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True)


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

    summary = run_taubench(
        model_path=model_path,
        domains=domains,
        num_trials=num_trials,
        output_dir=output_dir,
        port=port,
        user_model=user_model,
        user_provider=user_provider,
        smoke_test=smoke_test,
    )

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
