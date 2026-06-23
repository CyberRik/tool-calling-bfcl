"""TauBench evaluation runner.

Wraps the tau_bench Python API around a vLLM OpenAI-compatible server.
We start the server, run evaluation, collect metrics, and stop the server.

Invariants:
- model_path must be a merged (non-PEFT) checkpoint directory.
  Use merge_and_save_full() if you only have a LoRA adapter.
- max_concurrency can be raised above 1; vLLM handles concurrent requests
  with continuous batching.
- Both the agent and user simulator are routed through the same local
  endpoint. The user sim doesn't need tool-calling support.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from math import comb
from pathlib import Path
from typing import Any

from ..utils.io import write_json_atomic
from ..utils.logging import get_logger

log = get_logger(__name__)

_HEALTH_INTERVAL_S = 3
_HEALTH_TIMEOUT_S = 600      # vLLM kernel compilation on first launch can take 5+ min
DEFAULT_PORT = 8765

PYTHON_BIN = sys.executable
REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Optional Weave tracing
# ---------------------------------------------------------------------------

def _maybe_init_weave(project: str | None) -> bool:
    """Initialise W&B Weave so every tau_bench model turn is auto-traced.

    tau_bench routes both the agent and the user-simulator through LiteLLM;
    Weave's LiteLLM integration patches those calls at ``weave.init()`` time,
    so calling this once before ``tb_run`` captures every turn's prompt,
    response, latency, and token counts in the Weave trace explorer — useful
    for inspecting multi-turn "narrate-instead-of-act" failures.

    No-op (returns False) when ``project`` is falsy or ``weave`` is not
    installed, so the eval path never hard-depends on Weave.
    """
    if not project:
        return False
    try:
        import weave  # noqa: PLC0415  (optional dependency, imported lazily)
    except ImportError:
        log.warning(
            "weave tracing requested (project=%s) but the 'weave' package is "
            "not installed; continuing without tracing. `pip install weave`.",
            project,
        )
        return False
    weave.init(project)
    log.info("Weave tracing enabled → project=%s", project)
    return True


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_taubench(
    model_path: str | Path,
    *,
    domains: list[str] | None = None,
    num_trials: int = 1,
    max_concurrency: int = 1,
    task_ids: list[int] | None = None,
    output_dir: str | Path = "outputs/taubench",
    port: int = DEFAULT_PORT,
    user_model: str | None = None,
    user_provider: str = "openai",
    smoke_test: bool = False,
    weave_project: str | None = None,
) -> dict:
    """Run TauBench against a merged ToolCallLM checkpoint.

    Args:
        model_path: Path to a merged HuggingFace model directory.
        domains: TauBench domains to evaluate ("retail", "airline"). Both by default.
        num_trials: Independent trials per task for pass^k computation.
        max_concurrency: Parallel tasks. vLLM batches concurrently; 4 is a safe default.
        task_ids: Specific task IDs to run. Smoke test uses [0].
        output_dir: Directory for raw results and summary.json.
        port: Port for the local inference server.
        user_model: Model name for user simulator (defaults to same as agent).
        user_provider: LiteLLM provider for user simulator.
        smoke_test: If True, run only task 0 on retail.
        weave_project: If set, enable W&B Weave tracing under this project so
            every agent/user-simulator turn is captured. No-op if weave is not
            installed.

    Returns:
        Summary dict with per-domain scores and aggregate pass^k.
    """
    model_path = Path(model_path)
    if not model_path.is_absolute():
        model_path = (REPO_ROOT / model_path).resolve()

    _validate_merged_model(model_path)

    if domains is None:
        domains = ["retail"]
    if smoke_test:
        domains = ["retail"]
        task_ids = [0]
        num_trials = 1

    output_dir_path = _resolve_output_dir(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Patch LiteLLM for tracing before any tau_bench / LiteLLM call is made.
    _maybe_init_weave(weave_project)

    server_proc = _start_server(model_path, port)
    try:
        if not _wait_for_server(port):
            raise RuntimeError(
                f"vLLM server did not become ready on port {port} "
                f"within {_HEALTH_TIMEOUT_S}s. Check vLLM stderr logs."
            )
        log.info("Server ready on port %d", port)

        # Use model directory name as the model identifier for litellm/tau-bench.
        agent_model = model_path.name
        sim_model = user_model or agent_model

        all_results: dict[str, Any] = {
            "model_path": str(model_path),
            "num_trials": num_trials,
            "domains": {},
        }
        t0 = time.time()

        for domain in domains:
            log.info("Evaluating domain: %s", domain)
            domain_dir = output_dir_path / domain
            domain_dir.mkdir(parents=True, exist_ok=True)

            results = _run_domain(
                domain=domain,
                agent_model=agent_model,
                agent_provider="openai",
                user_model=sim_model,
                user_provider=user_provider,
                log_dir=str(domain_dir),
                num_trials=num_trials,
                max_concurrency=max_concurrency,
                task_ids=task_ids or [],
                port=port,
            )
            metrics = _compute_metrics(results, num_trials)
            all_results["domains"][domain] = metrics
            write_json_atomic(domain_dir / "summary.json", metrics)
            log.info("%s  success_rate=%.3f  n_tasks=%d",
                     domain, metrics.get("success_rate") or 0, metrics.get("n_tasks", 0))

        all_results["runtime_seconds"] = round(time.time() - t0, 1)
        all_results["aggregate"] = _aggregate(all_results["domains"])

        write_json_atomic(output_dir_path / "summary.json", all_results)
        log.info("Summary → %s/summary.json", output_dir_path)
        return all_results

    finally:
        _stop_server(server_proc)


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------

def _start_server(model_path: Path, port: int) -> subprocess.Popen:
    """Launch a vLLM OpenAI-compatible server in the background.

    Uses the same flags as the BFCL evaluation path (bfcl_runner → base_oss_handler):
    --dtype auto, --max-model-len 8192, --gpu-memory-utilization 0.85, --trust-remote-code.
    """
    vllm_bin = str(Path(sys.executable).parent / "vllm")
    cmd = [
        vllm_bin, "serve", str(model_path),
        "--served-model-name", model_path.name,
        "--port", str(port),
        "--dtype", "auto",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.70",
        "--trust-remote-code",
        # TauBench's tool-calling agent sends tool_choice="auto"; vLLM's
        # OpenAI server only honors that when tool parsing is enabled.
        # The merged model emits Hermes-style <tool_call> JSON (Qwen3).
        "--enable-auto-tool-choice",
        # Model emits pythonic [func(arg=val)] calls (XLAM/BFCL format), not Hermes
        # <tool_call> JSON. Use the pythonic tool parser + qwen3 reasoning parser to
        # strip the empty <think> block so the call is detected. (2026-06-18)
        "--tool-call-parser", "pythonic",
        "--reasoning-parser", "qwen3",
    ]
    log.info("Starting vLLM server: %s", " ".join(cmd))
    return subprocess.Popen(cmd, cwd=str(REPO_ROOT))


def _wait_for_server(port: int) -> bool:
    """Poll /health every few seconds until the server is ready or timeout."""
    import urllib.request
    import urllib.error

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + _HEALTH_TIMEOUT_S
    log.info("Waiting for server on port %d (timeout %ds)…", port, _HEALTH_TIMEOUT_S)
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(_HEALTH_INTERVAL_S)
    return False


def _stop_server(proc: subprocess.Popen) -> None:
    """SIGTERM the server; SIGKILL after 10 s if it doesn't exit."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    log.info("Server stopped (pid %d)", proc.pid)


# ---------------------------------------------------------------------------
# TauBench execution
# ---------------------------------------------------------------------------

def _run_domain(
    domain: str,
    agent_model: str,
    agent_provider: str,
    user_model: str,
    user_provider: str,
    log_dir: str,
    num_trials: int,
    max_concurrency: int,
    task_ids: list[int],
    port: int,
) -> list:
    """Run tau_bench for one domain and return raw EnvRunResult list."""
    from tau_bench.run import run as tb_run
    from tau_bench.types import RunConfig

    # Route litellm's openai provider to our local server for this process.
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    # litellm validates that OPENAI_API_KEY is present even for local endpoints.
    os.environ.setdefault("OPENAI_API_KEY", "none")

    cfg = RunConfig(
        model=agent_model,
        model_provider=agent_provider,
        user_model=user_model,
        user_model_provider=user_provider,
        env=domain,
        agent_strategy="tool-calling",
        temperature=0.0,
        task_split="test",
        num_trials=num_trials,
        max_concurrency=max_concurrency,
        task_ids=task_ids,
        log_dir=log_dir,
        seed=42,
        user_strategy="llm",
    )
    return tb_run(cfg)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _compute_metrics(results: list, num_trials: int) -> dict:
    """Compute success_rate and pass^k from EnvRunResult list."""
    if not results:
        return {"success_rate": None, "pass_hat_k": {}, "n_tasks": 0, "n_results": 0}

    def _ok(r: float) -> bool:
        return (1 - 1e-6) <= r <= (1 + 1e-6)

    rewards = [r.reward for r in results]
    success_rate = round(sum(rewards) / len(rewards), 4)

    # c_per_task[task_id] = number of successful trials for that task
    c_per_task: dict[int, int] = {}
    for r in results:
        c_per_task.setdefault(r.task_id, 0)
        if _ok(r.reward):
            c_per_task[r.task_id] += 1

    pass_hat_k: dict[str, float] = {}
    for k in range(1, num_trials + 1):
        total = sum(comb(c, k) / comb(num_trials, k) for c in c_per_task.values())
        pass_hat_k[f"k{k}"] = round(total / len(c_per_task), 4)

    return {
        "success_rate": success_rate,
        "pass_hat_k": pass_hat_k,
        "n_tasks": len(c_per_task),
        "n_results": len(results),
    }


def _aggregate(domain_results: dict) -> dict:
    rates = [
        d["success_rate"]
        for d in domain_results.values()
        if d.get("success_rate") is not None
    ]
    return {"avg_success_rate": round(sum(rates) / len(rates), 4) if rates else None}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_merged_model(model_path: Path) -> None:
    """Raise if model_path doesn't look like a complete merged HF model."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    has_weights = (model_path / "model.safetensors").exists() or any(
        model_path.glob("model-*-of-*.safetensors")
    )
    if not (model_path / "config.json").exists() or not has_weights:
        raise FileNotFoundError(
            f"{model_path} is missing config.json or model weights. "
            "Run merge_and_save_full() to create a merged checkpoint."
        )


def _resolve_output_dir(output_dir: str | Path) -> Path:
    p = Path(output_dir)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()
