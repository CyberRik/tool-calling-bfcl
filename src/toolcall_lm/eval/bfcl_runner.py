"""Wrap the official `bfcl` CLI.

We don't reimplement BFCL — the upstream evaluator handles the test data,
oracle answers, and AST-based correctness checks. Our job is:

  1. Make sure the BFCL data + working directory exist.
  2. Build the right environment variables for our backend choice.
  3. Invoke `bfcl generate` (model prediction) then `bfcl evaluate` (scoring).
  4. Copy the results + metric files into our outputs/ tree.

If BFCL bumps its CLI in a future release, *only this file* should need to
change.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from ..utils.config import DotDict, resolve_path
from ..utils.io import read_json, write_json_atomic
from ..utils.logging import get_logger

log = get_logger(__name__)


def run_bfcl(cfg: DotDict) -> dict:
    """Run BFCL with the settings in `cfg.eval` and return the scores."""
    paths = cfg.paths
    bfcl_data = resolve_path(paths.bfcl_data)
    if not bfcl_data.exists():
        raise FileNotFoundError(
            f"BFCL data dir not found at {bfcl_data}. "
            "Run scripts/download_bfcl.sh first."
        )

    output_root = resolve_path(paths.output_dir)
    results_dir = output_root / cfg.eval.results_subdir
    metrics_dir = output_root / cfg.eval.metrics_subdir
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    env = _build_env(cfg)
    cmd_gen = _build_generate_cmd(cfg, results_dir)
    cmd_eval = _build_evaluate_cmd(cfg, results_dir, metrics_dir)

    log.info("Running BFCL generate: %s", " ".join(cmd_gen))
    _run(cmd_gen, env)

    log.info("Running BFCL evaluate: %s", " ".join(cmd_eval))
    _run(cmd_eval, env)

    metrics = _collect_metrics(metrics_dir, cfg.eval.categories)
    write_json_atomic(metrics_dir / "summary.json", metrics)
    log.info("BFCL summary: %s", metrics)
    return metrics


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_env(cfg: DotDict) -> dict:
    """Environment for the bfcl subprocess."""
    env = os.environ.copy()

    # Prepend the current Python interpreter's bin/ directory to PATH so that
    # bfcl's internal subprocess.Popen(["vllm", ...]) finds the same venv's
    # vllm binary regardless of whether the caller activated the venv or ran
    # Python via an absolute path.
    venv_bin = str(Path(sys.executable).parent)
    existing_path = env.get("PATH", "")
    path_parts = existing_path.split(os.pathsep)
    if venv_bin not in path_parts:
        env["PATH"] = venv_bin + os.pathsep + existing_path
        log.info("[BFCL] Prepended venv bin to PATH: %s", venv_bin)

    # Set VLLM_MAX_MODEL_LEN to the model's actual max_position_embeddings (40960)
    # for long-context categories, and to the training max_seq_length (8192) for
    # everything else. 131072 was the previous value — it exceeds the model's rope
    # limit (40960) and forced vLLM to allocate a KV cache it can never use.
    cats = cfg.eval.get("categories", [])
    if "all" in cats or any("long_context" in c for c in cats):
        env["VLLM_MAX_MODEL_LEN"] = "32768"
    else:
        env["VLLM_MAX_MODEL_LEN"] = "8192"

    if cfg.eval.backend == "openai":
        env["OPENAI_API_KEY"] = cfg.eval.api_key
        env["OPENAI_BASE_URL"] = cfg.eval.api_base
    return env


def _build_generate_cmd(cfg: DotDict, results_dir: Path) -> list[str]:
    """Build the `bfcl generate` invocation."""
    cmd = [
        "bfcl", "generate",
        "--model", cfg.eval.bfcl_model_name,
        "--test-category", ",".join(cfg.eval.categories),
        "--result-dir", str(results_dir),
        "--temperature", str(cfg.eval.temperature),
        "--num-threads", "32",
        "--allow-overwrite",
    ]
    if cfg.eval.get("local_model_path"):
        # Must be an absolute path — bfcl spawns vLLM as a child subprocess
        # which may have a different cwd, making relative paths silently invalid.
        cmd += ["--local-model-path", str(resolve_path(cfg.eval.local_model_path))]

    if cfg.eval.get("gpu_memory_utilization"):
        cmd += ["--gpu-memory-utilization", str(cfg.eval.gpu_memory_utilization)]

    if cfg.eval.backend == "local":
        # bfcl-eval supports HF models natively via the "OSS" handler family.
        cmd += ["--backend", "vllm"]
        adapter = cfg.eval.get("adapter_path")
        if adapter:
            # Use bfcl's native vLLM LoRA support instead of the custom env-var hack.
            adapter_abs = str(resolve_path(adapter))
            cmd += [
                "--enable-lora",
                "--lora-modules", f'{cfg.eval.bfcl_model_name}="{adapter_abs}"',
            ]
            lora_rank = cfg.eval.get("lora_rank")
            if lora_rank:
                cmd += ["--max-lora-rank", str(lora_rank)]
    elif cfg.eval.backend == "openai":
        cmd += ["--backend", "openai"]
    else:
        raise ValueError(f"Unknown backend: {cfg.eval.backend}")
    return cmd


def _build_evaluate_cmd(cfg: DotDict, results_dir: Path, metrics_dir: Path) -> list[str]:
    return [
        "bfcl", "evaluate",
        "--model", cfg.eval.bfcl_model_name,
        "--test-category", ",".join(cfg.eval.categories),
        "--result-dir", str(results_dir),
        "--score-dir", str(metrics_dir),
    ]


def _run(cmd: list[str], env: dict) -> None:
    """Run a subprocess and stream its output. Raise on non-zero exit."""
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")


# def _collect_metrics(metrics_dir: Path, categories: list[str]) -> dict:
#     """Aggregate per-category score files into a single summary dict.

#     The bfcl-eval CLI writes one score file per category. We average the
#     accuracy fields and emit a flat dict callers can grep through.
#     """
#     out: dict = {"per_category": {}, "average_accuracy": None}
#     accs: list[float] = []
#     for cat in categories:
#         cat_files = list(metrics_dir.glob(f"*{cat}*score*.json"))
#         if not cat_files:
#             log.warning("No BFCL score file found for category=%s", cat)
#             continue
#         # If BFCL produced more than one, pick the most recent.
#         latest = max(cat_files, key=lambda p: p.stat().st_mtime)
#         data = read_json(latest)
#         acc = _extract_accuracy(data)
#         out["per_category"][cat] = {"file": latest.name, "accuracy": acc}
#         if acc is not None:
#             accs.append(acc)
#     if accs:
#         out["average_accuracy"] = sum(accs) / len(accs)
#     return out

def _collect_metrics(metrics_dir: Path, categories: list[str]) -> dict:
    """Aggregate per-category score values from BFCL V4 CSV sheets into a summary dict."""
    import csv

    out: dict = {"per_category": {}, "average_accuracy": None}
    accs: list[float] = []

    # Load all csv data into a flat key-value dictionary for easy lookup
    csv_metrics = {}
    for csv_file in metrics_dir.glob("*.csv"):
        try:
            with open(csv_file, mode='r', encoding='utf-8') as f:
                reader = csv.reader(f)
                headers = next(reader, None)
                row = next(reader, None)
                if headers and row:
                    for h, v in zip(headers, row):
                        if h and v:
                            csv_metrics[h.strip()] = v.strip()
        except Exception as e:
            log.warning("Could not parse csv %s: %s", csv_file.name, e)

    # Explicit map matching BFCL V4 sub-category sheet headers
    header_candidates = {
        "simple_python": ["Python Simple AST", "Non-Live Simple AST", "Simple AST"],
        "parallel": ["Non-Live Parallel AST", "Parallel AST", "Python Parallel AST"],
        "multiple": ["Non-Live Multiple AST", "Multiple AST", "Python Multiple AST"],
        "parallel_multiple": ["Non-Live Parallel Multiple AST", "Parallel Multiple AST", "Python Parallel Multiple AST"],
        "irrelevance": ["Irrelevance Detection"],
        "live_relevance": ["Relevance Detection", "Live Relevance Detection"],
        "live_simple": ["Live Simple AST", "Python Simple AST"],
        "live_multiple": ["Live Multiple AST", "Python Multiple AST"],
        "multi_turn_base": ["Multi Turn Base", "Base"],
        "multi_turn_miss_func": ["Multi Turn Miss Func", "Miss Func"],
        "multi_turn_miss_param": ["Multi Turn Miss Param", "Miss Param"],
        "multi_turn_long_context": ["Multi Turn Long Context", "Long Context"],
        "web_search": ["Web Search Acc", "Web Search Base", "Web Search Summary"],
        "memory": ["Memory Acc", "Memory KV", "Memory Vector Summary"]
    }

    for cat in categories:
        val_str = None
        
        # 1. Try explicit candidate headers first
        candidates = header_candidates.get(cat, [])
        for cand in candidates:
            if cand in csv_metrics:
                val_str = csv_metrics[cand]
                break
        
        # 2. Fallback: Loose string matching for dynamic category names
        if not val_str:
            for h, v in csv_metrics.items():
                clean_h = h.lower().replace("-", " ").replace("_", " ")
                clean_cat = cat.lower().replace("-", " ").replace("_", " ")
                if clean_cat in clean_h or clean_h in clean_cat:
                    val_str = v
                    break

        if val_str and val_str != "N/A":
            try:
                # Clean up percentage tokens if present
                is_percent = "%" in val_str
                clean_val = val_str.replace("%", "").strip()
                acc = float(clean_val) / 100.0 if is_percent else float(clean_val)
                
                out["per_category"][cat] = {"file": "BFCL_V4_CSVs", "accuracy": acc}
                accs.append(acc)
            except ValueError:
                log.warning("Could not convert value '%s' to float for category %s", val_str, cat)
        else:
            log.warning("No BFCL score found in CSVs for category=%s", cat)

    if accs:
        out["average_accuracy"] = sum(accs) / len(accs)
        
    return out


def _extract_accuracy(data: dict) -> float | None:
    """BFCL puts the accuracy under several possible keys depending on version."""
    for key in ("accuracy", "total_accuracy", "score", "overall_accuracy"):
        if key in data and isinstance(data[key], (int, float)):
            return float(data[key])
    return None
