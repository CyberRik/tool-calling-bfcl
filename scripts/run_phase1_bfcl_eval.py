"""BFCL checkpoint evaluation for Phase 1 experiments.

Enumerates saved checkpoints in a training run directory, runs BFCL on each
one that has not yet been evaluated, and prints a comparison table.

IMPORTANT: checkpoint selection is driven by BFCL accuracy, NOT eval_loss.
eval_loss is logged as a training diagnostic only.

Usage
-----
    # Evaluate all checkpoints in the Phase 1 run
    python scripts/run_phase1_bfcl_eval.py \\
        --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1

    # Evaluate a specific checkpoint
    python scripts/run_phase1_bfcl_eval.py \\
        --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1 \\
        --checkpoint checkpoint-500

    # Print table from already-evaluated results (no new inference)
    python scripts/run_phase1_bfcl_eval.py \\
        --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1 \\
        --table-only

Windows PowerShell
------------------
    .\\venv\\Scripts\\python.exe scripts\\run_phase1_bfcl_eval.py \\
        --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from toolcall_lm.utils.config import apply_env_overrides, load_config
from toolcall_lm.utils.io import write_json_atomic

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# The BFCL categories we care about for Phase 1.
# These directly correspond to the failure modes identified at baseline:
#   multi_turn_base       34%  (general continuation)
#   multi_turn_miss_func  38%  (missing-function handling)
#   multi_turn_miss_param 24%  (parameter persistence — worst)
#   multi_turn_long_ctx   25%  (long-context degradation — worst)
PHASE1_CATEGORIES = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]

# Baseline scores for direct comparison in the printed table.
BASELINE = {
    "multi_turn_base": 0.34,
    "multi_turn_miss_func": 0.38,
    "multi_turn_miss_param": 0.24,
    "multi_turn_long_context": 0.25,
}

DEFAULT_EVAL_CONFIG = "configs/eval_bfcl.yaml"
DEFAULT_OUTPUT_BASE = Path("outputs/phase1_bfcl")


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def _discover_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """Return (step, path) for all checkpoint-* dirs + final/, sorted by step."""
    checkpoints: list[tuple[int, Path]] = []
    for child in sorted(run_dir.iterdir()):
        if child.is_dir():
            m = re.match(r"checkpoint-(\d+)$", child.name)
            if m:
                checkpoints.append((int(m.group(1)), child))
    # Include 'final/' as the last checkpoint (step = max + 1 or 999999)
    final = run_dir / "final"
    if final.is_dir():
        max_step = max((s for s, _ in checkpoints), default=0)
        checkpoints.append((max_step + 1, final))
    return checkpoints


# ---------------------------------------------------------------------------
# BFCL execution per checkpoint
# ---------------------------------------------------------------------------

def _bfcl_result_dir(output_base: Path, checkpoint_name: str) -> Path:
    return output_base / checkpoint_name / "results"


def _bfcl_metrics_dir(output_base: Path, checkpoint_name: str) -> Path:
    return output_base / checkpoint_name / "metrics"


def _summary_path(output_base: Path, checkpoint_name: str) -> Path:
    return output_base / checkpoint_name / "bfcl_summary.json"


def _already_evaluated(output_base: Path, checkpoint_name: str) -> bool:
    return _summary_path(output_base, checkpoint_name).exists()


def _run_bfcl_for_checkpoint(
    checkpoint_path: Path,
    eval_cfg_path: str,
    output_base: Path,
    checkpoint_name: str,
) -> dict:
    """Run BFCL generate + evaluate for one checkpoint, return summary dict."""
    result_dir = _bfcl_result_dir(output_base, checkpoint_name)
    metrics_dir = _bfcl_metrics_dir(output_base, checkpoint_name)
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    cfg = apply_env_overrides(load_config(eval_cfg_path))
    bfcl_model_name = cfg.eval.bfcl_model_name
    categories_str = ",".join(PHASE1_CATEGORIES)

    # Generate
    gen_cmd = [
        sys.executable, "-m", "bfcl", "generate",
        "--model", bfcl_model_name,
        "--test-category", categories_str,
        "--result-dir", str(result_dir),
        "--temperature", "0",
        "--local-model-path", str(checkpoint_path),
        "--backend", "vllm",
    ]
    if cfg.eval.get("gpu_memory_utilization"):
        gen_cmd += ["--gpu-memory-utilization", str(cfg.eval.gpu_memory_utilization)]
    if cfg.eval.get("max_tokens"):
        gen_cmd += ["--max-tokens", str(cfg.eval.max_tokens)]

    log.info("Running BFCL generate for %s ...", checkpoint_name)
    log.info("  cmd: %s", " ".join(gen_cmd))
    proc = subprocess.run(gen_cmd, check=False)
    if proc.returncode != 0:
        log.error("BFCL generate failed for %s (exit %d)", checkpoint_name, proc.returncode)
        return {"error": f"generate exit {proc.returncode}"}

    # Evaluate
    eval_cmd = [
        sys.executable, "-m", "bfcl", "evaluate",
        "--model", bfcl_model_name,
        "--test-category", categories_str,
        "--result-dir", str(result_dir),
        "--score-dir", str(metrics_dir),
    ]
    log.info("Running BFCL evaluate for %s ...", checkpoint_name)
    proc = subprocess.run(eval_cmd, check=False)
    if proc.returncode != 0:
        log.error("BFCL evaluate failed for %s (exit %d)", checkpoint_name, proc.returncode)
        return {"error": f"evaluate exit {proc.returncode}"}

    # Collect scores
    summary = _collect_scores(metrics_dir)
    write_json_atomic(_summary_path(output_base, checkpoint_name), summary)
    log.info("Saved BFCL summary for %s: %s", checkpoint_name, summary)
    return summary


def _collect_scores(metrics_dir: Path) -> dict:
    """Parse BFCL score files from metrics_dir into a flat dict."""
    import csv

    csv_metrics: dict[str, str] = {}
    for csv_file in metrics_dir.glob("*.csv"):
        try:
            with open(csv_file, encoding="utf-8") as f:
                reader = csv.reader(f)
                headers = next(reader, None)
                row = next(reader, None)
                if headers and row:
                    for h, v in zip(headers, row):
                        if h and v:
                            csv_metrics[h.strip()] = v.strip()
        except Exception as exc:
            log.warning("Could not parse %s: %s", csv_file, exc)

    header_map = {
        "multi_turn_base": ["Multi Turn Base", "Base"],
        "multi_turn_miss_func": ["Multi Turn Miss Func", "Miss Func"],
        "multi_turn_miss_param": ["Multi Turn Miss Param", "Miss Param"],
        "multi_turn_long_context": ["Multi Turn Long Context", "Long Context"],
    }

    out: dict = {"per_category": {}}
    accs: list[float] = []
    for cat, candidates in header_map.items():
        val_str = None
        for cand in candidates:
            if cand in csv_metrics:
                val_str = csv_metrics[cand]
                break
        if val_str and val_str != "N/A":
            try:
                clean = val_str.replace("%", "").strip()
                acc = float(clean) / 100.0 if "%" in val_str else float(clean)
                out["per_category"][cat] = acc
                accs.append(acc)
            except ValueError:
                pass
    out["average_accuracy"] = sum(accs) / len(accs) if accs else None
    return out


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def _print_table(results: list[tuple[str, int, dict]]) -> None:
    """Print a comparison table: checkpoint × BFCL category, with baseline row."""
    cats = PHASE1_CATEGORIES
    col_w = 14
    name_w = 32

    def _acc(d: dict, cat: str) -> str:
        v = d.get("per_category", {}).get(cat)
        if v is None:
            return "  —   "
        return f"{v*100:5.1f}%"

    def _delta(d: dict, cat: str) -> str:
        v = d.get("per_category", {}).get(cat)
        b = BASELINE.get(cat)
        if v is None or b is None:
            return "      "
        delta = (v - b) * 100
        sign = "+" if delta >= 0 else ""
        return f"({sign}{delta:.1f})"

    header = f"{'Checkpoint':<{name_w}}" + "".join(f"{'  '+c[:12]:<{col_w}}" for c in cats) + f"{'  Avg':>8}"
    print()
    print("=" * (name_w + col_w * len(cats) + 10))
    print("PHASE 1 BFCL CHECKPOINT COMPARISON")
    print("Deltas relative to baseline (base=34%, miss_func=38%, miss_param=24%, long_ctx=25%)")
    print("=" * (name_w + col_w * len(cats) + 10))
    print(header)
    print("-" * len(header))

    # Baseline row
    base_row = f"{'[baseline Qwen3-8B]':<{name_w}}"
    for cat in cats:
        b = BASELINE.get(cat)
        base_row += f"  {b*100:5.1f}%       "[: col_w]
    avg_b = sum(BASELINE.values()) / len(BASELINE)
    base_row += f"  {avg_b*100:5.1f}%"
    print(base_row)
    print()

    for name, step, summary in sorted(results, key=lambda t: t[1]):
        if "error" in summary:
            row = f"{name:<{name_w}}  ERROR: {summary['error']}"
        else:
            row = f"{name:<{name_w}}"
            for cat in cats:
                acc = _acc(summary, cat)
                delta = _delta(summary, cat)
                row += f"  {acc}{delta}"[: col_w]
            avg = summary.get("average_accuracy")
            row += f"  {avg*100:5.1f}%" if avg is not None else "      —"
        print(row)

    print("=" * (name_w + col_w * len(cats) + 10))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    run_dir: Path,
    checkpoint_filter: str | None,
    eval_cfg_path: str,
    output_base: Path,
    table_only: bool,
) -> None:
    if not run_dir.exists():
        log.error("Run directory not found: %s", run_dir)
        sys.exit(1)

    checkpoints = _discover_checkpoints(run_dir)
    if not checkpoints:
        log.error("No checkpoint-* or final/ directories found in %s", run_dir)
        sys.exit(1)

    log.info("Found %d checkpoints in %s", len(checkpoints), run_dir)
    for step, path in checkpoints:
        log.info("  step=%-6d  %s", step, path)

    if checkpoint_filter:
        checkpoints = [(s, p) for s, p in checkpoints if p.name == checkpoint_filter]
        if not checkpoints:
            log.error("Checkpoint '%s' not found in %s", checkpoint_filter, run_dir)
            sys.exit(1)

    results: list[tuple[str, int, dict]] = []

    for step, ckpt_path in checkpoints:
        name = ckpt_path.name
        if _already_evaluated(output_base, name):
            log.info("Already evaluated: %s — loading cached summary", name)
            with open(_summary_path(output_base, name), encoding="utf-8") as f:
                summary = json.load(f)
            results.append((name, step, summary))
        elif table_only:
            log.info("No cached results for %s (skipping in --table-only mode)", name)
        else:
            summary = _run_bfcl_for_checkpoint(ckpt_path, eval_cfg_path, output_base, name)
            results.append((name, step, summary))

    if results:
        _print_table(results)
    else:
        log.warning("No evaluated checkpoints to display.")
        log.warning("Remove --table-only or run without it to trigger evaluation.")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="BFCL checkpoint evaluation for Phase 1 experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing checkpoint-* subdirectories "
             "(e.g. outputs/checkpoints/phase1_xlam_toolace_tier1).",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        metavar="NAME",
        help="Evaluate only this checkpoint name (e.g. checkpoint-500). "
             "Default: evaluate all.",
    )
    p.add_argument(
        "--config",
        type=str,
        default=DEFAULT_EVAL_CONFIG,
        help=f"BFCL eval config (default: {DEFAULT_EVAL_CONFIG})",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_BASE,
        help=f"Where to save per-checkpoint BFCL summaries (default: {DEFAULT_OUTPUT_BASE})",
    )
    p.add_argument(
        "--table-only",
        action="store_true",
        help="Only print the comparison table from cached results; no new BFCL inference.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    run(
        run_dir=args.run_dir,
        checkpoint_filter=args.checkpoint,
        eval_cfg_path=args.config,
        output_base=args.output_dir,
        table_only=args.table_only,
    )


if __name__ == "__main__":
    main()
