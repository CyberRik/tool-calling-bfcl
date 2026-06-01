#!/usr/bin/env python3
"""Remote BFCL format validation experiment runner."""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path("/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM")
VENV_PY = REPO / ".venv" / "bin" / "python"
BASE_MODEL = "/home/team-a/Desktop/qwen3"
BLENDED_MERGED = REPO / "outputs/merged_qwen3_blended_exp2"
BLENDED_ADAPTER = REPO / "outputs/checkpoints/blended_exp2/final"


def run(cmd: list[str], env: dict | None = None, cwd: Path | None = None) -> int:
    print("\n$", " ".join(cmd), flush=True)
    merged = os.environ.copy()
    merged["PATH"] = str(REPO / ".venv" / "bin") + os.pathsep + merged.get("PATH", "")
    if env:
        merged.update(env)
    return subprocess.run(cmd, cwd=cwd or REPO, env=merged, check=False).returncode


def analyze_scores(metrics_dir: Path) -> dict:
    out: dict[str, dict] = {}
    for path in sorted(metrics_dir.rglob("*multi_turn*_score.json")):
        ctr: collections.Counter[str] = collections.Counter()
        total = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "accuracy" in row and "id" not in row:
                    continue
                total += 1
                if row.get("valid") is True:
                    ctr["ok"] += 1
                    continue
                err = row.get("error") or {}
                et = err.get("error_type") if isinstance(err, dict) else row.get("error_type")
                ctr[str(et or "unknown")] += 1
        cat = path.name.replace("BFCL_v4_", "").replace("_score.json", "")
        ok = ctr.get("ok", 0)
        empty = sum(v for k, v in ctr.items() if "empty_turn_model_response" in k)
        force = sum(v for k, v in ctr.items() if "force_terminated" in k or "max_step" in k.lower())
        out[cat] = {
            "total": total,
            "accuracy": ok / total if total else 0.0,
            "parse_success_rate": ok / total if total else 0.0,
            "empty_turn_model_response_rate": empty / total if total else 0.0,
            "force_terminated_rate": force / total if total else 0.0,
            "top_errors": dict(ctr.most_common(8)),
        }
    return out


def bfcl_eval(
    *,
    bfcl_model_name: str,
    local_model_path: Path,
    adapter_path: Path | None,
    results_subdir: str,
    metrics_subdir: str,
    categories: list[str],
) -> int:
    env = {}
    if adapter_path:
        env["TOOLCALL_LM_ADAPTER"] = str(adapter_path)
    gen = [
        "bfcl", "generate",
        "--model", bfcl_model_name,
        "--test-category", ",".join(categories),
        "--result-dir", str(REPO / "outputs" / results_subdir),
        "--temperature", "0",
        "--local-model-path", str(local_model_path),
        "--backend", "vllm",
        "--gpu-memory-utilization", "0.6",
        "--max-tokens", "512",
    ]
    rc = run(gen, env=env)
    if rc:
        return rc
    ev = [
        "bfcl", "evaluate",
        "--model", bfcl_model_name,
        "--test-category", ",".join(categories),
        "--result-dir", str(REPO / "outputs" / results_subdir),
        "--score-dir", str(REPO / "outputs" / metrics_subdir),
    ]
    return run(ev, env=env)


def step1_fc_handler_eval(categories: list[str]) -> None:
    print("\n=== STEP 1: Blended checkpoint with Qwen3-8B-FC handler ===")
    rc = bfcl_eval(
        bfcl_model_name="Qwen/Qwen3-8B-FC",
        local_model_path=BLENDED_MERGED,
        adapter_path=None,
        results_subdir="bfcl_results_blended_exp2_fc_handler",
        metrics_subdir="bfcl_metrics_blended_exp2_fc_handler",
        categories=categories,
    )
    if rc:
        sys.exit(rc)
    report = analyze_scores(REPO / "outputs" / "bfcl_metrics_blended_exp2_fc_handler")
    out = REPO / "outputs" / "bfcl_validation_fc_handler_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def step2_train_bfcl() -> None:
    print("\n=== STEP 2: Short BFCL-format fine-tune ===")
    cfg = REPO / "configs" / "train_bfcl_validation.yaml"
    if not cfg.exists():
        raise FileNotFoundError(f"Missing config: {cfg}")
    rc = run([str(VENV_PY), "scripts/train.py", "--config", str(cfg.relative_to(REPO))])
    if rc:
        sys.exit(rc)


def step3_post_train_eval(categories: list[str]) -> None:
    print("\n=== STEP 3: Post-train BFCL eval (Qwen3-8B handler) ===")
    adapter = REPO / "outputs/checkpoints/bfcl_format_validation/final"
    rc = bfcl_eval(
        bfcl_model_name="Qwen/Qwen3-8B",
        local_model_path=BASE_MODEL,
        adapter_path=adapter,
        results_subdir="bfcl_results_bfcl_format_validation",
        metrics_subdir="bfcl_metrics_bfcl_format_validation",
        categories=categories,
    )
    if rc:
        sys.exit(rc)
    report = analyze_scores(REPO / "outputs" / "bfcl_metrics_bfcl_format_validation")
    out = REPO / "outputs" / "bfcl_validation_post_train_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def compare_reports() -> None:
    print("\n=== COMPARISON ===")
    prev = analyze_scores(REPO / "outputs/bfcl_metrics_blended_exp2_multiturn")
    fc = {}
    p_fc = REPO / "outputs/bfcl_validation_fc_handler_report.json"
    if p_fc.exists():
        fc = json.loads(p_fc.read_text(encoding="utf-8"))
    post = {}
    p_post = REPO / "outputs/bfcl_validation_post_train_report.json"
    if p_post.exists():
        post = json.loads(p_post.read_text(encoding="utf-8"))

    cats = ["multi_turn_base", "multi_turn_miss_func"]
    table = []
    for cat in cats:
        row = {
            "category": cat,
            "previous_qwen3_handler": prev.get(cat, {}),
            "fc_handler_same_checkpoint": fc.get(cat, {}),
            "after_bfcl_format_train": post.get(cat, {}),
        }
        table.append(row)
    out = REPO / "outputs/bfcl_validation_comparison.json"
    out.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(json.dumps(table, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["fc_eval", "train", "post_eval", "compare", "all"], default="all")
    parser.add_argument("--categories", default="multi_turn_base,multi_turn_miss_func")
    args = parser.parse_args()
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    os.chdir(REPO)
    if args.step in ("fc_eval", "all"):
        step1_fc_handler_eval(categories)
    if args.step in ("train", "all"):
        step2_train_bfcl()
    if args.step in ("post_eval", "all"):
        step3_post_train_eval(categories)
    if args.step in ("compare", "all"):
        compare_reports()


if __name__ == "__main__":
    main()
