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
# vLLM lives in the parent project venv used for prior BFCL runs.
VENV_PY = Path("/home/team-a/Desktop/ToolCallLM_finetune/.venv/bin/python")
PREVIOUS_MT_METRICS = REPO / "outputs/bfcl_metrics_blended_exp2_multiturn"


def run(cmd: list[str], env: dict | None = None) -> int:
    print("\n$", " ".join(cmd), flush=True)
    merged = os.environ.copy()
    parent_bin = str(VENV_PY.parent)
    merged["PATH"] = parent_bin + os.pathsep + merged.get("PATH", "")
    if env:
        merged.update(env)
    return subprocess.run(cmd, cwd=REPO, env=merged, check=False).returncode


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


def eval_with_config(config_rel: str, report_path: Path) -> int:
    sys.path.insert(0, str(REPO / "src"))
    from toolcall_lm.utils.config import load_config, resolve_path

    rc = run([str(VENV_PY), "scripts/eval_bfcl.py", "--config", config_rel])
    if rc:
        return rc
    cfg_obj = load_config(str(REPO / config_rel))
    metrics_dir = resolve_path(cfg_obj.paths.output_dir) / cfg_obj.eval.metrics_subdir
    report = analyze_scores(metrics_dir)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def step1_fc_handler_eval() -> None:
    print("\n=== STEP 1: Blended checkpoint with Qwen3-8B-FC handler ===")
    rc = eval_with_config(
        "configs/eval_blended_exp2_fc_handler.yaml",
        REPO / "outputs/bfcl_validation_fc_handler_report.json",
    )
    if rc:
        sys.exit(rc)


def step2_train_bfcl() -> None:
    print("\n=== STEP 2: Short BFCL-format fine-tune ===")
    rc = run([str(VENV_PY), "scripts/train.py", "--config", "configs/train_bfcl_validation.yaml"])
    if rc:
        sys.exit(rc)


def step3_post_train_eval() -> None:
    print("\n=== STEP 3: Post-train BFCL eval (Qwen3-8B handler) ===")
    rc = eval_with_config(
        "configs/eval_bfcl_format_validation.yaml",
        REPO / "outputs/bfcl_validation_post_train_report.json",
    )
    if rc:
        sys.exit(rc)


def compare_reports() -> None:
    print("\n=== COMPARISON ===")
    prev = analyze_scores(PREVIOUS_MT_METRICS)
    fc = json.loads((REPO / "outputs/bfcl_validation_fc_handler_report.json").read_text(encoding="utf-8")) \
        if (REPO / "outputs/bfcl_validation_fc_handler_report.json").exists() else {}
    post = json.loads((REPO / "outputs/bfcl_validation_post_train_report.json").read_text(encoding="utf-8")) \
        if (REPO / "outputs/bfcl_validation_post_train_report.json").exists() else {}

    table = []
    for cat in ["multi_turn_base", "multi_turn_miss_func"]:
        prev_row = prev.get(cat, {})
        fc_row = fc.get(cat, {})
        post_row = post.get(cat, {})
        table.append({
            "category": cat,
            "previous_qwen3_handler": prev_row,
            "fc_handler_same_checkpoint": fc_row,
            "fc_handler_accuracy_delta_vs_previous": (fc_row.get("accuracy", 0) - prev_row.get("accuracy", 0)) if prev_row and fc_row else None,
            "after_bfcl_format_train": post_row,
            "post_train_accuracy_delta_vs_previous": (post_row.get("accuracy", 0) - prev_row.get("accuracy", 0)) if prev_row and post_row else None,
        })

    out = REPO / "outputs/bfcl_validation_comparison.json"
    out.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(json.dumps(table, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["fc_eval", "train", "post_eval", "compare", "all"], default="all")
    args = parser.parse_args()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))

    if args.step in ("fc_eval", "all"):
        step1_fc_handler_eval()
    if args.step in ("train", "all"):
        step2_train_bfcl()
    if args.step in ("post_eval", "all"):
        step3_post_train_eval()
    if args.step in ("compare", "all"):
        compare_reports()


if __name__ == "__main__":
    main()
