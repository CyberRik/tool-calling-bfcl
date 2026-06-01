"""Minimal validation: FC-mode eval + short BFCL-format fine-tune.

Two experiments produce a comparison table:

  Exp 1 (free): Blended checkpoint with Qwen3-8B-FC handler (parses <tool_call>).
                Isolates format mismatch from genuine capability.

  Exp 2 (~30min): 500-sample BFCL-format fine-tune from blended base, 1 epoch.
                  Tests whether format-aligned training data improves multi-turn.

Usage:
    cd <repo root>
    .venv/bin/python scripts/quick_format_test.py
"""

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
import sys
from pathlib import Path

logging.basicConfig(format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)

_REPO   = Path(__file__).resolve().parent.parent
VENV    = str(_REPO.parent / ".venv")
BFCL   = f"{VENV}/bin/bfcl"          # binary, not python -m bfcl
VENV_PY = f"{VENV}/bin/python"

# Ensure vllm and other venv tools are on PATH for all subprocesses
_orig_path = os.environ.get("PATH", "")
if f"{VENV}/bin" not in _orig_path:
    os.environ["PATH"] = f"{VENV}/bin:{_orig_path}"

BLENDED_MODEL = str(_REPO / "outputs" / "merged_qwen3_blended_exp2")
TRAIN_BFCL    = str(_REPO / "data" / "train" / "processed" / "train_bfcl.jsonl")
EVAL_CATS     = ["multi_turn_base", "multi_turn_miss_func"]
SAMPLE_N      = 500
GPU_MEM       = 0.70


# ---------------------------------------------------------------------------
def _run(cmd: list[str], timeout=7200, extra_env: dict | None = None) -> int:
    e = {**os.environ, **(extra_env or {})}
    return subprocess.run(cmd, cwd=_REPO, env=e, timeout=timeout).returncode


def _bfcl_scores(met_dir: Path) -> dict:
    out = {}
    for cat in EVAL_CATS:
        hits = list(met_dir.glob(f"**/*{cat}*score*.json"))
        if not hits:
            continue
        lines = [l for l in open(max(hits, key=lambda p: p.stat().st_mtime)) if l.strip()]
        if lines:
            out[cat] = json.loads(lines[0]).get("accuracy")
    return out


def _failure_rates(met_dir: Path) -> dict:
    t = {"total": 0, "empty_turn": 0, "force_term": 0, "correct": 0}
    for sf in met_dir.glob("**/*score*.json"):
        for line in (l for l in open(sf) if l.strip()):
            try:
                r = json.loads(line)
                t["total"] += 1
                if r.get("valid"):
                    t["correct"] += 1
                else:
                    et = r.get("error", {}).get("error_type", "")
                    if "empty_turn" in et:
                        t["empty_turn"] += 1
                    elif "force_terminated" in et:
                        t["force_term"] += 1
            except Exception:
                pass
    return t


# ---------------------------------------------------------------------------
# Experiment 1: FC-mode evaluation (no training)
# ---------------------------------------------------------------------------
def run_fc_eval() -> dict:
    log.info("=" * 60)
    log.info("EXP 1: FC-mode eval  (no training, format-mismatch test)")
    log.info("=" * 60)
    cats = ",".join(EVAL_CATS)
    res = _REPO / "outputs" / "bfcl_results_fc_mode_test"
    met = _REPO / "outputs" / "bfcl_metrics_fc_mode_test"
    res.mkdir(parents=True, exist_ok=True)
    met.mkdir(parents=True, exist_ok=True)

    rc = _run([BFCL, "generate",
               "--model", "Qwen/Qwen3-8B-FC",
               "--test-category", cats,
               "--result-dir", str(res),
               "--temperature", "0",
               "--local-model-path", BLENDED_MODEL,
               "--gpu-memory-utilization", str(GPU_MEM),
               "--backend", "vllm"])
    if rc != 0:
        log.error("FC generate failed (rc=%d)", rc)
        return {}

    _run([BFCL, "evaluate",
          "--model", "Qwen/Qwen3-8B-FC",
          "--test-category", cats,
          "--result-dir", str(res),
          "--score-dir", str(met)])

    scores = _bfcl_scores(met)
    rates  = _failure_rates(met)
    log.info("FC scores: %s  |  parse stats: %s", scores, rates)
    return {"scores": scores, "rates": rates}


# ---------------------------------------------------------------------------
# Experiment 2: Short BFCL-format fine-tune
# ---------------------------------------------------------------------------
def run_bfcl_finetune() -> dict:
    log.info("=" * 60)
    log.info("EXP 2: BFCL-format fine-tune (%d samples, 1 epoch)", SAMPLE_N)
    log.info("=" * 60)

    # ---- 2a: Mini dataset ----
    mini_dir = _REPO / "data" / "train" / "processed" / "bfcl_test"
    mini_dir.mkdir(parents=True, exist_ok=True)
    mini_file = mini_dir / "train.jsonl"
    with open(TRAIN_BFCL, encoding="utf-8") as f:
        rows = [l for l in f if l.strip()]
    sample = random.Random(99).sample(rows, min(SAMPLE_N, len(rows)))
    with open(mini_file, "w", encoding="utf-8") as f:
        f.writelines(sample)
    log.info("Mini dataset: %d rows -> %s", len(sample), mini_file)

    # ---- 2b: Training config ----
    # Override BASE_MODEL env var -> blended merged model (vocab_size=151680)
    # so resize_model_embeddings is a no-op (151680 -> 151680).
    cfg_path = _REPO / "configs" / "train_bfcl_test.yaml"
    cfg_path.write_text(f"""\
# Short BFCL-format fine-tune ({SAMPLE_N} samples, 1 epoch)
# BASE_MODEL env var is overridden to blended model in the subprocess call.
extends: train_lora.yaml

run_name: bfcl_format_test
output_subdir: bfcl_format_test

paths:
  train_processed: data/train/processed/bfcl_test   # contains train.jsonl

data:
  val_fraction: 0.0
  schema_jitter_probability: 0.0
  schema_dropout_prob: 0.0

train:
  num_train_epochs: 1
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 5.0e-5
  warmup_ratio: 0.05
  logging_steps: 10
  eval_strategy: "no"
  save_strategy: epoch
  save_total_limit: 1
  load_best_model_at_end: false
  report_to: ["none"]

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  task_type: CAUSAL_LM
""", encoding="utf-8")
    log.info("Training config: %s", cfg_path)

    # Clean up any previous failed attempt's checkpoint dir
    ckpt_root = _REPO / "outputs" / "checkpoints" / "bfcl_format_test"
    if ckpt_root.exists():
        import shutil
        shutil.rmtree(ckpt_root)
        log.info("Cleaned up old checkpoint dir: %s", ckpt_root)

    # ---- 2c: Train (override BASE_MODEL -> blended, not qwen3 base) ----
    # The blended model has vocab_size=151680, matching the fine-tuned tokenizer,
    # so resize_model_embeddings is a no-op instead of shrinking 151936->151680.
    rc = _run(
        [VENV_PY, "scripts/train.py", "--config", "configs/train_bfcl_test.yaml"],
        timeout=3600,
        extra_env={"BASE_MODEL": BLENDED_MODEL},
    )
    if rc != 0:
        log.error("Training failed (rc=%d)", rc)
        return {}

    # ---- 2d: Locate adapter ----
    adapter = ckpt_root / "final"
    if not adapter.exists():
        candidates = sorted(ckpt_root.glob("checkpoint-*"))
        adapter = candidates[-1] if candidates else None
    if not adapter or not adapter.exists():
        log.error("No adapter found under %s", ckpt_root)
        return {}
    log.info("Adapter: %s", adapter)

    # ---- 2e: Merge (base=blended, so resize to 151680 is no-op) ----
    merged = _REPO / "outputs" / "merged_bfcl_format_test"
    if not merged.exists():
        log.info("Merging adapter...")
        rc = _run([VENV_PY, "scripts/merge_adapter.py",
                   BLENDED_MODEL, str(adapter), str(merged)], timeout=600)
        if rc != 0:
            log.error("Merge failed (rc=%d)", rc)
            return {}
    log.info("Merged model: %s", merged)

    # ---- 2f: BFCL eval on fine-tuned ----
    cats = ",".join(EVAL_CATS)
    res2 = _REPO / "outputs" / "bfcl_results_bfcl_format_test"
    met2 = _REPO / "outputs" / "bfcl_metrics_bfcl_format_test"
    res2.mkdir(parents=True, exist_ok=True)
    met2.mkdir(parents=True, exist_ok=True)

    rc = _run([BFCL, "generate",
               "--model", "Qwen/Qwen3-8B",
               "--test-category", cats,
               "--result-dir", str(res2),
               "--temperature", "0",
               "--local-model-path", str(merged),
               "--gpu-memory-utilization", str(GPU_MEM),
               "--backend", "vllm"])
    if rc != 0:
        log.error("BFCL generate failed for fine-tuned model (rc=%d)", rc)
        return {}

    _run([BFCL, "evaluate",
          "--model", "Qwen/Qwen3-8B",
          "--test-category", cats,
          "--result-dir", str(res2),
          "--score-dir", str(met2)])

    scores2 = _bfcl_scores(met2)
    rates2  = _failure_rates(met2)
    log.info("Fine-tuned scores: %s  |  parse stats: %s", scores2, rates2)
    return {"scores": scores2, "rates": rates2}


# ---------------------------------------------------------------------------
def _table(label: str, d: dict) -> str:
    if not d:
        return f"{label}: FAILED"
    s = d.get("scores", {})
    r = d.get("rates", {})
    n = max(r.get("total", 1), 1)
    acc = {cat: f"{(s.get(cat) or 0)*100:.1f}%" for cat in EVAL_CATS}
    pcts = (f"correct={r.get('correct',0)/n*100:.0f}%  "
            f"empty={r.get('empty_turn',0)/n*100:.0f}%  "
            f"force_term={r.get('force_term',0)/n*100:.0f}%  (n={n})")
    return f"{label}: {acc}  |  {pcts}"


if __name__ == "__main__":
    BASELINE = {"multi_turn_base": 0.005, "multi_turn_miss_func": 0.020}

    fc = run_fc_eval()
    ft = run_bfcl_finetune()

    log.info("")
    log.info("=" * 70)
    log.info("FINAL COMPARISON")
    log.info("=" * 70)
    log.info("Baseline (Qwen3-8B prompt, old run):  %s",
             {c: f"{v*100:.1f}%" for c, v in BASELINE.items()})
    log.info(_table("FC mode  (no training)", fc))
    log.info(_table("BFCL-FT  (1 ep, 500 samples)", ft))
    log.info("=" * 70)
    log.info("  FC >> Baseline -> format mismatch was the main cause")
    log.info("  FT >> Baseline -> format training data fixes the issue")
    log.info("  force_term drops -> completion signals working")
