#!/usr/bin/env bash
# =============================================================================
# run_fp8_pipeline.sh — overnight FP8 pipeline: train -> merge -> BFCL eval
# =============================================================================
# Chains the three stages with fail-fast semantics so a failed/NaN training run
# never proceeds to merge or eval. Safe to start over SSH and detach (see below).
#
#   1. accelerate launch (FP8/TE) scripts/train.py -c configs/train_fp8.yaml
#        -> LoRA adapter at  outputs/checkpoints/fp8_exp3_v1/final
#   2. merge_adapter.py  base(exp2) + FP8 LoRA  -> outputs/merged_fp8_exp3_v1
#   3. eval_bfcl.py -c configs/eval_fp8_exp3_bfcl.yaml  (W&B online)
#
# Detached launch (survives SSH disconnect):
#   nohup bash scripts/run_fp8_pipeline.sh > outputs/logs/fp8_pipeline_overnight.log 2>&1 &
#   # then: tail -f outputs/logs/fp8_pipeline_overnight.log
# or run it inside tmux/screen.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${REPO_ROOT}/../.venv"
cd "${REPO_ROOT}"

# ---- Paths / names (single source of truth) --------------------------------
BASE_MODEL="outputs/merged_qwen3_blended_exp2_1"          # exp2 base the LoRA sits on
FP8_ADAPTER="outputs/checkpoints/fp8_exp3_v1/final"       # produced by stage 1
MERGED_OUT="outputs/merged_fp8_exp3_v1"                   # produced by stage 2
TRAIN_CONFIG="configs/train_fp8.yaml"
ACCEL_CONFIG="configs/accelerate_fp8_te.yaml"
EVAL_CONFIG="configs/eval_fp8_exp3_bfcl.yaml"

# ---- Transformer Engine shared libs (needed by train + vLLM eval) ----------
PY_PKGS="${VENV}/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${PY_PKGS}/nvidia/cudnn/lib:${PY_PKGS}/nvidia/nccl/lib:${PY_PKGS}/torch/lib:${LD_LIBRARY_PATH:-}"

# ---- W&B (eval logs to project toolcall_lm, run eval_bfcl_metrics_fp8_exp3_v1)
export WANDB_MODE="${WANDB_MODE:-online}"
if [[ "${WANDB_MODE}" != "disabled" && -z "${WANDB_API_KEY:-}" ]]; then
    echo "[pipeline] WARNING: WANDB_MODE=${WANDB_MODE} but WANDB_API_KEY is unset."
    echo "[pipeline]          Export WANDB_API_KEY before launching, or set WANDB_MODE=offline."
fi

echo "[pipeline] $(date)  repo=${REPO_ROOT}  venv=${VENV}"

# ===========================================================================
# Stage 1 — FP8 training (accelerate + Transformer Engine)
# ===========================================================================
echo "[pipeline] === STAGE 1/3: FP8 training ==="
"${VENV}/bin/accelerate" launch \
    --config_file "${ACCEL_CONFIG}" \
    scripts/train.py \
    --config "${TRAIN_CONFIG}" \
    --resume none

if [[ ! -d "${FP8_ADAPTER}" ]]; then
    echo "[pipeline] ERROR: expected adapter ${FP8_ADAPTER} not found after training." >&2
    exit 1
fi

# ===========================================================================
# Stage 2 — merge FP8 LoRA into the exp2 base
# ===========================================================================
echo "[pipeline] === STAGE 2/3: merge adapter -> ${MERGED_OUT} ==="
"${VENV}/bin/python" scripts/merge_adapter.py \
    "${BASE_MODEL}" \
    "${FP8_ADAPTER}" \
    "${MERGED_OUT}"

# ===========================================================================
# Stage 3 — BFCL eval on the merged FP8 model (W&B enabled)
# ===========================================================================
echo "[pipeline] === STAGE 3/3: BFCL eval ==="
"${VENV}/bin/python" scripts/eval_bfcl.py --config "${EVAL_CONFIG}"

echo "[pipeline] $(date)  ALL STAGES COMPLETE."
echo "[pipeline]   merged model : ${MERGED_OUT}"
echo "[pipeline]   bfcl metrics : outputs/bfcl_metrics_fp8_exp3_v1"
echo "[pipeline]   bfcl results : outputs/bfcl_results_fp8_exp3_v1"
