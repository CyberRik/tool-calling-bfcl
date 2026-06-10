#!/usr/bin/env bash
# launch_fp8_benchmark.sh — FP8 benchmark launcher for DGX Spark GB10
#
# FP8 is enabled by launching scripts/train.py under `accelerate launch` with
# configs/accelerate_fp8_te.yaml (mixed_precision: fp8, Transformer Engine
# backend). Accelerate's convert_model swaps eligible nn.Linear -> te.Linear so
# the big base GEMMs run in FP8; the plain SFTTrainer is used unchanged. There
# is NO custom FP8 trainer subclass — running scripts/train.py with plain
# `python` would silently run in BF16, which is why this launcher exists.
#
# Usage:
#   bash scripts/launch_fp8_benchmark.sh sanity      # 20-step stability gate
#   bash scripts/launch_fp8_benchmark.sh benchmark   # 100 steps, full metrics capture
#   bash scripts/launch_fp8_benchmark.sh             # defaults to benchmark
#
# Produces: logs/fp8_<mode>_<timestamp>.log

set -euo pipefail

MODE="${1:-benchmark}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${REPO_ROOT}/../.venv"
LOG_DIR="${REPO_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/fp8_${MODE}_${TIMESTAMP}.log"

# ---------------------------------------------------------------------------
# Runtime environment — required for Transformer Engine shared libraries
# ---------------------------------------------------------------------------
PY_PKGS="${VENV}/lib/python3.12/site-packages"
export LD_LIBRARY_PATH=\
"${PY_PKGS}/nvidia/cudnn/lib:"\
"${PY_PKGS}/nvidia/nccl/lib:"\
"${PY_PKGS}/torch/lib:"\
"${LD_LIBRARY_PATH:-}"

# ---------------------------------------------------------------------------
# Verify TE import before touching the GPU
# ---------------------------------------------------------------------------
echo "[fp8_launch] Verifying Transformer Engine import..."
"${VENV}/bin/python" -c "
import transformer_engine.pytorch as te
from transformer_engine.pytorch import fp8_autocast
from transformer_engine.common.recipe import MXFP8BlockScaling, Format
print('TE import OK — version:', te.__version__ if hasattr(te, '__version__') else 'installed')
"
echo "[fp8_launch] TE import OK"

# ---------------------------------------------------------------------------
# GPU availability check (non-blocking — just warns if busy)
# ---------------------------------------------------------------------------
if command -v nvidia-smi &>/dev/null; then
    echo "[fp8_launch] GPU status:"
    nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu \
               --format=csv,noheader,nounits 2>/dev/null || true
fi

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
if [[ "${MODE}" == "sanity" ]]; then
    echo "[fp8_launch] Running SANITY GATE (20 steps)..."
    CONFIG="configs/train_fp8_sanity.yaml"
elif [[ "${MODE}" == "benchmark" ]]; then
    echo "[fp8_launch] Running BENCHMARK (100 steps)..."
    CONFIG="configs/train_fp8.yaml"
else
    echo "ERROR: unknown mode '${MODE}'. Use: sanity | benchmark" >&2
    exit 1
fi

ACCEL_CONFIG="${REPO_ROOT}/configs/accelerate_fp8_te.yaml"
echo "[fp8_launch] Config:          ${CONFIG}"
echo "[fp8_launch] Accelerate (FP8): ${ACCEL_CONFIG}"
echo "[fp8_launch] Log:             ${LOG_FILE}"
echo "[fp8_launch] ---"

# accelerate launch initialises the FP8 AcceleratorState (TE backend); the HF
# Trainer inside scripts/train.py then runs its forward/backward in FP8 with no
# code change. Plain `python scripts/train.py` would NOT be FP8.
"${VENV}/bin/accelerate" launch \
    --config_file "${ACCEL_CONFIG}" \
    "${REPO_ROOT}/scripts/train.py" \
    --config "${CONFIG}" \
    --resume none \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "[fp8_launch] Done. Log saved to: ${LOG_FILE}"
echo "[fp8_launch] Key metrics (loss curve + final throughput):"
grep -E "'loss'|loss=|train_samples_per_second|train_runtime|train_steps_per_second" "${LOG_FILE}" | tail -20 || true
