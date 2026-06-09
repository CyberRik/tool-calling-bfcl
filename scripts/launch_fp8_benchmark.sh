#!/usr/bin/env bash
# launch_fp8_benchmark.sh — FP8 benchmark launcher for DGX Spark GB10
#
# Usage:
#   bash scripts/launch_fp8_benchmark.sh sanity      # 10 steps, import + shape check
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
from transformer_engine.common.recipe import DelayedScaling, Format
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
    echo "[fp8_launch] Running SANITY (10 steps)..."
    CONFIG="configs/train_fp8_sanity.yaml"
elif [[ "${MODE}" == "benchmark" ]]; then
    echo "[fp8_launch] Running BENCHMARK (100 steps)..."
    CONFIG="configs/train_fp8.yaml"
else
    echo "ERROR: unknown mode '${MODE}'. Use: sanity | benchmark" >&2
    exit 1
fi

echo "[fp8_launch] Config: ${CONFIG}"
echo "[fp8_launch] Log: ${LOG_FILE}"
echo "[fp8_launch] ---"

"${VENV}/bin/python" "${REPO_ROOT}/scripts/train.py" \
    --config "${CONFIG}" \
    --resume none \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "[fp8_launch] Done. Log saved to: ${LOG_FILE}"
echo "[fp8_launch] Key metrics:"
grep -E "step=|tokens/sec|loss=" "${LOG_FILE}" | tail -20 || true
