#!/usr/bin/env bash
# Reproducible launcher for the 72B teacher synthetic-data generators on the
# GB10 / DGX Spark box. Handles the environment gotchas so the generators
# "just work":
#   - activates the vLLM venv (the project .venv has no vLLM)
#   - puts .venv/bin + CUDA on PATH so FlashInfer's JIT finds `ninja`
#   - forces offline HF so it never blocks on a network fetch
#
# Usage:
#   synthetic_data_gen/run_generation.sh <script.py> [args...]
# Example (small eager test):
#   synthetic_data_gen/run_generation.sh \
#     synthetic_data_gen/generate_synthetic_negatives_72b.py \
#     --num-examples 5 --enforce-eager
set -euo pipefail

VENV=/home/team-a/Desktop/ToolCallLM_finetune/.venv
REPO=/home/team-a/Desktop/ToolCallLM_finetune/ToolCallLM

# shellcheck disable=SC1091
source "$VENV/bin/activate"
export PATH="$VENV/bin:/usr/local/cuda/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cd "$REPO"
exec python "$@"
