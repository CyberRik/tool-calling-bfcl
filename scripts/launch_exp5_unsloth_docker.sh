#!/usr/bin/env bash
# Launch EXP5 Unsloth NF4 QLoRA training inside the toolcall-unsloth Docker image.
#
# Why not raw `docker run --env-file .env`?
#   Docker passes .env values verbatim and does NOT strip inline comments.
#   A line like `WANDB_MODE=online  # note` breaks W&B with a pydantic error.
#   This script writes a sanitized env file via python-dotenv first.
#
# Usage (from repo root on the GPU host):
#   ./scripts/launch_exp5_unsloth_docker.sh
#   ./scripts/launch_exp5_unsloth_docker.sh 2>&1 | tee ~/exp5_full.log
#
# Optional overrides:
#   IMAGE=toolcall-unsloth:latest
#   CONTAINER_NAME=exp5_full
#   MODEL_HOST_PATH=/home/team-a/Desktop/qwen3
#   CONFIG=configs/train_exp5_unsloth.yaml
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

IMAGE="${IMAGE:-toolcall-unsloth:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-exp5_full}"
MODEL_HOST_PATH="${MODEL_HOST_PATH:-/home/team-a/Desktop/qwen3}"
CONFIG="${CONFIG:-configs/train_exp5_unsloth.yaml}"
# EXP5_1 v3 "moderate" blend (matches train_file in train_exp5_unsloth.yaml).
DATA_FILE="data/train/processed/exp5_blend_v3_moderate_8192safe.jsonl"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"

die() { echo "ERROR: $*" >&2; exit 1; }

[[ -f .env ]] || die ".env not found in $REPO_ROOT (copy from .env.example)"
[[ -f "$DATA_FILE" ]] || die "missing $DATA_FILE — run scripts/prepare_exp5_blend.py first"
[[ -d "$MODEL_HOST_PATH" ]] || die "missing model dir: $MODEL_HOST_PATH"
[[ -f "$HF_TOKEN_FILE" ]] || die "missing HF token file: $HF_TOKEN_FILE"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "docker image not found: $IMAGE (build Dockerfile.unsloth first)"

SANITIZED_ENV="$(mktemp /tmp/toolcall-docker-env.XXXXXX)"
trap 'rm -f "$SANITIZED_ENV"' EXIT

"${HOST_PY:-python3}" - <<'PY' "$SANITIZED_ENV"
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from toolcall_lm.utils.env_sanitize import write_docker_env_file

out = write_docker_env_file(".env", sys.argv[1])
print(f"Wrote sanitized docker env: {out}")
PY

echo "Launching $CONTAINER_NAME with image $IMAGE"
echo "  config : $CONFIG"
echo "  model  : $MODEL_HOST_PATH"
echo "  data   : $DATA_FILE"

docker run --rm --name "$CONTAINER_NAME" --gpus all --shm-size=64g \
  -v "$(pwd):/workspace" -w /workspace \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$MODEL_HOST_PATH:$MODEL_HOST_PATH:ro" \
  --env-file "$SANITIZED_ENV" \
  -e "HF_TOKEN=$(cat "$HF_TOKEN_FILE")" \
  -e PYTHONPATH=/workspace/src \
  ${BASE_MODEL_OVERRIDE:+-e BASE_MODEL=$BASE_MODEL_OVERRIDE} \
  "$IMAGE" \
  python scripts/train.py -c "$CONFIG" --resume "${RESUME:-none}"
