#!/usr/bin/env bash
# Remote setup + QLoRA dry run (run on team-a DGX Spark host).
set -euo pipefail

REPO="${REPO:-/home/team-a/Desktop/ToolCallLM}"
BACKUP="${BACKUP:-/home/team-a/Desktop/ToolCallLM_BACKUP}"

mkdir -p "$REPO/data/train/processed"
if [[ ! -f "$REPO/data/train/processed/train.jsonl" ]]; then
  ln -sf "$BACKUP/data/train/processed/train.jsonl" "$REPO/data/train/processed/train.jsonl"
fi

cat > "$REPO/.env" <<'EOF'
DATA_DIR=./data
OUTPUT_DIR=./outputs
HF_HOME=/home/team-a/.cache/huggingface
BASE_MODEL=/home/team-a/Desktop/qwen3
HUGGINGFACE_TOKEN=
WANDB_API_KEY=
WANDB_PROJECT=toolcall_lm
WANDB_MODE=disabled
API_HOST=127.0.0.1
API_PORT=8000
EOF

cd "$REPO"
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
export PYTHONUTF8=1

pip install -q -U pip wheel
# Prefer backup venv torch if system pip lacks CUDA torch
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  pip install -q torch torchvision torchaudio 2>&1 | tail -5 || true
fi
pip install -q -e . 2>&1 | tail -8

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "from trl import SFTTrainer; print('SFTTrainer OK')"
python scripts/verify_env.py --quant-mode nf4 2>&1 | tail -20 || true

echo "Starting QLoRA dry run..."
python scripts/train.py --config configs/train_qlora_dry_run.yaml
