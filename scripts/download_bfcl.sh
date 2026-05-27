#!/usr/bin/env bash
#outdated - script does not work for v4 downloading
# =============================================================================
# download_bfcl.sh — fetch the BFCL benchmark data into $DATA_DIR/bfcl
# =============================================================================
# BFCL data lives in the gorilla repo under:
#     berkeley-function-call-leaderboard/data
# We do a sparse checkout so we don't drag the full ~3 GB gorilla repo.
#
# After this script runs, $DATA_DIR/bfcl will contain:
#   ./data/                  raw BFCL test files (per category .json)
#   ./README.md              the BFCL readme
#
# The bfcl-eval CLI also bundles a recent snapshot of these test files
# inside the package itself; this clone is for inspection + reproducibility.

set -euo pipefail

# Load .env so DATA_DIR is set without requiring the user to export it.
if [[ -f .env ]]; then
  # shellcheck disable=SC1091
  source .env
fi

DATA_DIR="${DATA_DIR:-./data}"
TARGET_DIR="${DATA_DIR}/bfcl"
GORILLA_URL="https://github.com/ShishirPatil/gorilla.git"

echo "==> BFCL data will be cloned into ${TARGET_DIR}"
mkdir -p "${TARGET_DIR}"

if [[ -d "${TARGET_DIR}/.git" ]]; then
  echo "==> Existing checkout found — pulling latest"
  git -C "${TARGET_DIR}" pull --ff-only
else
  echo "==> Sparse-cloning gorilla into ${TARGET_DIR}"
  git clone --filter=blob:none --no-checkout "${GORILLA_URL}" "${TARGET_DIR}"
  git -C "${TARGET_DIR}" sparse-checkout init --cone
  git -C "${TARGET_DIR}" sparse-checkout set berkeley-function-call-leaderboard/data
  git -C "${TARGET_DIR}" checkout
fi

DATA_PATH="${TARGET_DIR}/berkeley-function-call-leaderboard/data"
if [[ -d "${DATA_PATH}" ]]; then
  COUNT=$(find "${DATA_PATH}" -name '*.json' | wc -l | tr -d ' ')
  echo "==> Success. ${COUNT} BFCL JSON files at ${DATA_PATH}"
else
  echo "!! Expected ${DATA_PATH} to exist after checkout, but it does not." >&2
  exit 1
fi

echo
echo "Set this in your .env (or already done by base.yaml):"
echo "  paths.bfcl_data: ${TARGET_DIR}"
