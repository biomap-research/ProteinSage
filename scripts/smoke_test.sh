#!/usr/bin/env bash
set -euo pipefail

# Quick repository smoke test: dependency versions, inference startup, and CLI startup.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs

LOG_FILE="${LOG_FILE:-logs/smoke_test.log}"
MODEL_PATH="${MODEL_PATH:-./model_zoom/ProteinSage650}"
SEQ="${SEQ:-MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM}"

{
  echo "ProteinSage smoke test"
  echo "Timestamp: $(date -Iseconds)"
  echo "Working directory: $(pwd)"
  echo
  echo "$ python --version"
  python --version
  echo
  echo "$ python -c dependency versions"
  python -c "import torch, transformers; print('torch=' + torch.__version__); print('transformers=' + transformers.__version__)"
  echo
  echo "$ python tasks/inference.py --model_path ${MODEL_PATH} --seq <example> --device cpu --dtype fp32"
  python tasks/inference.py \
    --model_path "${MODEL_PATH}" \
    --seq "${SEQ}" \
    --device cpu \
    --dtype fp32
  echo
  echo "$ python tasks/main.py --help"
  python tasks/main.py --help
} > "${LOG_FILE}" 2>&1

echo "[ProteinSage] Smoke test passed. See ${LOG_FILE}"
