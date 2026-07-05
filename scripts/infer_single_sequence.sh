#!/usr/bin/env bash
set -euo pipefail

# Single-sequence inference helper.
# Override SEQ, DEVICE, DTYPE, MODEL_PATH, or SAVE_PT as needed.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs outputs

MODEL_PATH="${MODEL_PATH:-./model_zoom/ProteinSage650}"
SEQ="${SEQ:-MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM}"
DEVICE="${DEVICE:-auto}"
DTYPE="${DTYPE:-bf16}"
SAVE_PT="${SAVE_PT:-}"
LOG_FILE="${LOG_FILE:-logs/infer_single_sequence.log}"

echo "[ProteinSage] Running single-sequence inference"
echo "[ProteinSage] MODEL_PATH=${MODEL_PATH}"
echo "[ProteinSage] DEVICE=${DEVICE}, DTYPE=${DTYPE}"
echo "[ProteinSage] Log file: ${LOG_FILE}"

cmd=(
  python tasks/inference.py
  --model_path "${MODEL_PATH}"
  --seq "${SEQ}"
  --device "${DEVICE}"
  --dtype "${DTYPE}"
)

if [ -n "${SAVE_PT}" ]; then
  cmd+=(--drop_special_tokens --save_pt "${SAVE_PT}")
fi

"${cmd[@]}" > "${LOG_FILE}" 2>&1

echo "[ProteinSage] Done. See ${LOG_FILE}"
if [ -n "${SAVE_PT}" ]; then
  echo "[ProteinSage] Saved tensors: ${SAVE_PT}"
fi
