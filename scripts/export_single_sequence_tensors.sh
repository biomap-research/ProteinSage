#!/usr/bin/env bash
set -euo pipefail

# Export hidden states and attentions for a single sequence as a .pt file.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs outputs

MODEL_PATH="${MODEL_PATH:-./model_zoom/ProteinSage650}"
SEQ="${SEQ:-MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM}"
DEVICE="${DEVICE:-auto}"
DTYPE="${DTYPE:-bf16}"
SAVE_PT="${SAVE_PT:-outputs/proteinsage_single_sequence_outputs.pt}"
LOG_FILE="${LOG_FILE:-logs/export_single_sequence_tensors.log}"

echo "[ProteinSage] Exporting single-sequence tensors"
echo "[ProteinSage] SAVE_PT=${SAVE_PT}"
echo "[ProteinSage] Log file: ${LOG_FILE}"

python tasks/inference.py \
  --model_path "${MODEL_PATH}" \
  --seq "${SEQ}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}" \
  --drop_special_tokens \
  --save_pt "${SAVE_PT}" \
  > "${LOG_FILE}" 2>&1

echo "[ProteinSage] Done. See ${LOG_FILE}"
echo "[ProteinSage] Saved tensors: ${SAVE_PT}"
