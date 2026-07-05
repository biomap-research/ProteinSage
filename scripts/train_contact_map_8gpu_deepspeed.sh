#!/usr/bin/env bash
set -euo pipefail

# 8-GPU DeepSpeed fine-tuning entry point.
# Use this when DeepSpeed is installed and configured in the environment.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
CONFIG_NAME="${CONFIG_NAME:-contact_map_peft}"
MODEL_NAME="${MODEL_NAME:-ProteinSage650}"
FINETUNE_TYPE="${FINETUNE_TYPE:-peft}"
PEFT_TYPE="${PEFT_TYPE:-lora}"
STRATEGY="${STRATEGY:-deepspeed_stage_2}"
BATCH_SIZE="${BATCH_SIZE:-1}"
PRETRAIN_BATCH_SIZE="${PRETRAIN_BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EPOCHS="${EPOCHS:-50}"
LR="${LR:-1e-4}"
OFFLINE="${OFFLINE:-1}"
LOG_FILE="${LOG_FILE:-logs/contact_map_peft_8gpu_deepspeed.log}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export WANDB_MODE="$([ "${OFFLINE}" = "1" ] && echo offline || echo online)"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${USER:-proteinsage}}"
mkdir -p "${TRITON_CACHE_DIR}"

echo "[ProteinSage] Starting 8-GPU DeepSpeed training"
echo "[ProteinSage] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[ProteinSage] TRITON_CACHE_DIR=${TRITON_CACHE_DIR}"
echo "[ProteinSage] Log file: ${LOG_FILE}"

python tasks/main.py \
  --config_name "${CONFIG_NAME}" \
  --pretrain_model_name "${MODEL_NAME}" \
  --finetune_type "${FINETUNE_TYPE}" \
  --peft_type "${PEFT_TYPE}" \
  --strategy "${STRATEGY}" \
  --batch_size "${BATCH_SIZE}" \
  --pretrain_batch_size "${PRETRAIN_BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --epoch "${EPOCHS}" \
  --lr "${LR}" \
  --offline "${OFFLINE}" \
  > "${LOG_FILE}" 2>&1

echo "[ProteinSage] Done. See ${LOG_FILE}"
