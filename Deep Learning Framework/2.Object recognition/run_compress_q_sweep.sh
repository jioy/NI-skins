#!/usr/bin/env bash

# ========================= Standard Run Notes =========================
# Script role: Batch-train models with multiple compression factors.
# Quick run: bash run_compress_q_sweep.sh
# Optional env vars:
#   TRAIN_LOG_DIR=<path>    Directory for per-Q training logs.
#   SEED=<int>              Random seed passed to train.py.
# =====================================================================

#sh run_compress_q_sweep.sh > compress_sweep.log 2>&1 &

# Check if running:
# ps -ef | grep run_compress_q_sweep.sh | grep -v grep

# Real-time logs:
# tail -f ./result/train_q_*.log

# Batch run for different compression factors.
# Usage:
#   bash run_compress_q_sweep.sh
# Optional env vars:
#   TRAIN_LOG_DIR=./result SEED=123123 bash run_compress_q_sweep.sh

TRAIN_LOG_DIR="${TRAIN_LOG_DIR:-./result}"
SEED="${SEED:-123123}"

# Q list from experiment plan.
Q_LIST=(1 501 1001 1501 2001 2501 3001 3501 4001 4501 5001 5501 6001 6501 7001 7501 8001)

mkdir -p "${TRAIN_LOG_DIR}"

for Q in "${Q_LIST[@]}"; do
  echo "========================================"
  echo "Start training with compress_q=${Q}"
  echo "========================================"

  python train.py \
    --seed "${SEED}" \
    --train_log_dir "${TRAIN_LOG_DIR}" \
    --compress_q "${Q}" \
    2>&1 | tee "${TRAIN_LOG_DIR}/train_q_${Q}.log"

done

echo "All runs finished."
