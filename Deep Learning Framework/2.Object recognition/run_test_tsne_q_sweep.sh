#!/usr/bin/env bash

set -euo pipefail

# ========================= Standard Run Notes =========================
# Script role: Batch-run TSNE evaluation for multiple compression factors.
# Quick run: bash run_test_tsne_q_sweep.sh
# Optional env vars:
#   TRAIN_LOG_DIR=<path>    Directory for per-Q evaluation logs.
#   SEED=<int>              Random seed passed to test_TSNE.py.
# =====================================================================

# Batch run test_TSNE.py for different compression factors.
# Usage:
#   bash run_test_tsne_q_sweep.sh
# Optional env vars:
#   TRAIN_LOG_DIR=./result SEED=123123 bash run_test_tsne_q_sweep.sh

TRAIN_LOG_DIR="${TRAIN_LOG_DIR:-./result}"
SEED="${SEED:-123123}"

# Q list from experiment plan.
Q_LIST=(1 501 1001 1501 2001 2501 3001 3501 4001 4501 5001 5501 6001 6501 7001 7501 8001)

mkdir -p "${TRAIN_LOG_DIR}"

for Q in "${Q_LIST[@]}"; do
  echo "========================================"
  echo "Start test_TSNE with compress_q=${Q}"
  echo "========================================"

  python test_TSNE.py \
    --seed "${SEED}" \
    --train_log_dir "${TRAIN_LOG_DIR}" \
    --compress_q "${Q}" \
    2>&1 | tee "${TRAIN_LOG_DIR}/test_tsne_q_${Q}.log"

done

echo "All TSNE runs finished."
