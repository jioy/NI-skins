#!/usr/bin/env bash

set -euo pipefail

# ========================= Standard Run Notes =========================
# Script role: Batch-run accuracy and confusion-matrix evaluation.
# Quick run: bash run_test_accuracy.sh
# Optional env vars:
#   TRAIN_LOG_DIR=<path>    Directory for per-Q logs and outputs.
#   SEED=<int>              Random seed passed to test_accuracy_cm.py.
#   DATA_PATH=<path>        Dataset root passed to test_accuracy_cm.py.
# =====================================================================

# Batch run test_accuracy_cm.py for different compression factors.
# Usage:
#   bash run_test_accuracy.sh
# Optional env vars:
#   TRAIN_LOG_DIR=./result SEED=123123 DATA_PATH=/path/to/Obj_data bash run_test_accuracy.sh

TRAIN_LOG_DIR="${TRAIN_LOG_DIR:-./result}"
SEED="${SEED:-123123}"
DATA_PATH="${DATA_PATH:-/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data}"

# Q list from experiment plan.
Q_LIST=(1 501 1001 1501 2001 2501 3001 3501 4001 4501 5001 5501 6001 6501 7001 7501 8001)

mkdir -p "${TRAIN_LOG_DIR}"

for Q in "${Q_LIST[@]}"; do
  echo "========================================"
  echo "Start test_accuracy_cm with compress_q=${Q}"
  echo "========================================"

  python test_accuracy_cm.py \
    --seed "${SEED}" \
    --train_log_dir "${TRAIN_LOG_DIR}" \
    --compress_q "${Q}" \
    --data_path "${DATA_PATH}" \
    2>&1 | tee "${TRAIN_LOG_DIR}/test_accuracy_q_${Q}.log"

done

echo "All accuracy runs finished."