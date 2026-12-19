#!/usr/bin/env bash
set -euo pipefail
cd /home/cunyuliu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
LOG=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs
OUT=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/calibration_sensitivity_20261220
mkdir -p "$OUT"
pids=()
for seed in 2701 2702 2703; do
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" calibration_sensitivity_20261220.py --device cuda:0 --seed "$seed" > "$LOG/calibration_sensitivity_20261220_seed${seed}.log" 2>&1 &
  pids+=("$!")
  echo "STARTED seed=$seed pid=$!"
done
status=0
for pid in "${pids[@]}"; do
  if wait "$pid"; then
    echo "FINISHED pid=$pid"
  else
    echo "FAILED pid=$pid"
    status=1
  fi
done
if [[ $status -eq 0 ]]; then
  echo "ALL_CALIBRATION_SENSITIVITY_DONE"
  touch "$OUT/ALL_DONE"
else
  echo "CALIBRATION_SENSITIVITY_FAILED"
  exit 1
fi
