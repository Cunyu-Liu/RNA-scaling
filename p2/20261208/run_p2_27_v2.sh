#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
OUT=$BASE/results/P2_27_solver_v9_v2
LOG=$BASE/logs/p2_27_solver_v9_v2.log
LOCK=$BASE/.p227_v2.lock
exec 9>"$LOCK"
flock -n 9 || { echo P227_V2_ALREADY_RUNNING; exit 0; }
if [ -e "$OUT/summary.json" ] || [ -e "$OUT/solver_v9_listwise_v2.json" ]; then
  echo P227_V2_OUTPUT_EXISTS_REFUSED
  exit 2
fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
if [ -z "$used" ] || [ "$used" -ge 28000 ]; then
  echo P227_V2_GPU_BUSY used=${used:-unknown}
  exit 3
fi
cd /home/cunyuliu/rna-sc-p2
exec "$PY" p2_27_solver_v9_listwise_v2.py --device cuda:0 > "$LOG" 2>&1
