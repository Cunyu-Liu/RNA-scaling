#!/bin/bash
set -euo pipefail
ROOT=/home/cunyuliu/rna-sc-p2
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
LOG=$BASE/logs/P2_78_waitgpu.log
echo "RETRY_WAIT_P80 $(date -Is)" >> "$LOG"
while kill -0 3699266 2>/dev/null; do sleep 120; done
echo "RETRY_P80_FINISHED $(date -Is)" >> "$LOG"
while true; do
  read used free util < <(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr "," " " | awk "{print \$1,\$2,\$3}")
  echo "RETRY_WAIT_GPU $(date -Is) used=$used free=$free util=$util" >> "$LOG"
  if [ "$free" -ge 14000 ] && [ "$util" -lt 40 ]; then break; fi
  sleep 120
done
export PYTHONPATH=/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval:$ROOT:$ROOT/code_git
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/cunyuliu/llr_env/bin/python
cd "$ROOT/p2_78_20261217"
$PY p2_78_probe_solver.py --scope giga --device cuda:0 >> "$LOG" 2>&1
$PY p2_78_probe_solver.py --scope rnasc --device cuda:0 >> "$LOG" 2>&1
$PY p2_78_probe_solver.py --scope crossmodel --device cuda:0 >> "$LOG" 2>&1
echo "P2_78_ALL_DONE $(date -Is)" >> "$LOG"
exec "$ROOT/p2_81_82_20261217/run_p2_81_82_after_p80.sh"
