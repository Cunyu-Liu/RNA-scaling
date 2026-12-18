#!/bin/bash
set -euo pipefail
ROOT=/home/cunyuliu/rna-sc-p2
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
LOG=$BASE/logs/P2_78_waitgpu.log
export PYTHONPATH=/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval:$ROOT:$ROOT/code_git
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/cunyuliu/llr_env/bin/python
cd "$ROOT/p2_78_20261217"
echo "CROSSMODEL_RETRY $(date -Is)" >> "$LOG"
$PY p2_78_probe_solver.py --scope crossmodel --device cuda:0 >> "$LOG" 2>&1
echo "P2_78_ALL_DONE $(date -Is)" >> "$LOG"
exec "$ROOT/p2_81_82_20261217/run_p2_81_82_after_p80.sh"
