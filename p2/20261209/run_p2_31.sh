#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
L=$BASE/logs
exec 9>"$BASE/.p231.lock"
flock -n 9 || { echo "P231_ALREADY_RUNNING"; exit 0; }
cd /home/cunyuliu/rna-sc-p2 || exit 1
[ -f "$L/p2_31.log" ] && mv "$L/p2_31.log" "$L/p2_31.log.prev"
echo "P231_START $(date -u +%FT%TZ)"
$PY p2_31_crossfit_attribution.py --device cuda:0 > "$L/p2_31.log" 2>&1
rc=$?
echo "P231_EXIT rc=$rc $(date -u +%FT%TZ)"
exit $rc