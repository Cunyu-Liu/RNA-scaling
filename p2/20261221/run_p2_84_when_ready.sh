#!/bin/bash
set -euo pipefail
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
HOME_DIR=/home/cunyuliu/rna-sc-p2/p2_84_budget_readout
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$HOME_DIR/src:$HOME_DIR/code_git${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$BASE/results" "$BASE/logs"
cd "$HOME_DIR"
while true; do
    FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "${FREE_MB:-0}" -ge "${MIN_FREE_MB:-0}" ] && timeout 30 "$PY" -c 'import torch; x=torch.ones(32,32,device="cuda:0"); assert torch.isfinite(x @ x).all()' >/dev/null 2>&1; then
        break
    fi
    echo "P284_WAIT_CUDA $(date -u +%FT%TZ)"
    sleep 120
done
exec 9>"$BASE/.p2_84.lock"
flock -n 9 || { echo P284_ALREADY_RUNNING; exit 0; }
echo "P284_START $(date -u +%FT%TZ)"
"$PY" scripts/p2_84_budget_readout.py \
    --src "$HOME_DIR/src" --base "$BASE" --out "$BASE/results/P2_84_budget_readout" \
    --device cuda:0 --teacher-seed 8401 --teacher-epochs 6
echo "P284_EXIT $? $(date -u +%FT%TZ)"
