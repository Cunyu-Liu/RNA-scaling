#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
LOG=$BASE/logs/p2_29_cov_rerank.log
exec 9>/home/cunyuliu/rna-sc-p2/.p2_29.lock
flock -n 9 || exit 0
mkdir -p "$BASE/logs"
while true; do
  test -f "$BASE/results/P2_34_repr_sensitivity/summary.json" || { sleep 120; continue; }
  test -f "$BASE/results/P2_30_probe_factorial/summary.json" || { sleep 120; continue; }
  free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{s+=\$1-\$2} END{print s+0}")
  test "${free:-0}" -ge 10000 && break
  sleep 120
done
echo "P2_29_START $(date -u +%FT%TZ) free=$free" >> "$LOG"
cd /home/cunyuliu/rna-sc-p2 || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY p2_29_cov_rerank.py >> "$LOG" 2>&1
rc=$?
echo "P2_29_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
exit $rc
