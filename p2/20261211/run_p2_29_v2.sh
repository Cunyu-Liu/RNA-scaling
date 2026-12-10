#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
LOG=$BASE/logs/p2_29_cov_rerank_v2.log
exec 9>/home/cunyuliu/rna-sc-p2/.p2_29_v2.lock
flock -n 9 || exit 0
while true; do
  free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{s+=\$1-\$2} END{print s+0}")
  test "${free:-0}" -ge 10000 && break
  sleep 60
done
echo "P2_29_V2_START $(date -u +%FT%TZ) free=$free" >> "$LOG"
cd /home/cunyuliu/rna-sc-p2 || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY p2_29_cov_rerank.py --out $BASE/results/P2_29_cov_rerank_v2 >> "$LOG" 2>&1
rc=$?
echo "P2_29_V2_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
exit $rc
