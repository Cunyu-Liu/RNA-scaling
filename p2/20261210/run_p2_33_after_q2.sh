#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
LOG=$BASE/logs/p2_33_depth_profiles.log
exec 9>/home/cunyuliu/rna-sc-p2/.p2_33.lock
flock -n 9 || exit 0
mkdir -p "$BASE/logs" /home/cunyuliu/rna-sc-p2/results_p233_local
while true; do
  pgrep -f "q2_random_multiseed.py" >/dev/null && { sleep 120; continue; }
  test -f "$BASE/results/P2_Q2_random_multiseed/summary.json" || { sleep 120; continue; }
  free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F", " "{s+=\$1-\$2} END{print s+0}")
  test "${free:-0}" -ge 12000 && break
  sleep 120
done
echo "P2_33_START $(date -u +%FT%TZ)" >> "$LOG"
cd /home/cunyuliu/rna-sc-p2 || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY p2_33_depth_profiles.py >> "$LOG" 2>&1
rc=$?
echo "P2_33_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
exit $rc
