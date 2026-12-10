#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
OUT=$BASE/results/P2_Q2_random_multiseed
LOG=$BASE/logs/q2_random3_v2.log
exec 9>/home/cunyuliu/rna-sc-p2/.q2_random3_v2.lock
flock -n 9 || exit 0
mkdir -p "$OUT" "$BASE/logs" /home/cunyuliu/rna-sc-p2/results_q2_local
while true; do
  test -f "$BASE/results/P2_18_3seed/provenance.json" || { sleep 120; continue; }
  pgrep -f "p2_18_3seed_probe.py" >/dev/null && { sleep 120; continue; }
  free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F", " "{s+=\$1-\$2} END{print s+0}")
  test "${free:-0}" -ge 12000 && break
  sleep 120
done
echo "Q2_V2_START $(date -u +%FT%TZ)" >> "$LOG"
cd /home/cunyuliu/rna-sc-p2 || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY q2_random_multiseed.py >> "$LOG" 2>&1
rc=$?
echo "Q2_V2_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
exit $rc
