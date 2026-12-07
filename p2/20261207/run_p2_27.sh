#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
export RNA_SC_SPLIT_8080=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/data/release22_split_8080_recovered.parquet
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
OUT=$BASE/results/P2_27_solver_v9
LOG=$BASE/logs/p2_27.log
LOCK=$BASE/.p227_watcher.lock
exec 9>"$LOCK"
flock -n 9 || { echo "P227_WATCHER_ALREADY_RUNNING"; exit 0; }
cd /home/cunyuliu/rna-sc-p2 || exit 1
while true; do
  ready=0
  if [ -f "$BASE/results/P2_18_3seed/3seed_family.json" ] && [ -f "$BASE/results/P2_18_3seed/provenance.json" ]; then
    if $PY -c "import json; p=json.load(open('$BASE/results/P2_18_3seed/provenance.json')); assert p.get('status')=='validated'" 2>/dev/null; then
      ready=1
    fi
  fi
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
  if [ "$ready" -eq 1 ] && [ -n "$used" ] && [ "$used" -lt 15000 ]; then
    break
  fi
  sleep 120
done
echo "P227_START $(date -u +%FT%TZ) gpu_used_mib=${used:-unknown}"
for attempt in 1 2 3; do
  [ -f "$LOG" ] && mv "$LOG" "$LOG.attempt$attempt"
  $PY p2_27_solver_v9_listwise.py > "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f "$OUT/solver_v9_listwise.json" ] && [ -f "$OUT/predictions.jsonl" ]; then
    echo "P227_DONE $(date -u +%FT%TZ)"
    exit 0
  fi
  echo "P227_RETRY attempt=$attempt rc=$rc $(date -u +%FT%TZ)"
  sleep 300
done
echo "P227_FAILED $(date -u +%FT%TZ)"
exit 1
