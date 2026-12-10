#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
PLOG=$BASE/logs/q6fact_autoprobe.log
exec 7>/home/cunyuliu/rna-sc-p2/.q6fact_autoprobe.lock
flock -n 7 || exit 0
while true; do
  if [ -f "$BASE/results/P2_35_Q6_trainseed_factorial/summary.json" ]; then echo "$(date -u +%FT%TZ) PROBE_ALREADY_DONE exit" >> "$PLOG"; exit 0; fi
  done_count=0
  for s in 17 29 43; do for tag in 2B 59; do
    bud=1900122218; [ "$tag" = 59 ] && bud=5900000000
    m=$BASE/runs_q6fact/RNA-Sc-30M_s${s}_b${tag}/manifest.json
    if [ -f "$m" ]; then
      fnt=$($PY -c "import json;print(int(json.load(open(\"$m\")).get(\"final_nt\") or 0))" 2>/dev/null)
      [ "${fnt:-0}" -ge "$bud" ] && done_count=$((done_count+1))
    fi
  done; done
  if [ "$done_count" -ge 6 ]; then
    free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{print \$1-\$2}")
    if [ "${free:-0}" -ge 8000 ]; then
      echo "$(date -u +%FT%TZ) ALL_6_TRAIN_DONE run_probe free=$free" >> "$PLOG"
      cd /home/cunyuliu/rna-sc-p2 && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY p2_35_probe.py >> "$PLOG" 2>&1
      echo "$(date -u +%FT%TZ) PROBE_EXIT rc=$?" >> "$PLOG"
      exit 0
    fi
  fi
  sleep 600
done
