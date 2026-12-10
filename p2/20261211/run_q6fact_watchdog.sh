#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
WLOG=$BASE/logs/q6fact_watchdog.log
exec 8>/home/cunyuliu/rna-sc-p2/.q6fact_watchdog.lock
flock -n 8 || exit 0
while true; do
  done_count=0
  for s in 17 29 43; do for tag in 2B 59; do
    bud=1900122218; [ "$tag" = 59 ] && bud=5900000000
    m=$BASE/runs_q6fact/RNA-Sc-30M_s${s}_b${tag}/manifest.json
    if [ -f "$m" ]; then
      fnt=$($PY -c "import json;print(int(json.load(open(\"$m\")).get(\"final_nt\") or 0))" 2>/dev/null)
      [ "${fnt:-0}" -ge "$bud" ] && done_count=$((done_count+1))
    fi
  done; done
  if [ "$done_count" -ge 6 ]; then echo "$(date -u +%FT%TZ) ALL_6_DONE watchdog_exit" >> "$WLOG"; exit 0; fi
  if ! pgrep -f "run_q6fact_29375.sh|run_q6fact_idempotent.sh|rna_sc.train --model RNA-Sc-30M" >/dev/null; then
    echo "$(date -u +%FT%TZ) driver_gone done=$done_count relaunch_idempotent" >> "$WLOG"
    cd /home/cunyuliu/rna-sc-p2 && nohup bash run_q6fact_idempotent.sh >/dev/null 2>&1 &
  fi
  sleep 300
done
