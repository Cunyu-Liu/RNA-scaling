#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
export RNA_SC_SPLIT_8080=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/data/release22_split_8080_recovered.parquet
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/runs_recover
L=$BASE/logs
OUT=$BASE/results/P2_18_3seed/3seed_family.json
BUD=1900122218
exec 9>"$BASE/.p218_watcher.lock"
flock -n 9 || { echo "P218_WATCHER_ALREADY_RUNNING"; exit 0; }
cd /home/cunyuliu/rna-sc-p2 || exit 1
while true; do
  ready=1
  for d in RNA-Sc-300M_s29 RNA-Sc-300M_s43 RNA-Sc-650M_s29 RNA-Sc-650M_s43; do
    nt=$($PY -c "import json;print(json.load(open('$R/$d/manifest.json')).get('final_nt',0))" 2>/dev/null || echo 0)
    [ "${nt:-0}" -ge "$BUD" ] || ready=0
  done
  [ "$ready" -eq 1 ] && break
  sleep 120
done
echo "ALL_TRAIN_READY $(date -u +%FT%TZ)"
if [ -f "$OUT" ] && $PY -c "import json;d=json.load(open('$OUT'));assert set(d)=={'300M','650M'};assert all(set(d[s]['per_seed'])=={'s17','s29','s43'} for s in d)" 2>/dev/null; then
  echo "P218_ALREADY_VALID"
  exit 0
fi
for attempt in 1 2 3 4 5; do
  [ -f "$L/p2_18.log" ] && mv "$L/p2_18.log" "$L/p2_18.log.attempt$attempt"
  echo "P218_START attempt=$attempt $(date -u +%FT%TZ)"
  $PY p2_18_3seed_probe.py > "$L/p2_18.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f "$OUT" ]; then
    echo "P218_DONE $(date -u +%FT%TZ)"
    exit 0
  fi
  echo "P218_RETRY attempt=$attempt rc=$rc $(date -u +%FT%TZ)"
  sleep 300
done
echo "P218_FAILED $(date -u +%FT%TZ)"
exit 1
