#!/bin/bash
# P2.37 — 30M s17 b59 重训（recovered corpus，保留全部 100M-nt ckpt）+ 完成后自动密集探针。
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
REC=/home/cunyuliu/rna-sc-p2/data_local/release22_split_8080_recovered.parquet
export RNA_SC_SPLIT_8080=$REC
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/runs_p237
L=$BASE/logs
OUTDIR=$R/RNA-Sc-30M_s17_b59
BUD=5900000000
mkdir -p "$R" "$L"
exec 9>/home/cunyuliu/rna-sc-p2/.p2_37.lock
flock -n 9 || { echo P2_37_ALREADY_RUNNING; exit 0; }
echo $$ > /home/cunyuliu/rna-sc-p2/.p2_37.pid
cd /home/cunyuliu/rna-sc-p2 || exit 1
wait_gpu() { while true; do free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{print \$1-\$2}"); [ "${free:-0}" -ge "$1" ] && break; sleep 60; done; }
fnt() { $PY -c "import json;print(int(json.load(open('$OUTDIR/manifest.json')).get('final_nt') or 0))" 2>/dev/null; }
if [ -f "$OUTDIR/manifest.json" ] && [ "$(fnt)" -ge "$BUD" ]; then
  echo "P2_37_TRAIN_SKIP_DONE final_nt=$(fnt)"
else
  resume=""
  latest=$(ls "$OUTDIR"/ckpt_nt*.pt 2>/dev/null | sort -t t -k3 -n | tail -1)
  [ -n "$latest" ] && resume="--resume-from $latest"
  ok=0
  for attempt in 1 2 3 4 5 6 7 8; do
    wait_gpu 8000
    [ -f "$L/p2_37_train.log" ] && mv "$L/p2_37_train.log" "$L/p2_37_train.log.prev"
    echo "P2_37_TRAIN_START attempt=$attempt $(date -u +%FT%TZ) resume=$resume" >> "$L/p2_37_driver.log"
    $PY -m rna_sc.train --model RNA-Sc-30M --seed 17 --device 0 --out-dir "$OUTDIR" --train-parquet "$REC" --budget-nt $BUD $resume > "$L/p2_37_train.log" 2>&1
    if [ -f "$OUTDIR/manifest.json" ] && [ "$(fnt)" -ge "$BUD" ]; then ok=1; break; fi
    latest=$(ls "$OUTDIR"/ckpt_nt*.pt 2>/dev/null | sort -t t -k3 -n | tail -1)
    [ -n "$latest" ] && resume="--resume-from $latest"
    echo "P2_37_TRAIN_RETRY attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_37_driver.log"
    sleep 120
  done
  [ "$ok" = 1 ] || { echo "P2_37_TRAIN_FAILED" >> "$L/p2_37_driver.log"; exit 1; }
  echo "P2_37_TRAIN_DONE final_nt=$(fnt) $(date -u +%FT%TZ)" >> "$L/p2_37_driver.log"
fi
$PY p2_37_probe.py >> "$L/p2_37_probe.log" 2>&1
rc=$?
echo "P2_37_PROBE_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$L/p2_37_driver.log"
exit $rc