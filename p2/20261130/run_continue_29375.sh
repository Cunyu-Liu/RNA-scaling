#!/bin/bash
# Continuation on 29375: wait local 300M s29 -> train 650M s43 -> wait all four -> ALL_TRAIN_DONE.
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
REC=/home/cunyuliu/rna-sc-p2/data_local/release22_split_8080_recovered.parquet
R=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/runs_recover
L=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs
cd /home/cunyuliu/rna-sc-p2 || exit 1
BUD=1900122218
final_nt() { $PY -c "import json;print(json.load(open('$1/manifest.json')).get('final_nt',0))" 2>/dev/null || echo 0; }
while [ "$(final_nt "$R/RNA-Sc-300M_s29")" -lt $BUD ]; do sleep 120; done
echo "300M_s29_COMPLETE $(date -u +%FT%TZ)"
out=$R/RNA-Sc-650M_s43
mkdir -p "$out"
for attempt in 1 2 3 4 5 6 7 8; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F', ' '{print $1-$2}')
    [ "$free" -ge 16000 ] && break
    sleep 60
  done
  res=""
  latest=$(ls "$out"/ckpt_nt*.pt 2>/dev/null | awk -F'ckpt_nt' '{print $2+0, $0}' | sort -n | tail -1 | cut -d' ' -f2-)
  [ -n "$latest" ] && res="--resume-from $latest"
  $PY -m rna_sc.train --model RNA-Sc-650M --seed 43 --device 0 --out-dir "$out" --train-parquet $REC --budget-nt $BUD $res > "$L/train_650M_s43.log" 2>&1
  fnt=$(final_nt "$out")
  if [ "${fnt:-0}" -ge $BUD ]; then echo "DONE 650M s43 nt=$fnt"; break; fi
  echo "RETRY 650M s43 attempt $attempt fnt=${fnt:-0}"; sleep 120
done
for d in RNA-Sc-300M_s29 RNA-Sc-300M_s43 RNA-Sc-650M_s29 RNA-Sc-650M_s43; do
  while [ "$(final_nt "$R/$d")" -lt $BUD ]; do sleep 120; done
  echo "CONFIRMED $d"
done
echo ALL_TRAIN_DONE >> "$L/recover_29375_driver.log"
echo CONTINUE_DRIVER_EXIT