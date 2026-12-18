#!/bin/bash
set -euo pipefail
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
ROOT=/home/cunyuliu/rna-sc-p2
REC=$ROOT/data_local/release22_split_8080_recovered.parquet
PY=$ROOT/venv/bin/python
LOW=$BASE/runs_recovered_lowscale
Q6=$BASE/runs_q6fact
LOG=$BASE/logs/P2_81_82_train_queue.log
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$ROOT:$ROOT/code_git
export RNA_SC_SPLIT_8080=$REC
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$LOW" "$Q6" "$BASE/results/P2_81_Q6_trainseed_locked/arms" "$BASE/results/P2_82_recovered_lowscale"
exec 9>$ROOT/.p2_81_82_queue.lock
flock -n 9 || { echo ALREADY_RUNNING; exit 0; }
cd "$ROOT"
echo "WAIT_P80 $(date -Is)" >> "$LOG"
while kill -0 3699266 2>/dev/null; do sleep 120; done
echo "P80_FINISHED $(date -Is)" >> "$LOG"
wait_gpu() {
  while true; do
    read used free util < <(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr "," " " | awk "{print \$1,\$2,\$3}")
    echo "WAIT_GPU $(date -Is) used=$used free=$free util=$util" >> "$LOG"
    if [ "$free" -ge 12000 ] && [ "$util" -lt 40 ]; then return; fi
    sleep 120
  done
}
latest_ckpt() {
  find "$1" -maxdepth 1 -name 'ckpt_nt*.pt' -printf '%f %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true
}
run_one() {
  local scale=$1 seed=$2 tag=$3 budget=$4 out
  if [ "$scale" = "30M" ]; then out=$Q6/RNA-Sc-${scale}_s${seed}_b${tag}; else out=$LOW/RNA-Sc-${scale}_s${seed}; fi
  if [ -f "$out/manifest.json" ]; then
    fnt=$($PY -c "import json;print(int(json.load(open('$out/manifest.json')).get('final_nt') or 0))" 2>/dev/null || echo 0)
    if [ "${fnt:-0}" -ge "$budget" ]; then echo "SKIP_DONE $scale s$seed b$tag nt=$fnt" >> "$LOG"; return; fi
  fi
  local resume="" latest
  for attempt in 1 2 3 4 5 6 7 8; do
    wait_gpu
    latest=$(latest_ckpt "$out")
    if [ -n "$latest" ]; then resume="--resume-from $latest"; else resume=""; fi
    echo "TRAIN_START $(date -Is) $scale s$seed b$tag attempt=$attempt resume=$latest" >> "$LOG"
    $PY -m rna_sc.train --model "RNA-Sc-$scale" --seed "$seed" --device 0 --out-dir "$out" --train-parquet "$REC" --budget-nt "$budget" $resume >> "$LOG" 2>&1 || true
    if [ -f "$out/manifest.json" ]; then
      fnt=$($PY -c "import json;print(int(json.load(open('$out/manifest.json')).get('final_nt') or 0))" 2>/dev/null || echo 0)
      if [ "${fnt:-0}" -ge "$budget" ]; then echo "TRAIN_DONE $(date -Is) $scale s$seed b$tag nt=$fnt" >> "$LOG"; return; fi
    fi
    echo "TRAIN_RETRY $(date -Is) $scale s$seed b$tag attempt=$attempt" >> "$LOG"
    sleep 120
  done
  echo "TRAIN_FAILED $scale s$seed b$tag" >> "$LOG"
  return 1
}
wait_gpu
echo "SMOKE_START $(date -Is)" >> "$LOG"
$PY -m rna_sc.train --model RNA-Sc-1M --seed 17 --device 0 --out-dir "$LOW/_smoke_1M_s17" --train-parquet "$REC" --smoke-nt 1000000 >> "$LOG" 2>&1
echo "SMOKE_DONE $(date -Is)" >> "$LOG"
for scale in 1M 10M 100M; do
  for seed in 17 29 43; do run_one "$scale" "$seed" 2B 1900122218; done
done
for seed in 17 29 43; do run_one 30M "$seed" 2B 1900122218; done
for seed in 17 29 43; do run_one 30M "$seed" 59 5900000000; done
echo "ALL_15_TRAIN_DONE $(date -Is)" >> "$LOG"
$PY "$ROOT/p2_81_82_20261217/p2_82_probe.py" >> "$LOG" 2>&1
for seed in 17 29 43; do
  $PY "$ROOT/p2_81_82_20261217/q6_layer_lock.py" --run-dir "$Q6/RNA-Sc-30M_s${seed}_b2B" --tag "30M_s${seed}_2B" --device 0 --out "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s${seed}_2B.json" >> "$LOG" 2>&1
  $PY "$ROOT/p2_81_82_20261217/q6_layer_lock.py" --run-dir "$Q6/RNA-Sc-30M_s${seed}_b59" --tag "30M_s${seed}_59" --device 0 --out "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s${seed}_59.json" >> "$LOG" 2>&1
done
$PY "$ROOT/p2_81_82_20261217/q6_layer_lock_pair.py" \
  --arm-2b "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s17_2B.json" "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s29_2B.json" "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s43_2B.json" \
  --arm-59b "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s17_59.json" "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s29_59.json" "$BASE/results/P2_81_Q6_trainseed_locked/arms/30M_s43_59.json" \
  --out "$BASE/results/P2_81_Q6_trainseed_locked/summary.json" >> "$LOG" 2>&1
echo "P2_81_82_ALL_DONE $(date -Is)" >> "$LOG"
