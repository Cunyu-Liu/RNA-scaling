#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
export RNA_SC_SPLIT_8080=/home/cunyuliu/rna-sc-p2/data_local/release22_split_8080_recovered.parquet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/runs_p295
L=$BASE/logs
mkdir -p "$R" "$L"
exec 9>/home/cunyuliu/rna-sc-p2/.p2_95_seed29_pair.lock
flock -n 9 || { echo P2_95_ALREADY_RUNNING; exit 0; }
cd /home/cunyuliu/rna-sc-p2 || exit 1
wait_gpu() {
  while true; do
    free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " '{print $1-$2}')
    [ "${free:-0}" -ge "$1" ] && break
    sleep 60
  done
}
fnt() {
  "$PY" -c "import json;print(int(json.load(open('$1/manifest.json')).get('final_nt') or 0))" 2>/dev/null || echo 0
}
run_budget() {
  local tag=$1 bud=$2 out=$3 log=$4
  if [ -f "$out/manifest.json" ] && [ "$(fnt "$out")" -ge "$bud" ]; then
    echo "P2_95_SKIP_DONE $tag final_nt=$(fnt "$out")"
    return 0
  fi
  local resume=""
  local latest
  latest=$(ls "$out"/ckpt_nt*.pt 2>/dev/null | sort | tail -1 || true)
  [ -n "$latest" ] && resume="--resume-from $latest"
  for attempt in 1 2 3 4 5 6 7 8; do
    wait_gpu 5000
    echo "P2_95_TRAIN_START tag=$tag attempt=$attempt $(date -u +%FT%TZ) resume=$resume" >> "$L/p2_95_driver.log"
    "$PY" -u /home/cunyuliu/rna-sc-p2/p295_train_wrapper.py --model RNA-Sc-100M --seed 29 --device 0 \
      --out-dir "$out" --train-parquet "$RNA_SC_SPLIT_8080" --budget-nt "$bud" $resume >> "$log" 2>&1
    if [ -f "$out/manifest.json" ] && [ "$(fnt "$out")" -ge "$bud" ]; then
      echo "P2_95_TRAIN_DONE tag=$tag final_nt=$(fnt "$out") $(date -u +%FT%TZ)" >> "$L/p2_95_driver.log"
      return 0
    fi
    latest=$(ls "$out"/ckpt_nt*.pt 2>/dev/null | sort | tail -1 || true)
    [ -n "$latest" ] && resume="--resume-from $latest"
    echo "P2_95_TRAIN_RETRY tag=$tag attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_95_driver.log"
    sleep 120
  done
  echo "P2_95_TRAIN_FAILED tag=$tag $(date -u +%FT%TZ)" >> "$L/p2_95_driver.log"
  return 1
}
run_budget 2B 2000000000 "$R/RNA-Sc-100M_s29_b2B" "$L/p2_95_100M_s29_b2B.log" || exit 1
run_budget 5.9B 5900000000 "$R/RNA-Sc-100M_s29_b59" "$L/p2_95_100M_s29_b59.log" || exit 1
echo P2_95_ALL_TRAIN_DONE >> "$L/p2_95_driver.log"
