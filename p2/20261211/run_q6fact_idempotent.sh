#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
REC=/home/cunyuliu/rna-sc-p2/data_local/release22_split_8080_recovered.parquet
export RNA_SC_SPLIT_8080=$REC
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
R=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/runs_q6fact
L=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs
mkdir -p "$R" "$L"
exec 9>/home/cunyuliu/rna-sc-p2/.q6fact.lock
flock -n 9 || { echo ALREADY_RUNNING; exit 0; }
cd /home/cunyuliu/rna-sc-p2
wait_gpu() { while true; do free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{print \$1-\$2}"); [ "${free:-0}" -ge "$1" ] && break; sleep 60; done; }
run_one() { # seed budget tag minfree
  local s=$1 bud=$2 tag=$3 minf=$4
  local out=$R/RNA-Sc-30M_s${s}_b${tag}
  if [ -f "$out/manifest.json" ]; then
    fnt=$($PY -c "import json;print(int(json.load(open(\"$out/manifest.json\")).get(\"final_nt\") or 0))" 2>/dev/null)
    [ "${fnt:-0}" -ge "$bud" ] && { echo "SKIP_DONE 30M s$s b$tag final_nt=$fnt"; return 0; }
  fi
  local resume=""
  local latest=$(ls "$out"/ckpt_nt*.pt 2>/dev/null | sort -t t -k3 -n | tail -1)
  [ -n "$latest" ] && resume="--resume-from $latest"
  for attempt in 1 2 3 4 5 6 7 8; do
    wait_gpu "$minf"
    $PY -m rna_sc.train --model RNA-Sc-30M --seed $s --device 0 --out-dir "$out" --train-parquet "$REC" --budget-nt $bud $resume > $L/q6fact_30M_s${s}_b${tag}.log 2>&1
    if [ -f "$out/manifest.json" ]; then
      fnt=$($PY -c "import json;print(int(json.load(open(\"$out/manifest.json\")).get(\"final_nt\") or 0))" 2>/dev/null)
      [ "${fnt:-0}" -ge "$bud" ] && { echo "DONE 30M s$s b$tag final_nt=$fnt"; return 0; }
    fi
    latest=$(ls "$out"/ckpt_nt*.pt 2>/dev/null | sort -t t -k3 -n | tail -1)
    [ -n "$latest" ] && resume="--resume-from $latest"
    echo "RETRY 30M s$s b$tag attempt $attempt resume=$resume"; sleep 120
  done
  echo "FAILED 30M s$s b$tag"; return 1
}
for s in 17 29 43; do
  run_one $s 1900122218 2B 8000
  run_one $s 5900000000 59 8000
done
echo Q6FACT_30M_ALL_DONE
