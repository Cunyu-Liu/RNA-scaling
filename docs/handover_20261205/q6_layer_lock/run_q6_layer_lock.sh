#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
OUT=$BASE/results/Q6_layer_lock
LOG=$BASE/logs/q6_layer_lock_driver.log
mkdir -p "$OUT"
exec 9>"$BASE/.q6_layer_lock_driver.lock"
flock -n 9 || { echo "Q6_LAYER_LOCK_ALREADY_RUNNING"; exit 0; }
cd /home/cunyuliu/rna-sc-p2 || exit 1
for scale in 30M 100M 300M 650M; do
  for budget in 2B 59B; do
    tag=${scale}_${budget}
    if [ "$budget" = 2B ]; then dir="$BASE/weights/RNA-Sc-${scale}_s17"; else dir="$BASE/weights/RNA-Sc-${scale}_s17_b59"; fi
    if [ -s "$OUT/${tag}.json" ]; then echo "Q6_SKIP $tag"; continue; fi
    echo "Q6_START $tag $(date -u +%FT%TZ)"
    $PY q6_layer_lock.py --run-dir "$dir" --tag "$tag" --device 0 --batch-nt 2048 --out "$OUT/${tag}.json" || exit 1
    echo "Q6_DONE $tag $(date -u +%FT%TZ)"
  done
done
$PY q6_layer_lock_pair.py \
  --arm-2b "$OUT/30M_2B.json" "$OUT/100M_2B.json" "$OUT/300M_2B.json" "$OUT/650M_2B.json" \
  --arm-59b "$OUT/30M_59B.json" "$OUT/100M_59B.json" "$OUT/300M_59B.json" "$OUT/650M_59B.json" \
  --out "$OUT/paired_summary.json" || exit 1
echo "Q6_ALL_DONE $(date -u +%FT%TZ)"
