#!/bin/bash
# P2.42 层B 零样本驱动（用户已授权；机会调度 wait_gpu 等卡空闲，不干预 efg 泳道）。
# bpRNA 训练的 v15（P2.50 FT ckpt+校准）零样本应用到 ArchiveII/testsetB（RNA-Sc-650M 前向）。
# OOM 韧性 attempt 1-8 + wait_gpu>=8GB + fail-closed P2_42_LAYERB_DONE 标记。
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
L=$BASE/logs
cd /home/cunyuliu/rna-sc-p2 || exit 1
wait_gpu() { while true; do free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "${free:-0}" -ge "$1" ] && break; sleep 60; done; }
ok=0
for attempt in 1 2 3 4 5 6 7 8; do
  wait_gpu 8000
  echo "P2_42_LAYERB_START attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_42_layerb.log"
  $PY p2_42_layerb_zeroshot.py --device cuda:0 >> "$L/p2_42_layerb.log" 2>&1
  if grep -q "P2_42_LAYERB_DONE" "$L/p2_42_layerb.log"; then ok=1; break; fi
  echo "P2_42_LAYERB_RETRY attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_42_layerb.log"
  sleep 120
done
[ "$ok" = 1 ] || { echo "P2_42_LAYERB_FAILED" >> "$L/p2_42_layerb.log"; exit 1; }
echo "P2_42_LAYERB_EXIT rc=0 $(date -u +%FT%TZ)" >> "$L/p2_42_layerb.log"
exit 0