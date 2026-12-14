#!/bin/bash
# P2.42 层A 部署驱动（用户已授权重 GPU 多模型；不能协调泳道，wait_gpu 机会调度等卡空闲）。
# 对每个外部模型：抽取 P2.28 兼容 cache（冻结前向）→ 通用 runner 三臂（v10/v14/v15，每模型独立冻结老师）。
# OOM 韧性：efg 泳道内存波动，每步 wait_gpu 缓冲 + 失败重试（attempt 1-8）。fail-closed：要求 CACHE_OK/MODEL_DONE 标记。
# 结果写共享 NFS（29375 自动可见）。用法：bash run_p2_42.sh [models逗号分隔] [device]
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval:/home/cunyuliu/rna-sc-p2
export HF_HOME=/root/hf_home
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/cunyuliu/llr_env/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
L=$BASE/logs
MODELS=${1:-RiNALMo-micro,RiNALMo-mega,RiNALMo-giga,NucleicBERT}
DEV=${2:-cuda:0}
mkdir -p "$L"
cd /home/cunyuliu/rna-sc-p2 || exit 1
wait_gpu() { while true; do free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "${free:-0}" -ge "$1" ] && break; sleep 60; done; }
echo "P2_42_DEPLOY_START models=$MODELS dev=$DEV $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
IFS=',' read -ra ARR <<< "$MODELS"
for mk in "${ARR[@]}"; do
  mk=$(echo "$mk" | xargs)
  [ -z "$mk" ] && continue
  # 抽取（冻结前向，轻量 micro~1GB/mega~2GB/giga~5GB）：wait_gpu 5GB 用可用显存 + 重试
  eok=0
  for attempt in 1 2 3 4 5 6 7 8; do
    wait_gpu 5000
    echo "P2_42_EXTRACT_BEGIN $mk attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
    $PY p2_42_extract_external.py --models "$mk" --device "$DEV" >> "$L/p2_42_extract_$mk.log" 2>&1
    if grep -q "P2_42_CACHE_OK $mk" "$L/p2_42_extract_$mk.log"; then eok=1; break; fi
    echo "P2_42_EXTRACT_RETRY $mk attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
    sleep 120
  done
  [ "$eok" = 1 ] || { echo "P2_42_EXTRACT_FAILED $mk" >> "$L/p2_42_deploy.log"; exit 1; }
  # runner 三臂 FT 显存按模型规模分级（micro 30M~3GB/mega 148M~5GB/giga 650M~12GB/NucleicBERT~8GB）+ 重试
  case "$mk" in
    RiNALMo-micro) rmem=3000;;
    RiNALMo-mega) rmem=5000;;
    RiNALMo-giga) rmem=12000;;
    NucleicBERT) rmem=8000;;
    *) rmem=12000;;
  esac
  rok=0
  for attempt in 1 2 3 4 5 6 7 8; do
    wait_gpu "$rmem"
    echo "P2_42_RUN_BEGIN $mk attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
    $PY p2_42_run_solver.py --model "$mk" --device "$DEV" >> "$L/p2_42_run_$mk.log" 2>&1
    if grep -q "P2_42_MODEL_DONE $mk" "$L/p2_42_run_$mk.log"; then rok=1; break; fi
    echo "P2_42_RUN_RETRY $mk attempt=$attempt $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
    sleep 120
  done
  [ "$rok" = 1 ] || { echo "P2_42_RUN_FAILED $mk" >> "$L/p2_42_deploy.log"; exit 1; }
  echo "P2_42_MODEL_OK $mk $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
done
echo "P2_42_DEPLOY_DONE $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"