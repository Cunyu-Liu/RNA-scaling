#!/bin/bash
# P2.42 层A 部署驱动（需用户授权重 GPU + 协调 rna-ft-eval 泳道后运行）。
# 对每个外部模型：抽取 P2.28 兼容 cache（冻结前向）→ 通用 runner 三臂（v10/v14/v15，每模型独立冻结老师）。
# fail-closed：任一步失败即停；GPU 空闲等待；结果写共享 NFS（29375 自动可见）。
# 用法（29874）：bash run_p2_42.sh [models逗号分隔，默认全部] [device，默认cuda:0]
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval:/home/cunyuliu/rna-sc-p2
export HF_HOME=/root/hf_home
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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
  echo "P2_42_EXTRACT_BEGIN $mk $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
  wait_gpu 6000
  $PY p2_42_extract_external.py --models "$mk" --device "$DEV" >> "$L/p2_42_extract_$mk.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "P2_42_EXTRACT_FAIL $mk rc=$rc" >> "$L/p2_42_deploy.log"; exit 1; fi
  grep -q "P2_42_CACHE_OK $mk" "$L/p2_42_extract_$mk.log" || { echo "P2_42_EXTRACT_NO_CACHE_OK $mk" >> "$L/p2_42_deploy.log"; exit 1; }
  echo "P2_42_RUN_BEGIN $mk $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
  wait_gpu 8000
  $PY p2_42_run_solver.py --model "$mk" --device "$DEV" >> "$L/p2_42_run_$mk.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "P2_42_RUN_FAIL $mk rc=$rc" >> "$L/p2_42_deploy.log"; exit 1; fi
  grep -q "P2_42_MODEL_DONE $mk" "$L/p2_42_run_$mk.log" || { echo "P2_42_RUN_NO_DONE $mk" >> "$L/p2_42_deploy.log"; exit 1; }
  echo "P2_42_MODEL_OK $mk $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"
done
echo "P2_42_DEPLOY_DONE $(date -u +%FT%TZ)" >> "$L/p2_42_deploy.log"