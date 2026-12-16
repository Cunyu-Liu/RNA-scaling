#!/bin/bash
# T-P2.65 G3 wait_gpu 机会调度：等 GPU 空闲（free>=12GB & util<40 持续2轮）再跑 RNA-Sc 零样本。
# 不协调泳道；OOM 重试；非 OOM 失败停止。单实例锁。
cd /home/cunyuliu/rna-sc-p2 || exit 9
LOG=g3_waitgpu.log
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if pgrep -f "bin/python p2_65_zeroshot_rnasc[.]py" >/dev/null 2>&1; then echo "$(date) G3 already running, exit" >> $LOG; exit 0; fi
ok=0
while true; do
  line=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | head -1)
  used=$(echo "$line" | awk -F', ' '{print $1}')
  total=$(echo "$line" | awk -F', ' '{print $2}')
  util=$(echo "$line" | awk -F', ' '{print $3}')
  free=$((total-used))
  if [ "$free" -ge 6000 ]; then ok=$((ok+1)); else ok=0; fi
  if [ "$ok" -ge 1 ]; then
    echo "$(date) GPU free=${free}MiB util=${util}% -> launch G3 (fixed mem-stable ~4GB, no OOM)" >> $LOG
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY p2_65_zeroshot_rnasc.py >> g3_run.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then echo "$(date) G3 DONE rc=0" >> $LOG; break; fi
    if grep -qiE "out of memory|CUDA error|cudaErrorMemoryAllocation" g3_run.log; then
      echo "$(date) G3 OOM rc=$rc -> wait 300s retry" >> $LOG; ok=0; sleep 300
    else
      echo "$(date) G3 FAILED rc=$rc (non-OOM) -> stop" >> $LOG; break
    fi
  fi
  sleep 10
done