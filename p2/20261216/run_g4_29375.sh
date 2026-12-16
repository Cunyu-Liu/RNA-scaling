#!/bin/bash
# T-P2.65 G4 @29375：giga 优先（--focal v16）零样本。free>=10GB 内存安全门控（giga FT ~5-6GB）。
# 结果写 NFS external/（两服务器共享）。单实例。OOM 重试。
cd /home/cunyuliu/rna-sc-p2 || exit 9
LOG=g4_29375.log
PY=/home/cunyuliu/llr_env/bin/python
export PYTHONPATH=/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval:/home/cunyuliu/rna-sc-p2
export HF_HOME=/root/hf_home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXT=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_65_generalize/external
if pgrep -f "bin/python p2_65_zeroshot_external[.]py" >/dev/null 2>&1; then echo "$(date) G4 already running, exit" >> $LOG; exit 0; fi
ok=0
while true; do
  line=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | head -1)
  used=$(echo "$line" | awk -F', ' '{print $1}'); total=$(echo "$line" | awk -F', ' '{print $2}'); util=$(echo "$line" | awk -F', ' '{print $3}')
  free=$((total-used))
  if [ "$free" -ge 10000 ]; then ok=$((ok+1)); else ok=0; fi
  if [ "$ok" -ge 1 ]; then
    for M in RiNALMo-giga RiNALMo-mega RiNALMo-micro NucleicBERT; do
      if [ -f "$EXT/$M/summary.json" ]; then echo "$(date) $M exists skip" >> $LOG; continue; fi
      FOCAL=""; [ "$M" = "RiNALMo-giga" ] && FOCAL="--focal"
      echo "$(date) GPU free=${free}MiB util=${util}% -> G4 $M $FOCAL" >> $LOG
      $PY p2_65_zeroshot_external.py --model $M $FOCAL >> g4_run_$M.log 2>&1
      rc=$?
      if [ $rc -ne 0 ] && grep -qiE "out of memory|CUDA error|cudaErrorMemoryAllocation" g4_run_$M.log; then
        echo "$(date) G4 $M OOM rc=$rc -> wait 300s" >> $LOG; sleep 300; ok=0
      elif [ $rc -ne 0 ]; then echo "$(date) G4 $M FAILED rc=$rc (non-OOM)" >> $LOG; fi
    done
    echo "$(date) G4 loop complete" >> $LOG; break
  fi
  sleep 15
done