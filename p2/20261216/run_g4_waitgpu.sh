#!/bin/bash
# T-P2.65 G4 wait_gpu：G3 完成后 + GPU 空闲（free>=12GB & util<40 持续2轮）顺序跑 4 外部模型零样本。
# llr_env（multimolecule/rna-ft-eval）；OOM 重试；不协调泳道。
cd /home/cunyuliu/rna-sc-p2 || exit 9
LOG=g4_waitgpu.log
PY=/home/cunyuliu/llr_env/bin/python
export PYTHONPATH=/root/rna-ft-eval/pypath:/home/cunyuliu/rna-ft-eval:/home/cunyuliu/rna-sc-p2
export HF_HOME=/root/hf_home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G3SUM=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_65_generalize/rnasc/rnasc_summary.json
ok=0
while true; do
  if [ ! -f "$G3SUM" ]; then sleep 180; continue; fi
  line=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | head -1)
  used=$(echo "$line" | awk -F', ' '{print $1}'); total=$(echo "$line" | awk -F', ' '{print $2}'); util=$(echo "$line" | awk -F', ' '{print $3}')
  free=$((total-used))
  if [ "$free" -ge 12000 ] && [ "$util" -lt 40 ]; then ok=$((ok+1)); else ok=0; fi
  if [ "$ok" -ge 2 ]; then
    for M in RiNALMo-giga RiNALMo-mega RiNALMo-micro NucleicBERT; do
      if [ -f "/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_65_generalize/external/$M/summary.json" ]; then echo "$(date) $M exists skip" >> $LOG; continue; fi
      FOCAL=""; [ "$M" = "RiNALMo-giga" ] && FOCAL="--focal"
      echo "$(date) GPU free=${free} util=${util} -> G4 $M $FOCAL" >> $LOG
      $PY p2_65_zeroshot_external.py --model $M $FOCAL >> g4_run_$M.log 2>&1
      rc=$?
      if [ $rc -ne 0 ] && grep -qiE "out of memory|CUDA error|cudaErrorMemoryAllocation" g4_run_$M.log; then
        echo "$(date) G4 $M OOM rc=$rc -> wait 600s" >> $LOG; sleep 600; ok=0
      elif [ $rc -ne 0 ]; then echo "$(date) G4 $M FAILED rc=$rc (non-OOM)" >> $LOG; fi
    done
    echo "$(date) G4 loop complete" >> $LOG; break
  fi
  sleep 180
done