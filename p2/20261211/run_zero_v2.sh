#!/bin/bash
set -u
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
ROOT=/home/cunyuliu/rna-sc-p2/reciprocal_rna_20261207
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
OUT=$BASE/results/Reciprocal_RNA_LM_20261207/zero_repro
LOG=$BASE/logs/reciprocal_zero_repro_v2.log
LOCK=/home/cunyuliu/rna-sc-p2/.reciprocal_zero_v2.lock
mkdir -p "$OUT" "$BASE/logs"
exec 9>"$LOCK"
flock -n 9 || { echo ALREADY_RUNNING; exit 0; }
while true; do
  free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{s+=\$1-\$2} END{print s+0}")
  test "${free:-0}" -ge 8000 && break
  sleep 60
done
echo "ZERO_V2_START $(date -u +%FT%TZ) free_mib=$free" >> "$LOG"
cd "$ROOT" || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" remote_zero_repro.py --output "$OUT" >> "$LOG" 2>&1
rc=$?
echo "ZERO_V2_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
if [ "$rc" -eq 0 ] && [ -f "$OUT/zero_repro_summary.json" ]; then date -u +%FT%TZ > "$OUT/DONE"; fi
exit $rc
