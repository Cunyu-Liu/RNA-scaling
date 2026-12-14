#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
LOG=$BASE/logs/p2_64_crossfit_pool.log
exec 9>/home/cunyuliu/rna-sc-p2/.p2_64.lock
flock -n 9 || { echo P2_64_ALREADY_RUNNING; exit 0; }
mkdir -p "$BASE/logs"
cd /home/cunyuliu/rna-sc-p2 || exit 1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1  # 逐序列微型算子单线程避免多线程同步开销
echo "P2_64_SMOKE_START $(date -u +%FT%TZ)" >> "$LOG"
rm -rf /tmp/p2_64_smoke_out
$PY p2_64_crossfit_pool.py --smoke --out /tmp/p2_64_smoke_out > "$BASE/logs/p2_64_smoke.log" 2>&1
smoke_rc=$?
verdict=$($PY - <<'PYEOF'
import json, pathlib
out = pathlib.Path("/tmp/p2_64_smoke_out")
try:
    s = json.loads((out/"summary.json").read_text())
    rows = [json.loads(l) for l in (out/"predictions.jsonl").read_text().splitlines() if l.strip()]
    ok = (s["smoke"] is True and len(s["arms"])==2 and len(rows)==2*3*6
          and all(len(s["per_seed_test150"][a])==3 for a in s["arms"]))
    print("SMOKE_VERIFY_OK" if ok else "SMOKE_VERIFY_FAIL")
except Exception as e:
    print("SMOKE_VERIFY_FAIL", repr(e)[:80])
PYEOF
)
echo "P2_64_SMOKE rc=$smoke_rc verdict=$verdict $(date -u +%FT%TZ)" >> "$LOG"
[ "$verdict" = "SMOKE_VERIFY_OK" ] || { echo "P2_64_SMOKE_FAILED_NOT_DEPLOYED" >> "$LOG"; exit 1; }
ok=0
for attempt in 1 2 3 4 5 6 7 8; do
  while true; do
    free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{s+=\$1-\$2} END{print s+0}")
    test "${free:-0}" -ge 10000 && break
    sleep 60
  done
  echo "P2_64_START attempt=$attempt $(date -u +%FT%TZ) free=$free" >> "$LOG"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY p2_64_crossfit_pool.py --device cuda:0 >> "$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -q "P2_64_DONE" "$LOG"; then ok=1; break; fi
  echo "P2_64_RETRY attempt=$attempt rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
  sleep 120
done
[ "$ok" = 1 ] || { echo "P2_64_FAILED_ALL_ATTEMPTS" >> "$LOG"; exit 1; }
echo "P2_64_EXIT rc=0 $(date -u +%FT%TZ)" >> "$LOG"
exit 0