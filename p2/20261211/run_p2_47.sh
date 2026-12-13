#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
LOG=$BASE/logs/p2_47_ensemble.log
exec 9>/home/cunyuliu/rna-sc-p2/.p2_47.lock
flock -n 9 || { echo P2_47_ALREADY_RUNNING; exit 0; }
mkdir -p "$BASE/logs"
cd /home/cunyuliu/rna-sc-p2 || exit 1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
echo "P2_47_SMOKE_START $(date -u +%FT%TZ)" >> "$LOG"
rm -rf /tmp/p2_47_smoke_out
$PY p2_47_ensemble.py --smoke --out /tmp/p2_47_smoke_out > "$BASE/logs/p2_47_smoke.log" 2>&1
smoke_rc=$?
verdict=$($PY - <<'PYEOF'
import json, pathlib
out = pathlib.Path("/tmp/p2_47_smoke_out")
try:
    s = json.loads((out/"summary.json").read_text())
    rows = [json.loads(l) for l in (out/"predictions.jsonl").read_text().splitlines() if l.strip()]
    ok = (s["smoke"] is True and "ensemble_test150" in s and len(rows)>0 and len(s["member_checkpoints"])==3)
    print("SMOKE_VERIFY_OK" if ok else "SMOKE_VERIFY_FAIL")
except Exception as e:
    print("SMOKE_VERIFY_FAIL", repr(e)[:80])
PYEOF
)
echo "P2_47_SMOKE rc=$smoke_rc verdict=$verdict $(date -u +%FT%TZ)" >> "$LOG"
[ "$verdict" = "SMOKE_VERIFY_OK" ] || { echo "P2_47_SMOKE_FAILED_NOT_DEPLOYED" >> "$LOG"; exit 1; }
while true; do
  free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{s+=\$1-\$2} END{print s+0}")
  test "${free:-0}" -ge 8000 && break
  sleep 60
done
echo "P2_47_START $(date -u +%FT%TZ) free=$free" >> "$LOG"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY p2_47_ensemble.py --device cuda:0 >> "$LOG" 2>&1
rc=$?
echo "P2_47_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
exit $rc