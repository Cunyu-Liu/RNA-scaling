#!/bin/bash
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
LOG=$BASE/logs/p2_38_interaction_confirm.log
exec 9>/home/cunyuliu/rna-sc-p2/.p2_38.lock
flock -n 9 || { echo P2_38_ALREADY_RUNNING; exit 0; }
mkdir -p "$BASE/logs"
cd /home/cunyuliu/rna-sc-p2 || exit 1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2:/home/cunyuliu/rna-sc-p2/code_git
echo "P2_38_SMOKE_START $(date -u +%FT%TZ)" >> "$LOG"
rm -rf /tmp/p2_38_smoke_out
$PY p2_38_interaction_confirm.py --smoke --out /tmp/p2_38_smoke_out > "$BASE/logs/p2_38_smoke.log" 2>&1
smoke_rc=$?
verdict=$($PY - <<'PYEOF'
import json, pathlib
out = pathlib.Path("/tmp/p2_38_smoke_out")
try:
    s = json.loads((out/"summary.json").read_text())
    cks = list(out.glob("jointmlp_*_seed*.pt"))
    rows = [json.loads(l) for l in (out/"predictions.jsonl").read_text().splitlines() if l.strip()]
    ok = (s["smoke"] is True and len(cks)==12 and len(rows)==4*3*6 and len(s["arms"])==4
          and all(len(s["per_seed_test150"][a])==3 for a in s["arms"]))
    print("SMOKE_VERIFY_OK" if ok else "SMOKE_VERIFY_FAIL")
except Exception as e:
    print("SMOKE_VERIFY_FAIL", repr(e)[:80])
PYEOF
)
echo "P2_38_SMOKE rc=$smoke_rc verdict=$verdict $(date -u +%FT%TZ)" >> "$LOG"
[ "$verdict" = "SMOKE_VERIFY_OK" ] || { echo "P2_38_SMOKE_FAILED_NOT_DEPLOYED" >> "$LOG"; exit 1; }
while true; do
  free=$(/usr/bin/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F", " "{s+=\$1-\$2} END{print s+0}")
  test "${free:-0}" -ge 10000 && break
  sleep 60
done
echo "P2_38_START $(date -u +%FT%TZ) free=$free" >> "$LOG"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY p2_38_interaction_confirm.py --device cuda:0 >> "$LOG" 2>&1
rc=$?
echo "P2_38_EXIT rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
exit $rc