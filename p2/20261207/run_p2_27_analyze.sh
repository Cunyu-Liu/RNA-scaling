#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
DIR=$BASE/results/P2_27_solver_v9
LOG=$BASE/logs/p2_27_analysis.log
exec 9>"$BASE/.p227_analysis.lock"
flock -n 9 || { echo "P227_ANALYSIS_ALREADY_RUNNING"; exit 0; }
cd /home/cunyuliu/rna-sc-p2 || exit 1
while true; do
  if [ -f "$DIR/solver_v9_listwise.json" ] && [ -f "$DIR/predictions.jsonl" ]; then
    break
  fi
  sleep 120
done
$PY p2_27_analyze.py --dir "$DIR" > "$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -f "$DIR/p2_27_analysis.json" ] && [ -f "$DIR/p2_27_analysis.md" ]; then
  echo "P227_ANALYSIS_DONE $(date -u +%FT%TZ)"
  exit 0
fi
echo "P227_ANALYSIS_FAILED rc=$rc $(date -u +%FT%TZ)"
exit $rc
