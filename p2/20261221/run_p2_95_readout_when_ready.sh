#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/cunyuliu/rna-sc-p2/p2_84_budget_readout/scripts:/home/cunyuliu/rna-sc-p2/p2_84_budget_readout/src:/home/cunyuliu/rna-sc-p2/code_git
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/cunyuliu/rna-sc-p2/venv/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
OUT=$BASE/results/P2_95_seed29_recovered_pair
LOG=$BASE/logs/p2_95_readout.log
PANEL=/home/cunyuliu/rna-sc-p2/p2_92_matched_readout/bprna_new
SRC=/home/cunyuliu/rna-sc-p2/p2_84_budget_readout/src
CORPUS_SHA=bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658
mkdir -p "$OUT/data" "$BASE/logs"
while ! grep -q P2_95_ALL_TRAIN_DONE "$BASE/logs/p2_95_driver.log" 2>/dev/null; do
  sleep 300
done
echo "P2_95_READOUT_START $(date -u +%FT%TZ)" >> "$LOG"
for spec in "2B:RNA-Sc-100M_s29_b2B" "5.9B:RNA-Sc-100M_s29_b59"; do
  budget=${spec%%:*}
  run=${spec#*:}
  if [ -d "$OUT/s29/$budget" ]; then
    echo "P2_95_READOUT_SKIP_EXISTING budget=$budget $(date -u +%FT%TZ)" >> "$LOG"
    continue
  fi
  "$PY" -u /home/cunyuliu/rna-sc-p2/p2_95_seed29_recovered_pair.py \
    --src "$SRC" --base "$BASE" --panel "$PANEL" --out "$OUT" \
    --run-dir "$BASE/runs_p295/$run" --encoder-seed 29 --budget "$budget" \
    --corpus-sha256 "$CORPUS_SHA" >> "$LOG" 2>&1 || {
      echo "P2_95_READOUT_FAILED budget=$budget $(date -u +%FT%TZ)" >> "$LOG"
      exit 1
    }
done
"$PY" -u /home/cunyuliu/rna-sc-p2/analyze_p2_95.py \
  --results "$OUT" \
  --reference "$BASE/results/P2_92_matched_readout/100M/per_sequence_new.csv" \
  --panel-index "$PANEL/panel_index.csv" \
  --output "$OUT/data" >> "$LOG" 2>&1 || {
    echo "P2_95_ANALYSIS_FAILED $(date -u +%FT%TZ)" >> "$LOG"
    exit 1
  }
echo "P2_95_READOUT_ANALYSIS_DONE $(date -u +%FT%TZ)" >> "$LOG"
