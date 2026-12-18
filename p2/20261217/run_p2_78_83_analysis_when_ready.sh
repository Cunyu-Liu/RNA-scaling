#!/bin/bash
set -euo pipefail
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
ROOT=/home/cunyuliu/rna-sc-p2
LOG=$BASE/logs/P2_78_waitgpu.log
OUT=$BASE/results/P2_78_probe_solver
while ! grep -q "P2_78_ALL_DONE" "$LOG" 2>/dev/null; do sleep 120; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/cunyuliu/llr_env/bin/python
$PY "$ROOT/p2_78_20261217/p2_78_analysis.py" --root "$OUT" --out "$OUT/analysis"
$PY "$ROOT/p2_83_20261217/p2_83_gap_eight.py" --giga-dir "$OUT/RiNALMo-giga" --out "$BASE/results/P2_83_gap_decomposition"
echo "P2_78_83_ANALYSIS_DONE $(date -Is)" >> "$BASE/logs/P2_78_83_analysis.log"
