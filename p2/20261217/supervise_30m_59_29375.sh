#!/bin/bash
set -u
ROOT=/home/cunyuliu/rna-sc-p2
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
REC=$ROOT/data_local/release22_split_8080_recovered.parquet
PY=$ROOT/venv/bin/python
BUDGET=5900000000
LOG=$BASE/logs/P2_81_30M_59_29375_supervisor.log
exec 7>"$BASE/logs/.P2_81_30M_59_29375_supervisor.lock"
flock -n 7 || exit 0

declare -A PIDS
PIDS[17]=""; PIDS[29]=""; PIDS[43]=""
for seed in 17 29 43; do
  pid=$(pgrep -f "rna_sc.train.*RNA-Sc-30M_s${seed}_b59" | head -1 || true)
  [ -z "$pid" ] || PIDS[$seed]=$pid
done

is_done() {
  local seed=$1 manifest=$BASE/runs_q6fact/RNA-Sc-30M_s${seed}_b59/manifest.json
  [ -f "$manifest" ] || return 1
  "$PY" - "$manifest" "$BUDGET" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
raise SystemExit(0 if m.get('status') == 'DONE' and int(m.get('final_nt') or 0) >= int(sys.argv[2]) else 1)
PY
}

start_run() {
  local seed=$1 out=$BASE/runs_q6fact/RNA-Sc-30M_s${seed}_b59 latest=""
  mkdir -p "$out"
  latest=$(find "$out" -maxdepth 1 -name 'ckpt_nt*.pt' -printf '%f %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)
  local resume=""
  [ -z "$latest" ] || resume="--resume-from $latest"
  cd "$ROOT" || exit 1
  nohup env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT:$ROOT/code_git" RNA_SC_SPLIT_8080="$REC" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -m rna_sc.train --model RNA-Sc-30M --seed "$seed" --device 0 --out-dir "$out" \
    --train-parquet "$REC" --budget-nt "$BUDGET" $resume >>"$BASE/logs/P2_81_30M_s${seed}_59_29375.log" 2>&1 7>&- &
  PIDS[$seed]=$!
  echo "$(date -Is) START seed=$seed pid=${PIDS[$seed]} resume=$latest" >>"$LOG"
}

while true; do
  active=0
  for seed in 17 29 43; do
    if is_done "$seed"; then
      if [ -n "${PIDS[$seed]:-}" ]; then echo "$(date -Is) DONE seed=$seed" >>"$LOG"; fi
      PIDS[$seed]=""
      continue
    fi
    active=1
    pid=${PIDS[$seed]:-}
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "$(date -Is) RESTART seed=$seed old_pid=$pid" >>"$LOG"
      PIDS[$seed]=""
    fi
  done
  running_59=0
  for seed in 17 29 43; do [ -z "${PIDS[$seed]:-}" ] || running_59=$((running_59 + 1)); done
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  for seed in 17 29 43; do
    [ "${free_mib:-0}" -ge 6000 ] || break
    [ -z "${PIDS[$seed]:-}" ] || continue
    is_done "$seed" && continue
    if [ "$running_59" -gt 0 ]; then
      two_b=$BASE/runs_q6fact/RNA-Sc-30M_s${seed}_b2B/manifest.json
      [ -f "$two_b" ] || continue
      "$PY" - "$two_b" <<'PY' || continue
import json, sys
m = json.load(open(sys.argv[1]))
raise SystemExit(0 if m.get('status') == 'DONE' and int(m.get('final_nt') or 0) >= 1900122218 else 1)
PY
    fi
    start_run "$seed"
    running_59=$((running_59 + 1))
    free_mib=$((free_mib - 5000))
  done
  [ "$active" -eq 0 ] && { echo "$(date -Is) ALL_DONE" >>"$LOG"; exit 0; }
  sleep 60 7>&-
done
