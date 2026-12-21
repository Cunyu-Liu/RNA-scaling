#!/bin/bash
set -u
ROOT=/home/cunyuliu/rna-sc-p2
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
PY=$ROOT/venv/bin/python
LOG=$BASE/logs/P2_81_82_29874_recovery.log

while true; do
  if "$PY" - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
  then
    if ! pgrep -f 'run_p2_81_82_after_p80.sh' >/dev/null; then
      echo "$(date -Is) CUDA_RECOVERED restarting queue" >>"$LOG"
      nohup "$ROOT/p2_81_82_20261217/run_p2_81_82_after_p80.sh" >>"$BASE/logs/P2_81_82_train_queue_resumed.stdout" 2>&1 &
      echo "$(date -Is) QUEUE_PID=$!" >>"$LOG"
    fi
    exit 0
  fi
  echo "$(date -Is) CUDA_UNAVAILABLE" >>"$LOG"
  sleep 120
done
