#!/bin/bash
# P2.37 watchdog: every 5 min check driver liveness via pidfile (no pgrep self-match).
# Relaunch idempotent driver if dead and task not complete; exit when summary.json exists.
set -u
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
D=/home/cunyuliu/rna-sc-p2
SUMMARY=$BASE/results/P2_37_trajectory_30M/summary.json
while true; do
  [ -f "$SUMMARY" ] && { echo "P2_37_WATCHDOG_COMPLETE $(date -u +%FT%TZ)"; exit 0; }
  pid=$(cat "$D/.p2_37.pid" 2>/dev/null)
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
    echo "P2_37_WATCHDOG_RELAUNCH $(date -u +%FT%TZ) old_pid=${pid:-none}" >> "$BASE/logs/p2_37_driver.log"
    nohup bash "$D/run_p2_37.sh" >> "$BASE/logs/p2_37_driver.log" 2>&1 &
  fi
  sleep 300
done