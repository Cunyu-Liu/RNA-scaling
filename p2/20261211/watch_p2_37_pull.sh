#!/bin/bash
# P2.37 pull watcher (29375): poll shared-NFS summary.json+provenance.json every 10 min.
# On completion: scp summary/provenance/trajectory + sha256 verify, print verdict, exit 0.
# Stall alert: all of train/probe/driver logs stale >3h -> exit 2. SSH master down 6 cycles -> exit 3.
# Master fallback uses SSHPASS env (sshpass -e); no credential is stored in this file.
set -u
CP=$HOME/.ssh/controlmasters/matpool-root@px2-jcy.matpool.com-29375
SSH="ssh -o ControlPath=$CP -o ConnectTimeout=20 -p 29375 root@px2-jcy.matpool.com"
SCP="scp -o ControlPath=$CP -o ConnectTimeout=20 -P 29375"
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/results/P2_37_trajectory_30M
LOCAL="/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/补证_P2_20261125/results/P2_37_trajectory_30M"
ensure_ssh() {
  $SSH "true" 2>/dev/null && return 0
  [ -n "${SSHPASS:-}" ] || return 1
  sshpass -e ssh -fN -o ControlMaster=auto -o ControlPath="$CP" -o ControlPersist=86400 -o StrictHostKeyChecking=accept-new -p 29375 root@px2-jcy.matpool.com 2>/dev/null
  sleep 2
  $SSH "true" 2>/dev/null
}
sshfail=0
has=""
for i in $(seq 1 432); do
  if ensure_ssh; then
    sshfail=0
    st=$($SSH "test -f $R/summary.json && test -f $R/provenance.json && echo yes; stat -c %Y $BASE/logs/p2_37_train.log $BASE/logs/p2_37_probe.log $BASE/logs/p2_37_driver.log 2>/dev/null | sort -n | tail -1; date +%s" 2>/dev/null)
    has=$(echo "$st" | sed -n 1p)
    mt=$(echo "$st" | sed -n 2p)
    now=$(echo "$st" | sed -n 3p)
    if [ "$has" = "yes" ]; then break; fi
    if [ -n "$mt" ] && [ -n "$now" ] && [ $((now - mt)) -gt 10800 ]; then
      echo "P2_37_STALL_ALERT logs stale $(( (now - mt) / 60 )) min at iter $i"; exit 2
    fi
  else
    sshfail=$((sshfail + 1))
    echo "P2_37_SSH_DOWN iter $i fail=$sshfail"
    [ "$sshfail" -ge 6 ] && { echo "P2_37_SSH_MASTER_DOWN"; exit 3; }
  fi
  sleep 600
done
[ "$has" = "yes" ] || { echo "P2_37_PULL_TIMEOUT_NO_SUMMARY"; exit 1; }
mkdir -p "$LOCAL"
for f in summary.json provenance.json trajectory.jsonl; do
  $SCP "root@px2-jcy.matpool.com:$R/$f" "$LOCAL/$f" || { echo "PULL_SCP_FAIL $f"; exit 1; }
done
for f in summary.json provenance.json trajectory.jsonl; do
  rsha=$($SSH "sha256sum $R/$f" | awk '{print $1}')
  lsha=$(shasum -a 256 "$LOCAL/$f" | awk '{print $1}')
  [ "$rsha" = "$lsha" ] || { echo "PULL_SHA_MISMATCH $f"; exit 1; }
done
verdict=$(/usr/bin/python3 -c "import json;s=json.load(open('$LOCAL/summary.json'));print(json.dumps({'status':s['status'],'family_peak':s['family_peak'],'family_terminal_f1':s['family_terminal_f1'],'random_terminal_f1':s['random_terminal_f1'],'pattern_gates':s['pattern_gates'],'n_ckpts':s['n_ckpts']}))" 2>/dev/null)
echo "P2_37_PULLED_SHA_OK $verdict"