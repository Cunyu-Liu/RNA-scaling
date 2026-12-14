#!/bin/bash
# P2.42 层A pull watcher (29874): poll deploy log for DEPLOY_DONE, pull per-model summaries + sha256 verify.
set -u
CP=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874
SSH="ssh -o ControlPath=$CP -o ConnectTimeout=20 -p 29874 root@px2-jcy.matpool.com"
SCP="scp -o ControlPath=$CP -o ConnectTimeout=20 -P 29874"
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/results/P2_42_generalize
LOCAL="/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/补证_P2_20261125/results/P2_42_generalize"
ensure_ssh() {
  $SSH "true" 2>/dev/null && return 0
  [ -n "${SSHPASS:-}" ] || return 1
  sshpass -e ssh -fN -o ControlMaster=auto -o ControlPath="$CP" -o ControlPersist=86400 -o StrictHostKeyChecking=accept-new -p 29874 root@px2-jcy.matpool.com 2>/dev/null
  sleep 2; $SSH "true" 2>/dev/null
}
done_flag=""
for i in $(seq 1 720); do
  if ensure_ssh; then
    done_flag=$($SSH "grep -l P2_42_DEPLOY_DONE $BASE/logs/p2_42_deploy.log 2>/dev/null && echo yes" 2>/dev/null | tail -1)
    [ "$done_flag" = "yes" ] && break
    fail=$($SSH "grep -E 'P2_42_EXTRACT_FAILED|P2_42_RUN_FAILED' $BASE/logs/p2_42_deploy.log 2>/dev/null | tail -1" 2>/dev/null)
    [ -n "$fail" ] && { echo "P2_42_DEPLOY_FAILED $fail"; exit 2; }
  fi
  sleep 120
done
[ "$done_flag" = "yes" ] || { echo "P2_42_PULL_TIMEOUT"; exit 1; }
mkdir -p "$LOCAL"
files=$($SSH "ls $R/summary_*.json $R/extraction_summary.json 2>/dev/null" 2>/dev/null)
for rf in $files; do
  f=$(basename "$rf")
  $SCP "root@px2-jcy.matpool.com:$rf" "$LOCAL/$f" || { echo "PULL_SCP_FAIL $f"; exit 1; }
  rsha=$($SSH "sha256sum $rf" | awk '{print $1}')
  lsha=$(shasum -a 256 "$LOCAL/$f" | awk '{print $1}')
  [ "$rsha" = "$lsha" ] || { echo "PULL_SHA_MISMATCH $f"; exit 1; }
done
echo "P2_42_LAYERA_PULLED_SHA_OK"
for f in "$LOCAL"/summary_*.json; do
  /usr/bin/python3 -c "import json;s=json.load(open('$f'));print(s['model'],json.dumps(s['aggregate_test150']),'delta_v15_baseline',round(s['delta_v15_baseline'],4))" 2>/dev/null
done