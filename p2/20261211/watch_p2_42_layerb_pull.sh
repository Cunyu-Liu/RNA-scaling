#!/bin/bash
# P2.42 层B pull watcher (29874): poll layerb_zeroshot_summary.json, scp+sha256 verify, print verdict.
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
has=""
for i in $(seq 1 720); do
  if ensure_ssh; then
    has=$($SSH "test -f $R/layerb_zeroshot_summary.json && echo yes" 2>/dev/null)
    [ "$has" = "yes" ] && break
    alive=$($SSH "pgrep -f 'venv-core/bin/python p2_42_layerb_zeroshot[.]py' | wc -l" 2>/dev/null)
    fail=$($SSH "grep P2_42_LAYERB_FAILED $BASE/logs/p2_42_layerb.log 2>/dev/null | tail -1" 2>/dev/null)
    [ -n "$fail" ] && { echo "P2_42_LAYERB_FAILED"; exit 2; }
  fi
  sleep 120
done
[ "$has" = "yes" ] || { echo "P2_42_LAYERB_TIMEOUT"; exit 1; }
mkdir -p "$LOCAL"
$SCP "root@px2-jcy.matpool.com:$R/layerb_zeroshot_summary.json" "$LOCAL/layerb_zeroshot_summary.json" || { echo "PULL_SCP_FAIL"; exit 1; }
rsha=$($SSH "sha256sum $R/layerb_zeroshot_summary.json" | awk '{print $1}')
lsha=$(shasum -a 256 "$LOCAL/layerb_zeroshot_summary.json" | awk '{print $1}')
[ "$rsha" = "$lsha" ] || { echo "PULL_SHA_MISMATCH"; exit 1; }
echo "P2_42_LAYERB_PULLED_SHA_OK $(cat "$LOCAL/layerb_zeroshot_summary.json")"