#!/bin/bash
# P2.64 pull watcher: wait for formal summary, sha256-verify, pull small files.
set -u
SSH="ssh -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -p 29874 root@px2-jcy.matpool.com"
SCP="scp -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -P 29874"
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/results/P2_64_crossfit_pool
LOCAL="/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/补证_P2_20261125/results/P2_64_crossfit_pool"
for i in $(seq 1 360); do
  st=$($SSH "test -f $R/summary.json && echo yes; ps aux | grep 'venv-core/bin/python p2_64' | grep -v grep | wc -l" 2>/dev/null)
  has=$(echo "$st" | sed -n 1p)
  alive=$(echo "$st" | sed -n 2p)
  if [ "$has" = "yes" ] && [ "${alive:-1}" = "0" ]; then break; fi
  if [ "$has" != "yes" ] && [ "${alive:-1}" = "0" ] && [ "$i" -gt 5 ]; then echo "P2_64_PROC_DEAD_NO_SUMMARY"; exit 2; fi
  sleep 120
done
[ "$has" = "yes" ] || { echo "PULL_TIMEOUT_NO_SUMMARY"; exit 1; }
mkdir -p "$LOCAL"
files="summary.json predictions.jsonl freeze_manifest.json provenance.json"
for f in $files; do
  $SCP "root@px2-jcy.matpool.com:$R/$f" "$LOCAL/$f" || { echo "PULL_SCP_FAIL $f"; exit 1; }
done
for f in $files; do
  rsha=$($SSH "sha256sum $R/$f" | awk '{print $1}')
  lsha=$(shasum -a 256 "$LOCAL/$f" | awk '{print $1}')
  [ "$rsha" = "$lsha" ] || { echo "PULL_SHA_MISMATCH $f"; exit 1; }
done
verdict=$(/usr/bin/python3 -c "import json;s=json.load(open('$LOCAL/summary.json'));print(json.dumps({'pass':s['pass'],'crossfit_f1':s['aggregate_test150']['FT_crossfit']['f1']['mean'],'insample_f1':s['aggregate_test150']['FT_insample']['f1']['mean'],'delta':s['paired_bootstrap_test150']['delta_crossfit_insample']['mean_delta'],'ci':s['paired_bootstrap_test150']['delta_crossfit_insample']['ci95'],'crossfit_stack':s['aggregate_test150_stack']['FT_crossfit']['f1']['mean'],'gates':s['gates']}))" 2>/dev/null)
echo "P2_64_PULLED_SHA_OK $verdict"