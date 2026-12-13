#!/bin/bash
# P2.61 pull watcher: wait for formal summary, sha256-verify, pull small files + new FT20F4 ckpts (for validator sha).
set -u
SSH="ssh -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -p 29874 root@px2-jcy.matpool.com"
SCP="scp -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -P 29874"
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/results/P2_61_focal_gamma4_stack
LOCAL="/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/补证_P2_20261125/results/P2_61_focal_gamma4_stack"
for i in $(seq 1 240); do
  st=$($SSH "test -f $R/summary.json && echo yes; ps aux | grep 'venv-core/bin/python p2_61' | grep -v grep | wc -l" 2>/dev/null)
  has=$(echo "$st" | sed -n 1p)
  alive=$(echo "$st" | sed -n 2p)
  if [ "$has" = "yes" ] && [ "${alive:-1}" = "0" ]; then break; fi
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
# pull new FT20F4 ckpts for validator sha check (large, background-friendly)
for s in 2701 2702 2703; do
  f="finetune_FT20F4_seed$s.pt"
  $SCP "root@px2-jcy.matpool.com:$R/$f" "$LOCAL/$f" || { echo "PULL_SCP_FAIL $f"; exit 1; }
  rsha=$($SSH "sha256sum $R/$f" | awk '{print $1}')
  lsha=$(shasum -a 256 "$LOCAL/$f" | awk '{print $1}')
  [ "$rsha" = "$lsha" ] || { echo "PULL_SHA_MISMATCH $f"; exit 1; }
done
verdict=$($SSH "cd /home/cunyuliu/rna-sc-p2 && venv-core/bin/python -c \"import json;s=json.load(open('$R/summary.json'));print(json.dumps({'pass':s['pass'],'FT20F4stack_f1':s['aggregate_test150']['FT20F4stack']['f1']['mean'],'FTv15_f1':s['aggregate_test150']['FTv15']['f1']['mean'],'delta_FT20F4stack_FTv15':s['paired_bootstrap_test150']['delta_FT20F4stack_FTv15']['mean_delta'],'gates':s['gates']}))\"" 2>/dev/null)
echo "P2_61_PULLED_SHA_OK $verdict"