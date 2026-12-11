#!/bin/bash
# P2.36 pull watcher: wait for formal run summary on shared path, sha256-verify, pull to local.
set -u
SSH="ssh -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -p 29874 root@px2-jcy.matpool.com"
SCP="scp -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -P 29874"
BASE=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2
R=$BASE/results/P2_38_interaction_confirm
LOCAL="/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/补证_P2_20261125/results/P2_38_interaction_confirm"
for i in $(seq 1 240); do
  st=$($SSH "test -f $R/summary.json && echo yes; ps aux | grep 'venv-core/bin/python p2_38' | grep -v grep | wc -l" 2>/dev/null)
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
# checkpoints (12 small files)
$SCP "root@px2-jcy.matpool.com:$R/jointmlp_*_seed*.pt" "$LOCAL/" || { echo "PULL_CKPT_FAIL"; exit 1; }
verdict=$($SSH "cd /home/cunyuliu/rna-sc-p2 && venv-core/bin/python -c \"import json;s=json.load(open('$R/summary.json'));print(json.dumps({'pass':s['pass'],'candidate':s['candidate_arm_prespecified'],'interaction':s['paired_bootstrap_test150']['delta_interaction']['mean_delta'],'interaction_ci':s['paired_bootstrap_test150']['delta_interaction']['ci95'],'R1K10_mean':s['aggregate_test150']['R1K10']['f1']['mean'],'gates':s['gates']}))\"" 2>/dev/null)
echo "P2_38_PULLED_SHA_OK $verdict"