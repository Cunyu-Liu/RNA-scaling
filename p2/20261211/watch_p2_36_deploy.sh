#!/bin/bash
# P2.36 smoke watcher: wait for remote smoke to finish, verify fail-closed gates,
# then deploy and launch the formal runner on 29874. Never deploys on verification failure.
set -u
SSH="ssh -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -p 29874 root@px2-jcy.matpool.com"
SCP="scp -o ControlPath=$HOME/.ssh/controlmasters/matpool2-root@px2-jcy.matpool.com-29874 -P 29874"
LOCAL_STAGE="/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/补证_P2_20261125/staging"
for i in $(seq 1 90); do
  alive=$($SSH 'ps aux | grep "venv-core/bin/python p2_36" | grep -v grep | wc -l' 2>/dev/null)
  has=$($SSH 'test -f /tmp/p2_36_smoke_out/summary.json && echo yes' 2>/dev/null)
  if [ "$has" = "yes" ] && [ "${alive:-1}" = "0" ]; then break; fi
  sleep 120
done
verdict=$($SSH 'cd /home/cunyuliu/rna-sc-p2 && venv-core/bin/python - <<PYEOF
import json, pathlib
out = pathlib.Path("/tmp/p2_36_smoke_out")
s = json.loads((out/"summary.json").read_text())
cks = list(out.glob("jointmlp_*_seed*.pt"))
rows = [json.loads(l) for l in (out/"predictions.jsonl").read_text().splitlines() if l.strip()]
ok = (s["smoke"] is True and s["gates"]["repro_R1K10_all_seeds"] and len(cks)==12
      and len(rows)==4*3*6 and len(s["arms"])==4
      and all(len(s["per_seed_test150"][a])==3 for a in s["arms"]))
print("SMOKE_VERIFY_OK" if ok else "SMOKE_VERIFY_FAIL")
PYEOF' 2>/dev/null)
echo "WATCH verdict=$verdict"
if [ "$verdict" != "SMOKE_VERIFY_OK" ]; then echo "WATCH_NOT_DEPLOYED"; exit 1; fi
$SCP "$LOCAL_STAGE/run_p2_36.sh" root@px2-jcy.matpool.com:/home/cunyuliu/rna-sc-p2/run_p2_36.sh || exit 1
$SSH 'cd /home/cunyuliu/rna-sc-p2 && bash -n run_p2_36.sh && nohup bash /home/cunyuliu/rna-sc-p2/run_p2_36.sh </dev/null >> /teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs/p2_36_runner.log 2>&1 & sleep 2; echo LAUNCHED; cat /teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs/p2_36_solver_v11.log 2>/dev/null | tail -2'
echo "WATCH_DEPLOYED"