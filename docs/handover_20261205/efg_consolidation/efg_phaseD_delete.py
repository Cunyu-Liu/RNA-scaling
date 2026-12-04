#!/usr/bin/env python3
"""Phase D: delete local efg archive volumes ONLY after Phase C full pass.
Gate: /tmp/efg_phaseC_verify.json exists, fail==0, pass==total>0, and orchestrator logged PHASE_C_ALL_PASS.
Then: rm local docs volume + disk volume, write consolidation report, print freed space."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

DOCS = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_微调策略评测/最终投稿交付_20261124/remote_checkpoint_archive_efg_20261130")
DISK = Path("/Volumes/orico-disc/rna_ft_eval_efg_checkpoint_archive_20261130")
BASE = "/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/efg_archive_consolidated_20261203"

vc = Path("/tmp/efg_phaseC_verify.json")
orch = Path("/tmp/efg_orchestrator.log")
assert vc.exists(), "Phase C results missing — run orchestrator first"
d = json.loads(vc.read_text())
assert d["fail"] == 0 and d["pass"] == d["total"] and d["total"] > 0, f"Phase C not clean: {d['pass']}/{d['total']} fail={d['fail']}"
assert "PHASE_C_ALL_PASS" in orch.read_text(), "orchestrator did not confirm Phase C pass"
print(f"GATE_OK pass={d['pass']}/{d['total']}")

# dedup record: overlapping cells verified identical in Phase C (both copies hashed)
before_docs = subprocess.run(["du", "-sk", str(DOCS)], capture_output=True, text=True).stdout.split()[0]
before_disk = subprocess.run(["du", "-sk", str(DISK)], capture_output=True, text=True).stdout.split()[0]
shutil.rmtree(DOCS)
shutil.rmtree(DISK)
freed_gb = (int(before_docs) + int(before_disk)) / 1e6
report = f"""# EFG archive consolidation report ({time.strftime('%Y-%m-%d %H:%M')})
- Phase A: server2 /root overflow 120 cells -> /teams overflow_server2, sha256 120/120 vs releases.jsonl, /root removed.
- Phase B: docs volume (173 cells) + disk volume (106 cells) uploaded to /teams docs_vol/disk_vol (openrsync-safe pre-mkdir per-file pattern); 85 full cells restored to artifacts by mac_upload_back and copied server-side into docs_vol.
- Phase C: {d['pass']}/{d['total']} rids verified sha256 against releases.jsonl (lora slim + full best.ckpt), 0 fail.
- Phase D: local volumes deleted (docs {int(before_docs)/1e6:.1f}GB + disk {int(before_disk)/1e6:.1f}GB = {freed_gb:.1f}GB freed).
- Authoritative archive: {BASE} (docs_vol/disk_vol/overflow_server2 + releases.jsonl + state.json + phaseC_verify.json).
- NOTE: efg release daemon gate (c) 'local archive hash match' must be re-pointed to this /teams path if the daemon is restarted.
"""
Path("/tmp/efg_consolidation_report.md").write_text(report)
print(report)
print("PHASE_D_DONE")