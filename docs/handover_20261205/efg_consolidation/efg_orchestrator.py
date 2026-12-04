#!/usr/bin/env python3
"""Orchestrator: wait Phase A drain + parallel upload + mac_upload_back(85) ->
server-side fill of 85 cells into consolidated/docs_vol -> small-json upload ->
Phase C verify -> report. Does NOT delete local volumes (human-reviewed Phase D)."""
import json, os, subprocess, time, sys
from pathlib import Path

BASE = "/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/efg_archive_consolidated_20261203"
DOCS = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_微调策略评测/最终投稿交付_20261124/remote_checkpoint_archive_efg_20261130")
PORT = "29874"; HOST = "root@px2-jcy.matpool.com"
LOG = Path("/tmp/efg_orchestrator.log")
INV = json.load(open("/tmp/mac_full_inventory.json"))

def log(m):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {m}\n")

def sshx(cmd, timeout=1800):
    r = subprocess.run(["ssh", "-o", f"ControlPath={Path.home()}/.ssh/controlmasters/matpool2-%r@%h-%p", "-p", PORT, HOST, cmd], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr

def wait_file_marker(path, marker, interval=120):
    while True:
        try:
            if marker in Path(path).read_text():
                return True
        except FileNotFoundError:
            pass
        time.sleep(interval)

log("ORCH_START")
# 1. Phase A
wait_file_marker("/tmp/efg_phaseA_remote.log", "DRAIN_VERIFIED_AND_ROOT_REMOVED") if False else None
while True:
    rc, out, _ = sshx(f"cat {BASE}/phaseA.log 2>/dev/null")
    if "DRAIN_VERIFIED_AND_ROOT_REMOVED" in out:
        log("PHASE_A_OK"); break
    if "VERIFY_FAILED" in out or "CP_FAILED" in out:
        log("PHASE_A_FAILED — abort, keep everything"); sys.exit(2)
    time.sleep(120)
# 2. parallel upload
while True:
    try:
        t = Path("/tmp/efg_parallel_upload.log").read_text()
        if "PARALLEL_UPLOAD_DONE" in t:
            line = [l for l in t.splitlines() if "PARALLEL_UPLOAD_DONE" in l][-1]
            log("PARALLEL_UPLOAD: " + line)
            if "fail=0" not in line:
                log("PARALLEL_UPLOAD_HAS_FAILURES — abort before deletion"); sys.exit(3)
            break
    except FileNotFoundError:
        pass
    time.sleep(120)
# 3. wait for authoritative Phase C gap-fill marker (written by efg_gapfill.py)
while True:
    try:
        t = Path("/tmp/efg_gapfill_done").read_text()
        log("GAPFILL: " + t.strip())
        if "fail=0" not in t:
            log("GAPFILL_HAS_FAILURES — abort before deletion"); sys.exit(6)
        break
    except FileNotFoundError:
        time.sleep(120)
# 4. server-side fill: artifacts/<rid>/best.ckpt -> consolidated/docs_vol/<rid>/full/best.ckpt
rids = [i["rid"] for i in INV]
script = "import json,os,shutil,hashlib,sys\n"
script += "inv=json.load(open('/tmp/efg_inv85.json'))\n"
script += f"base='{BASE}'\n"
script += """
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<22),b''): h.update(c)
    return h.hexdigest()
ok=bad=0
for it in inv:
    rid=it['rid']; want=it['sha256']
    src=f'/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/artifacts/{rid}/best.ckpt'
    dst=f'{base}/docs_vol/{rid}/full/best.ckpt'
    if os.path.isfile(dst) and sha(dst)==want: ok+=1; continue
    if not os.path.isfile(src): print('MISSING_SRC',rid); bad+=1; continue
    os.makedirs(os.path.dirname(dst),exist_ok=True)
    shutil.copyfile(src,dst+'.part')
    if sha(dst+'.part')==want: os.replace(dst+'.part',dst); ok+=1
    else: os.remove(dst+'.part'); print('SHA_BAD',rid); bad+=1
print(f'FILL85 ok={ok} bad={bad}')
sys.exit(0 if bad==0 else 2)
"""
subprocess.run(["scp", "-o", f"ControlPath={Path.home()}/.ssh/controlmasters/matpool2-%r@%h-%p", "-P", PORT, "/tmp/mac_full_inventory.json", f"{HOST}:/tmp/efg_inv85.json"], check=True)
Path("/tmp/efg_fill85.py").write_text(script)
subprocess.run(["scp", "-o", f"ControlPath={Path.home()}/.ssh/controlmasters/matpool2-%r@%h-%p", "-P", PORT, "/tmp/efg_fill85.py", f"{HOST}:/tmp/efg_fill85.py"], check=True)
rc, out, err = sshx("/home/cunyuliu/rna-sc-p2/venv-core/bin/python /tmp/efg_fill85.py", timeout=7200)
log("FILL85: " + out.strip() + err.strip()[-200:])
if rc != 0:
    log("FILL85_FAILED — abort before deletion"); sys.exit(5)
# 5. small jsons for the 85 cells (manifest/release/verification) from Mac
rsh = f"ssh -o ControlPath={Path.home()}/.ssh/controlmasters/matpool2-%r@%h-%p -p {PORT}"
for it in INV:
    rid = it["rid"]
    src = DOCS / rid
    if src.is_dir():
        subprocess.run(["rsync", "-a", "--exclude=best.ckpt", "--exclude=._*", "-e", rsh,
                        str(src) + "/", f"{HOST}:{BASE}/docs_vol/{rid}/"], capture_output=True)
log("SMALL_JSONS_SYNCED")
# 6. Phase C
rc, out, err = sshx(f"/home/cunyuliu/rna-sc-p2/venv-core/bin/python {BASE}/efg_phaseC_verify.py", timeout=7200)
log("PHASE_C: " + out.strip()[:2000])
subprocess.run(["scp", "-o", f"ControlPath={Path.home()}/.ssh/controlmasters/matpool2-%r@%h-%p", "-P", PORT, f"{HOST}:{BASE}/phaseC_verify.json", "/tmp/efg_phaseC_verify.json"], capture_output=True)
if rc == 0:
    log("PHASE_C_ALL_PASS — ready for human-reviewed Phase D (local deletion)")
else:
    log(f"PHASE_C_FAILURES rc={rc} — DO NOT delete local volumes")
log("ORCH_EXIT")