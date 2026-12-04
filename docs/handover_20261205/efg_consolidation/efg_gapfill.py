#!/usr/bin/env python3
"""Fill authoritative Phase C gaps from server artifacts or local Docs/Disk volumes.
Input: /tmp/efg_missing_rids.json + /tmp/efg_local_inventory.json + releases.jsonl.
Output: /tmp/efg_gapfill_done marker. Does NOT delete local sources."""
import json, os, subprocess, time, threading, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
DOCS=Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_微调策略评测/最终投稿交付_20261124/remote_checkpoint_archive_efg_20261130")
DISK=Path("/Volumes/orico-disc/rna_ft_eval_efg_checkpoint_archive_20261130")
BASE="/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/efg_archive_consolidated_20261203"
HOST="root@px2-jcy.matpool.com"; PORT="29874"
SOCK=str(Path.home()/".ssh/controlmasters/efg-up-%r@%h-%p")
SSH=["ssh","-o",f"ControlPath={SOCK}","-p",PORT,HOST]
RSH=f"ssh -o ControlPath={SOCK} -p {PORT}"
accepted={rid for rid,v in json.load(open("/tmp/efg_acceptance.json")).get("accepted",{}).items() if isinstance(v,dict) and v.get("proof_status")=="proof_accepted"}
missing=json.load(open("/tmp/efg_missing_rids.json"))
local=json.load(open("/tmp/efg_local_inventory.json"))
rel={}
for line in open(DOCS/"releases.jsonl"):
    try: r=json.loads(line)
    except: continue
    rel.setdefault(r["rid"],[]).append(r)
lock=threading.Lock(); stats={"done":0,"fail":0,"server_copy":0,"local_upload":0}
LOG=Path("/tmp/efg_gapfill.log")
def log(m):
    with lock:
        with open(LOG,"a") as f: f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {m}\n")
def remote(cmd,timeout=600):
    r=subprocess.run(SSH+[cmd],capture_output=True,text=True,timeout=timeout)
    return r.returncode,r.stdout.strip()
def sha_local(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<22),b""): h.update(c)
    return h.hexdigest()
def one(rid):
    rs=rel.get(rid,[])
    slim=next((r for r in rs if r["mode"]=="lora_slim"),None)
    full=next((r for r in rs if r["mode"]!="lora_slim"),None)
    # skip if a valid consolidated copy already exists (idempotent restart)
    for vol in ("docs_vol", "disk_vol", "overflow_server2"):
        for sub in ("full/best.ckpt", "best.ckpt", "slim/slim.ckpt"):
            rc, out = remote(f"if [ -f {BASE}/{vol}/{rid}/{sub} ]; then sha256sum {BASE}/{vol}/{rid}/{sub} | cut -d' ' -f1; fi")
            want = slim["slim_sha256"] if slim else (full["source_sha256"] if full else None)
            if out and out == want:
                with lock: stats["done"] += 1
                log(f"SKIP_VALID {rid}"); return True
    # server artifacts copy for full cells
    if full:
        want=full["source_sha256"]
        rc,out=remote(f"if [ -f /teams/HoulabData_1788502323/liucunyu/rna-ft-eval/artifacts/{rid}/best.ckpt ]; then sha256sum /teams/HoulabData_1788502323/liucunyu/rna-ft-eval/artifacts/{rid}/best.ckpt | cut -d' ' -f1; fi")
        if out==want:
            rc,out=remote(f"mkdir -p {BASE}/docs_vol/{rid}/full && cp /teams/HoulabData_1788502323/liucunyu/rna-ft-eval/artifacts/{rid}/best.ckpt {BASE}/docs_vol/{rid}/full/best.ckpt.part && sha256sum {BASE}/docs_vol/{rid}/full/best.ckpt.part | cut -d' ' -f1")
            if out==want:
                remote(f"mv {BASE}/docs_vol/{rid}/full/best.ckpt.part {BASE}/docs_vol/{rid}/full/best.ckpt")
                if rid in accepted:
                    remote(f"rm -f /teams/HoulabData_1788502323/liucunyu/rna-ft-eval/artifacts/{rid}/best.ckpt")
                    log(f"DEDUP_ACCEPTED {rid}")
                with lock: stats["done"]+=1; stats["server_copy"]+=1
                log(f"SERVER_COPY {rid}"); return True
    # local source search
    src=None; vol=None
    for label,root in (("docs",DOCS),("disk",DISK)):
        d=root/rid
        if not d.is_dir(): continue
        if slim and (d/"slim/slim.ckpt").is_file(): src=d; vol=f"{label}_vol"; break
        if full and (d/"full/best.ckpt").is_file(): src=d; vol=f"{label}_vol"; break
    if src is None:
        with lock: stats["fail"]+=1
        log(f"NO_LOCAL_SOURCE {rid}"); return False
    files=[p for p in src.rglob("*") if p.is_file() and not p.name.startswith("._")]
    dirs={str(p.parent.relative_to(src)) for p in files}
    mk=" ".join(f"'{BASE}/{vol}/{rid}/{d}'" for d in sorted(dirs) if d!=".")
    remote(f"mkdir -p '{BASE}/{vol}/{rid}' {mk}")
    for p in files:
        rp=p.relative_to(src); dest=f"{HOST}:{BASE}/{vol}/{rid}/{rp}"
        for a in range(8):
            try:
                r=subprocess.run(["rsync","--partial","--append","--timeout=300","-e",RSH,str(p),dest],capture_output=True,text=True,timeout=7200)
                if r.returncode==0: break
            except subprocess.TimeoutExpired: pass
            time.sleep(30*(a+1))
        else:
            with lock: stats["fail"]+=1
            log(f"UPLOAD_FAIL {rid}/{rp.name}"); return False
    with lock: stats["done"]+=1; stats["local_upload"]+=1
    log(f"LOCAL_UPLOAD {rid} -> {vol}")
    return True
log(f"START gapfill missing={len(missing)}")
with ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(one,missing))
msg=f"GAPFILL_DONE done={stats['done']} fail={stats['fail']} server_copy={stats['server_copy']} local_upload={stats['local_upload']} total={len(missing)}"
log(msg); Path("/tmp/efg_gapfill_done").write_text(msg+"\n"); print(msg)