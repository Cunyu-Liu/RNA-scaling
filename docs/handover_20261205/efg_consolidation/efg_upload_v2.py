#!/usr/bin/env python3
"""efg consolidation uploader v2 — proven mac_upload_back pattern:
ssh pre-mkdir + per-file rsync (openrsync-safe, no -a), master socket, resume --append.
Cells: docs volume minus inv85 + all disk volume cells. Does NOT delete Mac sources."""
import json, os, subprocess, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

DOCS = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_微调策略评测/最终投稿交付_20261124/remote_checkpoint_archive_efg_20261130")
DISK = Path("/Volumes/orico-disc/rna_ft_eval_efg_checkpoint_archive_20261130")
BASE = "/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/efg_archive_consolidated_20261203"
PORT = "29874"; HOST = "root@px2-jcy.matpool.com"
SOCK = str(Path.home() / ".ssh" / "controlmasters" / "efg-up-%r@%h-%p")
SSH = ["ssh", "-o", f"ControlPath={SOCK}", "-p", PORT, HOST]
RSH = f"ssh -o ControlPath={SOCK} -p {PORT}"
WORKERS = 6
LOG = Path("/tmp/efg_parallel_upload.log")
_lock = threading.RLock()
stats = {"done": 0, "fail": 0}
inv85 = {r["rid"] for r in json.load(open("/tmp/mac_full_inventory.json"))}

jobs = []
for d in sorted(DOCS.iterdir()):
    if d.is_dir() and d.name.startswith("ft_") and d.name not in inv85:
        jobs.append((d, "docs_vol"))
for d in sorted(DISK.iterdir()):
    if d.is_dir() and d.name.startswith("ft_"):
        jobs.append((d, "disk_vol"))

def log(msg):
    with _lock:
        with open(LOG, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")

def remote(cmd, timeout=120):
    for a in range(4):
        try:
            r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
            if r.returncode == 0:
                return r.stdout
        except subprocess.TimeoutExpired:
            pass
        time.sleep(10 * (a + 1))
    return None

def upload_cell(job):
    src, vol = job
    rid = src.name
    dstbase = f"{BASE}/{vol}/{rid}"
    files = [p for p in src.rglob("*") if p.is_file() and not p.name.startswith("._")]
    if not files:
        log(f"EMPTY {rid}"); return True
    dirs = {str(p.parent.relative_to(src)) for p in files}
    mk = " ".join(f"'{dstbase}/{d}'" for d in sorted(dirs) if d != ".")
    if remote(f"mkdir -p '{dstbase}' {mk}") is None:
        log(f"MKDIR_FAIL {rid}"); return False
    for p in files:
        rel = p.relative_to(src)
        dest = f"{HOST}:{dstbase}/{rel}"
        ok = False
        for a in range(8):
            try:
                r = subprocess.run(["rsync", "--partial", "--append", "--timeout=300",
                                    "-e", RSH, str(p), dest],
                                   capture_output=True, text=True, timeout=7200)
                if r.returncode == 0:
                    ok = True; break
                log(f"RETRY {rid}/{rel.name} attempt {a+1} rc={r.returncode} {r.stderr.strip()[-120:]}")
            except subprocess.TimeoutExpired:
                log(f"TIMEOUT {rid}/{rel.name} attempt {a+1}")
            time.sleep(30 * (a + 1))
        if not ok:
            with _lock: stats["fail"] += 1
            log(f"FAILED {rid}/{rel.name}")
            return False
    with _lock:
        stats["done"] += 1
        n = stats["done"]
    log(f"UPLOADED {rid} -> {vol} | {n}/{len(jobs)}")
    return True

log(f"START upload-v2 jobs={len(jobs)} workers={WORKERS} (pre-mkdir + per-file, openrsync-safe)")
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = [ex.submit(upload_cell, j) for j in jobs]
    for f in as_completed(futs):
        pass
log(f"PARALLEL_UPLOAD_DONE done={stats['done']} fail={stats['fail']} total={len(jobs)}")