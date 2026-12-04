#!/usr/bin/env python3
"""Phase C: verify consolidated efg archive against releases.jsonl (authoritative sha records).
Pass = every released rid has its required artifact(s) present with matching sha256.
Run on 29874 after Phase A (drain) and Phase B (upload) complete."""
import json, os, hashlib, sys, collections

BASE = "/teams/HoulabData_1788502323/liucunyu/rna-ft-eval/efg_archive_consolidated_20261203"
VOLS = ["docs_vol", "disk_vol", "overflow_server2"]

SHA_CACHE = {}
def sha(p):
    if p in SHA_CACHE:
        return SHA_CACHE[p]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    SHA_CACHE[p] = h.hexdigest()
    return SHA_CACHE[p]

entries = []
for line in open(os.path.join(BASE, "releases.jsonl")):
    try:
        entries.append(json.loads(line))
    except Exception:
        pass

by_rid = collections.defaultdict(list)
for r in entries:
    by_rid[r["rid"]].append(r)

def find_cell(rid):
    hits = []
    for v in VOLS:
        d = os.path.join(BASE, v, rid)
        if os.path.isdir(d):
            hits.append(d)
    return hits

results = {}
for idx, (rid, rs) in enumerate(sorted(by_rid.items())):
    if idx % 25 == 0:
        print(f'PROGRESS {idx}/{len(by_rid)}', flush=True)
    cells = find_cell(rid)
    need_slim = any(r["mode"] == "lora_slim" for r in rs)
    need_full = any(r["mode"] in ("full_archive", "full_overflow", "mac_sync") for r in rs)
    slim_want = next((r["slim_sha256"] for r in rs if r["mode"] == "lora_slim"), None)
    full_want = next((r["source_sha256"] for r in rs if r["mode"] != "lora_slim"), None)
    ok_slim = ok_full = False
    slim_where = full_where = None
    for c in cells:
        sp = os.path.join(c, "slim", "slim.ckpt")
        if need_slim and not ok_slim and os.path.isfile(sp):
            if sha(sp) == slim_want:
                ok_slim = True; slim_where = c
        for fp in (os.path.join(c, "full", "best.ckpt"), os.path.join(c, "best.ckpt")):
            if need_full and not ok_full and os.path.isfile(fp):
                if sha(fp) == full_want:
                    ok_full = True; full_where = fp
    passed = (ok_slim or not need_slim) and (ok_full or not need_full)
    results[rid] = {"pass": passed, "need_slim": need_slim, "need_full": need_full,
                    "ok_slim": ok_slim, "ok_full": ok_full, "cells": cells,
                    "slim_where": slim_where, "full_where": full_where}

npass = sum(1 for v in results.values() if v["pass"])
fails = {k: v for k, v in results.items() if not v["pass"]}
print(f"PHASE_C rids={len(results)} pass={npass} fail={len(fails)}")
for k, v in list(fails.items())[:30]:
    print("FAIL", k, json.dumps(v, ensure_ascii=False)[:200])
json.dump({"total": len(results), "pass": npass, "fail": len(fails), "results": results},
          open(os.path.join(BASE, "phaseC_verify.json"), "w"), indent=1)
sys.exit(0 if not fails else 2)