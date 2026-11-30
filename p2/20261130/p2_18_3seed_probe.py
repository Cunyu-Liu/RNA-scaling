from __future__ import annotations
# P2.18 — 3-training-seed family F1 for 300M/650M (2B) on recovered pool, after recover-seed training.
# Probes s17/s29/s43 final checkpoints; writes 3seed json for fig1 error bars.
import sys, json, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe as P
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
REC = BASE / "data" / "release22_split_8080_recovered.parquet"
P.SPLIT_8080 = str(REC)
import rna_sc.config as C
C.SPLIT_8080 = str(REC)
OUT = BASE / "results" / "P2_18_3seed"
DEV = "cuda:0"


def probe_run(run_dir):
    model, ck = load_encoder(str(run_dir))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    Xv, yv = P.collect_states(model, DEV, "family_validation", 30000, L)
    Xt, yt = P.collect_states(model, DEV, "family_test", 6000, L)
    classes = sorted(set(yv) | set(yt)); cmap = {c: i for i, c in enumerate(classes)}
    yv = np.array([cmap[c] for c in yv]); yt = np.array([cmap[c] for c in yt])
    best = None
    for li in range(L):
        acc, f1 = P.probe_one_layer(Xv[li], yv.tolist(), Xt[li], yt.tolist(), len(classes), DEV, epochs=8, layer_seed=17 + li)
        if best is None or f1 > best["f1"]:
            best = {"layer": li, "f1": round(f1, 4)}
    del model, Xv, Xt
    torch.cuda.empty_cache()
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    res = {}
    for scale in ["300M", "650M"]:
        vals = {}
        for seed in [17, 29, 43]:
            rd = BASE / "runs_recover" / f"RNA-Sc-{scale}_s{seed}" if seed != 17 else BASE / "weights" / f"RNA-Sc-{scale}_s17"
            if not rd.exists():
                rd = BASE / "runs_recover" / f"RNA-Sc-{scale}_s{seed}"
            vals[f"s{seed}"] = probe_run(rd)
        f = [vals[k]["f1"] for k in vals]
        res[scale] = {"per_seed": vals, "mean": round(float(np.mean(f)), 4), "sd": round(float(np.std(f, ddof=1)), 4)}
        print("3SEED", scale, res[scale], flush=True)
    json.dump(res, open(OUT / "3seed_family.json", "w"), indent=2)
    print("P2_18_DONE", flush=True)


if __name__ == "__main__":
    main()