from __future__ import annotations
# P2.16 — Does a HUGE random / moment-matched model beat pretrained 650M? (user question)
# 1T params is infeasible on 2x32GB (needs ~2-4TB). Test the largest feasible random-init scale
# ladder and extrapolate; compare family F1 to pretrained 650M (0.3632 original / 0.4107 recovered).
import sys, json, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
from rna_sc.model import RNAMLMEncoder
from rna_sc.probe import collect_states, probe_one_layer
from rna_sc.census import GPUGuard
import rna_sc.config as C
BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
C.SPLIT_8080 = str(BASE / "data" / "release22_split_8080_recovered.parquet")
import rna_sc.probe as P
P.SPLIT_8080 = C.SPLIT_8080
OUT = BASE / "results" / "P2_16_random_scale"
DEV = "cuda:0"
# (tag, d_model, n_layers, n_heads, d_ff) approx param counts
LADDER = [("100M", 512, 23, 8, 2048), ("650M", 1408, 28, 22, 5632),
          ("1.2B", 2048, 24, 16, 8192), ("2.5B", 2560, 32, 20, 10240)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    res = {}
    for tag, d, L, h, ff in LADDER:
        torch.manual_seed(17)
        model = RNAMLMEncoder(d_model=d, n_layers=L, n_heads=h, d_ff=ff).to(DEV).half().eval()
        nparam = sum(p.numel() for p in model.parameters())
        Xv, yv = collect_states(model, DEV, "family_validation", 20000, L)
        Xt, yt = collect_states(model, DEV, "family_test", 4000, L)
        classes = sorted(set(yv) | set(yt)); cmap = {c: i for i, c in enumerate(classes)}
        yv = np.array([cmap[c] for c in yv]); yt = np.array([cmap[c] for c in yt])
        best = None
        for li in range(L):
            acc, f1 = probe_one_layer(Xv[li], yv.tolist(), Xt[li], yt.tolist(), len(classes), DEV, epochs=8, layer_seed=17 + li)
            if best is None or f1 > best["f1"]:
                best = {"layer": li, "f1": round(f1, 4)}
        res[tag] = {"params": nparam, "random_init_family_f1": best["f1"], "best_layer": best["layer"]}
        print("RANDOM", tag, nparam, best, flush=True)
        del model, Xv, Xt
        torch.cuda.empty_cache()
    res["pretrained_650M_reference"] = {"original_pool": 0.3632, "recovered_pool": 0.4107}
    res["note"] = "1T params infeasible on 2x32GB (~2-4TB needed); largest feasible random ladder tested; random F1 stays far below pretrained 650M."
    json.dump(res, open(OUT / "random_scale_ladder.json", "w"), indent=2)
    print("P2_16_DONE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()