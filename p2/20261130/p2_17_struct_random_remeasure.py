from __future__ import annotations
# P2.17 — repeat-measure STRUCTURE and RANDOM channel budget effects (30/100/300/650 x 2B/5.9B).
# Family channel already repeat-measured (P2.11/12). Here: probe-seed {17,29,43,61,79} repeats.
# STRUCTURE: bpRNA paired-position F1 at the reported best layer (probe_structure_p2_1.run_one_layer).
# RANDOM: rna_type mean-pool best-layer F1 on random split (recovered 'test'), probe.probe_one_layer.
import sys, json, time, random
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe_structure_p2_1 as M
import rna_sc.probe as P
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
OUT = BASE / "results" / "P2_17_struct_random_remeasure"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
REC = BASE / "data" / "release22_split_8080_recovered.parquet"
P.SPLIT_8080 = str(REC)
import rna_sc.config as C
C.SPLIT_8080 = str(REC)
DEV = "cuda:0"
SEEDS = [17, 29, 43, 61, 79]
SCALES = ["30M", "100M", "300M", "650M"]
# reported single-seed best layers (structure) from s7_structure_budget_matrix / P2.1
STRUCT_LAYER = {"30M": 3, "100M": 22, "300M": 22, "650M": 15}


def struct_f1(model, L, layer, seed):
    t = pq.read_table(BPRNA).to_pydict()
    tr = [i for i, s in enumerate(t["split"]) if s == "train"]
    te = [i for i, s in enumerate(t["split"]) if s == "test"]
    rng = random.Random(17)
    ti = rng.sample(tr, 8000); ei = rng.sample(te, 1305)
    trs = [t["seq"][i] for i in ti]; trp = [t["pairs"][i] for i in ti]
    tes = [t["seq"][i] for i in ei]; tep = [t["pairs"][i] for i in ei]
    cache = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/struct_cache_p217")
    import shutil
    if cache.exists():
        shutil.rmtree(cache, ignore_errors=True)
    xt, yt = M.collect_token_states(model, DEV, trs, trp, L, cache / "train", "train")
    xe, ye = M.collect_token_states(model, DEV, tes, tep, L, cache / "eval", "eval")
    met, _ = M.run_one_layer(xt[layer], yt, xe[layer], ye, DEV, seed=seed + layer, probe_batch_size=512, epochs=6)
    shutil.rmtree(cache, ignore_errors=True)
    return met["f1_paired_legacy_unrounded"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    partial = OUT / "struct_random_partial.json"
    res = json.loads(partial.read_text()) if partial.exists() else {}
    for scale in SCALES:
        for bud, suffix in [("2B", ""), ("59B", "_b59")]:
            key = f"{scale}_{bud}"
            if key in res:
                print("SKIP", key, flush=True); continue
            run = BASE / "weights" / f"RNA-Sc-{scale}_s17{suffix}"
            model, ck = load_encoder(str(run))
            model = model.to(DEV).half().eval()
            L = int(ck["cfg"]["arch"]["n_layers"])
            sf = []
            for ps in SEEDS:
                sf.append(struct_f1(model, L, min(STRUCT_LAYER[scale], L - 1), ps))
            # random channel: mean-pool best-layer on random split, probe seeds
            Xv, yv = P.collect_states(model, DEV, "validation", 20000, L)
            Xt, yt = P.collect_states(model, DEV, "test", 4000, L)
            classes = sorted(set(yv) | set(yt)); cmap = {c: i for i, c in enumerate(classes)}
            yv = np.array([cmap[c] for c in yv]); yt = np.array([cmap[c] for c in yt])
            rf = []
            for ps in SEEDS:
                best = None
                for li in range(L):
                    acc, f1 = P.probe_one_layer(Xv[li], yv.tolist(), Xt[li], yt.tolist(), len(classes), DEV, epochs=8, layer_seed=ps + li)
                    if best is None or f1 > best:
                        best = f1
                rf.append(best)
            res[f"{scale}_{bud}"] = {"struct_f1_per_seed": [round(x, 4) for x in sf],
                                   "struct_mean": round(float(np.mean(sf)), 4), "struct_sd": round(float(np.std(sf, ddof=1)), 4),
                                   "random_f1_per_seed": [round(x, 4) for x in rf],
                                   "random_mean": round(float(np.mean(rf)), 4), "random_sd": round(float(np.std(rf, ddof=1)), 4)}
            print("DONE", scale, bud, res[f"{scale}_{bud}"]["struct_mean"], res[f"{scale}_{bud}"]["random_mean"], flush=True)
            partial.write_text(json.dumps(res, indent=2))
            del model, Xv, Xt
            torch.cuda.empty_cache()
    # paired budget deltas
    if len(res) != len(SCALES) * 2:
        print("PARTIAL_ONLY", len(res), "arms; final json withheld", flush=True)
        return
    deltas = {}
    for scale in SCALES:
        a, b = res[f"{scale}_2B"], res[f"{scale}_59B"]
        ds = [(b["struct_f1_per_seed"][i] - a["struct_f1_per_seed"][i]) * 100 for i in range(5)]
        dr = [(b["random_f1_per_seed"][i] - a["random_f1_per_seed"][i]) * 100 for i in range(5)]
        deltas[scale] = {"struct_delta_pp_mean": round(float(np.mean(ds)), 3), "struct_delta_pp_sd": round(float(np.std(ds, ddof=1)), 3),
                         "random_delta_pp_mean": round(float(np.mean(dr)), 3), "random_delta_pp_sd": round(float(np.std(dr, ddof=1)), 3)}
    json.dump({"per_arm": res, "budget_deltas": deltas, "created_unix": time.time()}, open(OUT / "struct_random_remeasure.json", "w"), indent=2)
    print("P2_17_DONE", json.dumps(deltas), flush=True)


if __name__ == "__main__":
    main()
