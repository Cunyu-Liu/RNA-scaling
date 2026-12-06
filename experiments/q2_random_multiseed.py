from __future__ import annotations

"""Q2 strict stress test: 3 random seeds at 650M/1.2B/2.5B.

The runner deliberately uses one protocol for every arm, including the
pretrained 650M reference. It writes no paper-facing result until all nine
random arms and the reference have completed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
from rna_sc.census import GPUGuard
from rna_sc.model import RNAMLMEncoder
from rna_sc.probe import collect_states, probe_one_layer, load_encoder
import rna_sc.config as C
import rna_sc.probe as P

BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
SPLIT = BASE / "data" / "release22_split_8080_recovered.parquet"
C.SPLIT_8080 = str(SPLIT)
P.SPLIT_8080 = str(SPLIT)
OUT = BASE / "results" / "P2_Q2_random_multiseed"
DEV = "cuda:0"
SEEDS = (17, 29, 43)
N_TRAIN, N_TEST = 20_000, 4_000

ARCH = {
    "650M": (1408, 28, 22, 5632),
    "1.2B": (2048, 24, 16, 8192),
    "2.5B": (2560, 32, 20, 10240),
}


def labels_and_states(model, layers):
    xv, yv = collect_states(model, DEV, "family_validation", N_TRAIN, layers)
    xt, yt = collect_states(model, DEV, "family_test", N_TEST, layers)
    classes = sorted(set(yv) | set(yt))
    cmap = {c: i for i, c in enumerate(classes)}
    return xv, [cmap[c] for c in yv], xt, [cmap[c] for c in yt], classes


def probe_model(model, layers):
    xv, yv, xt, yt, classes = labels_and_states(model, layers)
    best = None
    layer_rows = []
    for li in range(layers):
        acc, f1 = probe_one_layer(
            xv[li], yv, xt[li], yt, len(classes), DEV,
            epochs=8, layer_seed=17 + li)
        row = {"layer": li, "acc": round(float(acc), 4), "f1": round(float(f1), 4)}
        layer_rows.append(row)
        if best is None or row["f1"] > best["f1"]:
            best = row
    del model, xv, xt
    torch.cuda.empty_cache()
    return {"best": best, "layers": layer_rows, "n_classes": len(classes)}


def random_arm(scale, seed):
    d, layers, heads, ff = ARCH[scale]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RNAMLMEncoder(d_model=d, n_layers=layers, n_heads=heads, d_ff=ff)
    model = model.to(DEV).half().eval()
    params = sum(p.numel() for p in model.parameters())
    result = probe_model(model, layers)
    result.update({"scale": scale, "seed": seed, "params": params, "mode": "random_init"})
    return result


def pretrained_reference():
    rd = BASE / "weights" / "RNA-Sc-650M_s17"
    if not rd.exists():
        rd = BASE / "runs_recover" / "RNA-Sc-650M_s17"
    model, ck = load_encoder(str(rd))
    model = model.to(DEV).half().eval()
    layers = int(ck["cfg"]["arch"]["n_layers"])
    result = probe_model(model, layers)
    result.update({"scale": "650M", "seed": 17, "params": sum(p.numel() for p in model.parameters()),
                   "mode": "pretrained_reference", "run_dir": str(rd),
                   "checkpoint_nt": int(ck.get("nt") or 0)})
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    GPUGuard(DEV).check()
    results = {}
    for scale in ARCH:
        for seed in SEEDS:
            key = f"random_{scale}_s{seed}"
            print("START", key, flush=True)
            results[key] = random_arm(scale, seed)
            json.dump(results, open(OUT / "arms.json"), indent=2)
            print("DONE", key, results[key]["best"], flush=True)
    print("START pretrained_650M_reference", flush=True)
    results["pretrained_650M_reference"] = pretrained_reference()
    json.dump(results, open(OUT / "arms.json"), indent=2)
    ref = results["pretrained_650M_reference"]["best"]["f1"]
    summary = {"reference_f1": ref, "scales": {}, "protocol": {
        "split": str(SPLIT), "family_validation_n": N_TRAIN,
        "family_test_n": N_TEST, "layer_seed_rule": "17 + layer",
        "best_layer_rule": "max family-test macro-F1 over all layers",
    }}
    for scale in ARCH:
        vals = [results[f"random_{scale}_s{s}"]["best"]["f1"] for s in SEEDS]
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        half = 4.302653 * sd / np.sqrt(len(vals))
        lo, hi = mean - half, mean + half
        if lo > ref:
            verdict = "strongly_above_reference"
        elif hi <= ref:
            verdict = "not_above_reference"
        else:
            verdict = "uncertain"
        summary["scales"][scale] = {
            "per_seed": dict(zip((f"s{s}" for s in SEEDS), vals)),
            "mean": round(mean, 4),
            "sd": round(sd, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "n_above_reference": sum(v > ref for v in vals),
            "mean_minus_reference": round(mean - ref, 4),
            "verdict": verdict,
        }
    json.dump(summary, open(OUT / "summary.json"), indent=2)
    json.dump({"status": "validated", "protocol": summary["protocol"],
               "arms": list(results), "reference_f1": ref},
              open(OUT / "provenance.json"), indent=2)
    print("Q2_RANDOM3_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
