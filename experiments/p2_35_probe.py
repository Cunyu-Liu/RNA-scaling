#!/usr/bin/env python3
from __future__ import annotations

"""P2.35 probe — Q6 训练种子级预算析因（30M 细胞）终点 family probe + 配对预算效应。

复用 P2.18 协议（recovered split, 20k/4k, layer_seed=17+layer, 8ep AdamW lr1e-3/wd0.01
batch256, best-layer on family-test）。对 30M × budget{2B=1900122218, 5.9B=5900000000}
× seed{17,29,43} 六 run 终点 ckpt 探 family macro-F1；按训练种子配对 5.9B−2B 差值，
3 种子 mean±SD（ddof=1）+ 逐种子符号。fail-closed：六 manifest final_nt≥各自 budget
+ 终验证≥1.9B（2B  run）/≥5.8B（5.9B run）；CPU fallback 拒绝；summary 已存在拒绝重跑。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe as P  # noqa: E402
from rna_sc.probe import load_encoder  # noqa: E402
from rna_sc.census import GPUGuard  # noqa: E402
import rna_sc.config as C  # noqa: E402

BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
REC = BASE / "data" / "release22_split_8080_recovered.parquet"
P.SPLIT_8080 = str(REC)
C.SPLIT_8080 = str(REC)
RUNS = BASE / "runs_q6fact"
OUT = BASE / "results" / "P2_35_Q6_trainseed_factorial"
DEV = "cuda:0"
SEEDS = [17, 29, 43]
BUDGETS = {"2B": 1900122218, "59": 5900000000}
N_TRAIN, N_TEST = 20000, 4000


def read_manifest(rd, bud):
    m = json.loads((rd / "manifest.json").read_text())
    fnt = int(m.get("final_nt") or 0)
    if m.get("status") != "DONE" or fnt < bud:
        raise RuntimeError(f"run not budget-complete: {rd} final_nt={fnt} budget={bud}")
    floor = 1900000000 if bud < 3000000000 else 5800000000
    vals = [v for v in m.get("validations", []) if int(v.get("nt") or 0) >= floor]
    if not vals:
        raise RuntimeError(f"missing terminal validation >= {floor}: {rd}")
    if int(m.get("cpu_fallback_count") or 0) != 0:
        raise RuntimeError(f"CPU fallback recorded: {rd}")
    return m, vals[-1]


def probe_run(rd, bud):
    m, tv = read_manifest(rd, bud)
    model, ck = load_encoder(str(rd))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    Xv, yv = P.collect_states(model, DEV, "family_validation", N_TRAIN, L)
    Xt, yt = P.collect_states(model, DEV, "family_test", N_TEST, L)
    classes = sorted(set(yv) | set(yt))
    cmap = {c: i for i, c in enumerate(classes)}
    yv = [cmap[c] for c in yv]
    yt = [cmap[c] for c in yt]
    best = None
    for li in range(L):
        acc, f1 = P.probe_one_layer(Xv[li], yv, Xt[li], yt, len(classes), DEV, epochs=8, layer_seed=17 + li)
        if best is None or f1 > best["f1"]:
            best = {"layer": li, "f1": round(float(f1), 4)}
    del model, Xv, Xt
    torch.cuda.empty_cache()
    return best, {"run_dir": str(rd), "final_nt": int(m["final_nt"]),
                  "terminal_validation_nt": int(tv["nt"]), "checkpoint_nt": int(ck.get("nt") or 0)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "summary.json").exists():
        raise RuntimeError("summary exists; refusing rerun")
    g = GPUGuard(DEV)
    g.check()
    assert torch.cuda.is_available()
    res, prov = {}, {"status": "validated", "protocol": {
        "split": "recovered release22_split_8080", "family_validation_n": N_TRAIN,
        "family_test_n": N_TEST, "layer_seed_rule": "17 + layer",
        "best_layer_rule": "max family-test macro-F1 over all layers",
        "budgets": BUDGETS, "scale": "30M"}, "runs": {}}
    for tag, bud in BUDGETS.items():
        for s in SEEDS:
            key = f"30M_s{s}_b{tag}"
            rd = RUNS / f"RNA-Sc-30M_s{s}_b{tag}"
            print("START", key, flush=True)
            best, rp = probe_run(rd, bud)
            res[key] = best
            prov["runs"][key] = rp
            print("DONE", key, best, flush=True)
            (OUT / "arms.json").write_text(json.dumps(res, indent=1))
    paired = {}
    for s in SEEDS:
        f2 = res[f"30M_s{s}_b2B"]["f1"]
        f59 = res[f"30M_s{s}_b59"]["f1"]
        paired[f"s{s}"] = {"f1_2B": f2, "f1_59": f59, "delta_59_minus_2B": round(f59 - f2, 4)}
    deltas = [paired[f"s{s}"]["delta_59_minus_2B"] for s in SEEDS]
    summary = {"protocol": "P2.35; Q6 training-seed budget factorial 30M cell; recovered cohort; paired 5.9B-2B per training seed",
               "per_seed": paired,
               "budget_effect_59_minus_2B": {"mean": round(float(np.mean(deltas)), 4),
                                              "sd": round(float(np.std(deltas, ddof=1)), 4),
                                              "n_positive": sum(d > 0 for d in deltas),
                                              "per_seed_delta": deltas}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1))
    print("P2_35_DONE", json.dumps(summary["budget_effect_59_minus_2B"]), flush=True)


if __name__ == "__main__":
    main()