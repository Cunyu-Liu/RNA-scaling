#!/usr/bin/env python3
from __future__ import annotations

"""P2.30 — balanced/meanpool 2×2 探针析因（类别加权 × 优化协议）。

把 fig2a 的"Balanced LM vs Mean-pool LM"捆绑协议差异分解为可归因因子。两者输入表征
相同（非 pad token 均值池化），差异是协议捆绑：
  因子 A 类别加权 {none, cap10 逆频率}；因子 B 优化协议 {full-batch Adam lr0.05 200 步,
  mini-batch AdamW lr1e-3 wd0.01 8ep batch256}。四细胞：
  meanpool=(none,minibatch)、balanced=(cap10,fullbatch)、以及两个交叉细胞。
六档 s17 冻结表征，family（family_validation 20k→family_test 4k）与 random
（family_validation 24k 按 i%5 分区）双世界，≥3 probe 种子 {17,29,43}。
端点：各细胞 family/random best-layer macro-F1 与 Δ=random−family；因子主效应+交互。
描述性析因（E2），无 SOTA 门。best-layer on eval 规则对各细胞一致（含层选择 caveat）。
fail-closed：summary 已存在拒绝重跑；CPU fallback 拒绝。
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "code_git"))
import rna_sc.probe as P  # noqa: E402
from rna_sc.probe import collect_states, load_encoder, per_class_f1  # noqa: E402
from rna_sc.census import GPUGuard  # noqa: E402
import rna_sc.config as C  # noqa: E402

BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
REC = BASE / "data" / "release22_split_8080_recovered.parquet"
P.SPLIT_8080 = str(REC)
C.SPLIT_8080 = str(REC)
FALLBACK = Path("/teams/HoulabData_1788502323/liucunyu/sysdisk_moved/rnaft_restore/03_RNA迁移学习_rna-sc/runs_final2_ckpt/runs")
OUT = BASE / "results" / "P2_30_probe_factorial"
DEV = "cuda:0"
SCALES = ["1M", "10M", "30M", "100M", "300M", "650M"]
PROBE_SEEDS = [17, 29, 43]
CAP = 10.0
N_TRAIN, N_EVAL = 20000, 4000
CELLS = [("none", "minibatch"), ("none", "fullbatch"), ("cap10", "minibatch"), ("cap10", "fullbatch")]


def weights_for(y_tri, C, device, class_weighted):
    if not class_weighted:
        return torch.ones(C, device=device)
    freq = collections.Counter(y_tri)
    n = len(y_tri)
    return torch.tensor([min(CAP, n / max(1, freq[c])) for c in range(C)], dtype=torch.float32, device=device)


def probe_cell(Xtr, y_tri, Xev, y_evi, C, device, seed, class_weighted, optimizer):
    torch.manual_seed(seed)
    w = weights_for(y_tri, C, device, class_weighted)
    X = Xtr.to(device).float()
    T = torch.tensor(y_tri, device=device)
    Ev = Xev.to(device).float()
    Tev = torch.tensor(y_evi, device=device)
    if optimizer == "fullbatch":
        W = torch.zeros(X.shape[1], C, device=device, requires_grad=True)
        opt = torch.optim.Adam([W], lr=0.05)
        for _ in range(200):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(X @ W, T, weight=w)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = (Ev @ W).argmax(-1)
    else:
        probe = P.LinearProbe(X.shape[1], C).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
        for ep in range(8):
            perm = torch.randperm(len(X), device=device)
            for i in range(0, len(X), 256):
                idx = perm[i:i + 256]
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(probe(X[idx]), T[idx], weight=w)
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred = probe(Ev).argmax(-1)
    acc = (pred == Tev).float().mean().item()
    f1 = sum(f for f in per_class_f1(pred.tolist(), y_evi, C) if f is not None) / C
    return float(acc), float(f1)


def best_layer_f1(Xtr, y_tr, Xev, y_ev, device, seed, class_weighted, optimizer):
    classes = sorted(set(y_tr) | set(y_ev))
    cmap = {c: i for i, c in enumerate(classes)}
    y_tri = [cmap[c] for c in y_tr]
    y_evi = [cmap[c] for c in y_ev]
    C = len(classes)
    L = len(Xtr)
    f1s = []
    for li in range(L):
        _, f1 = probe_cell(Xtr[li], y_tri, Xev[li], y_evi, C, device, seed + li, class_weighted, optimizer)
        f1s.append(f1)
    bl = int(np.argmax(f1s))
    return {"best_f1": round(f1s[bl], 4), "best_layer": bl, "n_layers": L, "per_layer": [round(x, 4) for x in f1s]}


def split_states(model, L):
    fam_tr, fam_tr_y = collect_states(model, DEV, "family_validation", N_TRAIN, L)
    fam_ev, fam_ev_y = collect_states(model, DEV, "family_test", N_EVAL, L)
    n_all = N_TRAIN + N_EVAL
    Xall, yall = collect_states(model, DEV, "family_validation", n_all, L)
    idx_ev = [i for i in range(len(yall)) if i % 5 == 0]
    idx_tr = [i for i in range(len(yall)) if i % 5 != 0]
    rnd_tr = [torch.stack([Xall[li][i] for i in idx_tr]) for li in range(L)]
    rnd_tr_y = [yall[i] for i in idx_tr]
    rnd_ev = [torch.stack([Xall[li][i] for i in idx_ev]) for li in range(L)]
    rnd_ev_y = [yall[i] for i in idx_ev]
    return (fam_tr, fam_tr_y, fam_ev, fam_ev_y), (rnd_tr, rnd_tr_y, rnd_ev, rnd_ev_y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--scales", default=",".join(SCALES))
    args = ap.parse_args()
    out = Path(args.out) if args.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary exists; refusing rerun")
    guard = GPUGuard(DEV)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    scales = args.scales.split(",")
    results = {}
    for scale in scales:
        rd = BASE / "weights" / f"RNA-Sc-{scale}_s17"
        if not (rd / "manifest.json").exists():
            rd = FALLBACK / f"RNA-Sc-{scale}_s17"
        if not (rd / "manifest.json").exists():
            raise RuntimeError(f"no weights for {scale} (tried weights/ and runs_final2_ckpt)")
        model, ck = load_encoder(str(rd))
        model = model.to(DEV).half().eval()
        L = int(ck["cfg"]["arch"]["n_layers"])
        fam, rnd = split_states(model, L)
        del model
        torch.cuda.empty_cache()
        results[scale] = {}
        for cw, opt in CELLS:
            cell = f"{cw}_{opt}"
            results[scale][cell] = {}
            for ps in PROBE_SEEDS:
                guard.verify_cuda_alive()
                famres = best_layer_f1(fam[0], fam[1], fam[2], fam[3], DEV, ps, cw == "cap10", opt)
                rndres = best_layer_f1(rnd[0], rnd[1], rnd[2], rnd[3], DEV, ps, cw == "cap10", opt)
                results[scale][cell][f"seed{ps}"] = {
                    "family": famres, "random": rndres,
                    "delta_random_minus_family": round(rndres["best_f1"] - famres["best_f1"], 4)}
            print("CELL", scale, cell, flush=True)
        (out / "arms.json").write_text(json.dumps(results, indent=1))
    # aggregate main effects + interaction on delta (mean over seeds)
    def cell_delta(scale, cw, opt):
        return float(np.mean([results[scale][f"{cw}_{opt}"][f"seed{ps}"]["delta_random_minus_family"] for ps in PROBE_SEEDS]))
    agg = {}
    for scale in scales:
        d = {(cw, opt): cell_delta(scale, cw, opt) for cw, opt in CELLS}
        cw_none = np.mean([d[("none", "minibatch")], d[("none", "fullbatch")]])
        cw_cap = np.mean([d[("cap10", "minibatch")], d[("cap10", "fullbatch")]])
        opt_mini = np.mean([d[("none", "minibatch")], d[("cap10", "minibatch")]])
        opt_full = np.mean([d[("none", "fullbatch")], d[("cap10", "fullbatch")]])
        interaction = (d[("cap10", "fullbatch")] - d[("none", "fullbatch")]) - (d[("cap10", "minibatch")] - d[("none", "minibatch")])
        agg[scale] = {"cell_delta": {f"{cw}_{opt}": round(d[(cw, opt)], 4) for cw, opt in CELLS},
                      "main_effect_class_weighting": round(float(cw_cap - cw_none), 4),
                      "main_effect_optimizer_fullbatch_vs_minibatch": round(float(opt_full - opt_mini), 4),
                      "interaction": round(float(interaction), 4)}
    summary = {"protocol": "P2.30; 2x2 probe factorial class-weighting x optimizer; six-scale s17 mean-pool; family/random dual world; 3 probe seeds; best-layer on eval (layer-selection caveat); descriptive E2; RECOVERED-split cohort (original split unrecoverable), not merged with original-split fig2a absolute values",
               "split": str(REC),
               "scales": scales, "probe_seeds": PROBE_SEEDS, "cells": [f"{cw}_{opt}" for cw, opt in CELLS],
               "aggregate": agg, "per_scale_cells": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "provenance.json").write_text(json.dumps({
        "status": "validated", "device": DEV, "torch": torch.__version__,
        "n_train": N_TRAIN, "n_eval": N_EVAL, "cap": CAP, "probe_seeds": PROBE_SEEDS,
        "script_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()}, indent=1))
    print("P2_30_DONE", json.dumps(agg, indent=1), flush=True)


if __name__ == "__main__":
    main()