#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.70 迭代思路3（physics-informed hybrid）：LM 读出 + BPfold base-pair motif energy 先验。

BPfold (Nature Commun 2025) 的核心物理先验 = base pair motif energy 图（BPM_energy().get_energy(seq)→(2,L,L)）。
决策层 dm = w_lm*sigmoid(raw/T) + w_bpm*(-energy_prior) + GC堆叠，权重 (w_lm,w_bpm) 在 bpRNA val 校准，
零样本到目标集。消融：w_lm=0（纯 motif 能量先验）/ w_bpm=0（LM only）/ hybrid。
若 hybrid > BPfold SOTA 则达 SOTA。3 种子，逐序列 pair-F1。需 GPU(llr_env giga+BPfold) 。产物 P2_70_bpm/<ds>.json。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402
from p2_42_external_adapter import load_external  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_65_generalize"
GIGA = OUT_ROOT / "external_fast" / "RiNALMo-giga"
OUT = BASE / "results" / "P2_70_bpm"
SEEDS = [2701, 2702, 2703]
AVG4 = [11, 16, 22, 32]
D = 1280
ORDER = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
W_LM_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
W_BPM_GRID = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
ALPHABET = "ACGU"


def bpm_prior(ids, BPM):
    """BPfold motif energy → prior (higher=better), shape (n,n), 0 off-legal."""
    seq = "".join(ALPHABET[i] for i in ids)
    mat = BPM.get_energy(seq)  # (2, L, L), lower energy = more favorable
    e = mat.sum(0)
    n = len(ids)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 4, n):
            out[i, j] = -e[i, j]
    m = np.abs(out).max()
    if m > 0:
        out = out / m
    return out


def decode(raw, prior, rec, w_lm, w_bpm, T, w_base):
    n = len(rec["ids"])
    dm = np.full((n, n), -1e9, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-raw / T))
    bon = p26.bonus_matrix(rec["ids"])
    tot = w_lm * p + w_bpm * prior + bon
    for i in range(n):
        for j in range(i + 4, n):
            if tot[i, j] > 0:
                dm[i, j] = tot[i, j]
    sb = p58.gc_stack_bonus(rec["ids"], w_base)
    return p25.normalize_pairs(p58.stacking_nussinov(dm, sb))


def evaluate(raws, priors, recs, w_lm, w_bpm, T, w_base):
    f1s, prs, rcs = [], [], []
    for raw, prior, rec in zip(raws, priors, recs):
        pred = decode(raw, prior, rec, w_lm, w_bpm, T, w_base)
        f1, pr, rc = p26.prf(pred, set(rec["pairs"]))
        f1s.append(f1); prs.append(pr); rcs.append(rc)
    return {"f1": float(np.mean(f1s)), "precision": float(np.mean(prs)), "recall": float(np.mean(rcs)),
            "per_sequence": {"f1": f1s}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "summary.json").exists():
        print("P2.70 SKIP"); return
    from BPfold.util.base_pair_motif import BPM_energy
    BPM = BPM_energy()
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    p43.TOP_LAYERS = AVG4
    tr_pool, te_pool = p25.load_records()
    trn, val, te = p28.build_split(tr_pool, te_pool)
    for r in val:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    P42 = BASE / "results" / "P2_42_generalize" / "RiNALMo-giga" / "hidden_cache"
    import p2_27_solver_v9_listwise_v2 as v9
    manifest = json.loads((P42 / "manifest.json").read_text())
    hidden_val, _ = v9.load_p28_hidden(P42, {"val": val}, manifest["layers"]["avg4"], sha, "RiNALMo-giga")
    names = [n for n in ORDER if (OUT_ROOT / n / "records.json").exists()]
    targets = {}
    for nm in names:
        recs = json.loads((OUT_ROOT / nm / "records.json").read_text())
        for r in recs:
            r["pairs"] = [tuple(p) for p in r["pairs"]]
        targets[nm] = recs
    print("P2.70 encoding targets + BPM energy...", flush=True)
    tgt = {nm: [p43.encode_ft(enc, r["ids"], args.device, False).float().cpu().numpy() for r in recs] for nm, recs in targets.items()}
    priors = {nm: [bpm_prior(r["ids"], BPM) for r in recs] for nm, recs in targets.items()}
    val_prior = [bpm_prior(r["ids"], BPM) for r in val]
    per_ds = {nm: {"per_seed": {}, "per_seq": {}} for nm in names}
    for seed in seeds:
        ck = torch.load(GIGA / f"heads_seed{seed}.pt", map_location=args.device)
        head = p25.JointMLP(D).to(args.device); head.load_state_dict(ck["head20"]); head.eval()
        calib = json.loads((GIGA / f"calib_seed{seed}.json").read_text())
        T = calib["params20"]["temperature"]; w_base = calib["w20"]
        rv = [p25.score_all(head, torch.tensor(h, device=args.device), r["ids"], 0.0) for h, r in zip(hidden_val["val"], val)]
        best = (1.0, 0.25); best_key = (-1, -1)
        for w_lm in W_LM_GRID:
            for w_bpm in W_BPM_GRID:
                mv = evaluate(rv, val_prior, val, w_lm, w_bpm, T, w_base)
                if (mv["f1"], mv["precision"]) > best_key:
                    best_key = (mv["f1"], mv["precision"]); best = (w_lm, w_bpm)
        w_lm, w_bpm = best
        for nm in names:
            recs = targets[nm]
            raw = [p25.score_all(head, torch.tensor(h, device=args.device), r["ids"], 0.0) for h, r in zip(tgt[nm], recs)]
            m_hyb = evaluate(raw, priors[nm], recs, w_lm, w_bpm, T, w_base)
            m_bpm = evaluate(raw, priors[nm], recs, 0.0, 1.0, T, w_base)
            m_lm = evaluate(raw, priors[nm], recs, 1.0, 0.0, T, w_base)
            per_ds[nm]["per_seed"][seed] = {"hybrid": m_hyb["f1"], "bpm_only": m_bpm["f1"], "lm_only": m_lm["f1"], "w_lm": w_lm, "w_bpm": w_bpm}
            for a, mm in (("hybrid", m_hyb), ("bpm_only", m_bpm), ("lm_only", m_lm)):
                per_ds[nm]["per_seq"].setdefault(a, {})[seed] = [float(x) for x in mm["per_sequence"]["f1"]]
            print(f"P2.70 {nm} seed{seed} " + json.dumps({k: round(per_ds[nm]['per_seed'][seed][k], 4) for k in ('hybrid', 'bpm_only', 'lm_only')}) + f" w=({w_lm},{w_bpm})", flush=True)
    summary = {"seeds": seeds, "w_lm_grid": W_LM_GRID, "w_bpm_grid": W_BPM_GRID, "datasets": {}}
    for nm in names:
        ps = per_ds[nm]["per_seed"]
        agg = {a: float(np.mean([ps[s][a] for s in seeds])) for a in ("hybrid", "bpm_only", "lm_only")}
        summary["datasets"][nm] = {"n_records": len(targets[nm]), "per_seed": ps, "aggregate": agg,
                                   "weights_per_seed": {str(s): [ps[s]["w_lm"], ps[s]["w_bpm"]] for s in seeds}}
        (OUT / f"{nm}.json").write_text(json.dumps(summary["datasets"][nm], indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"P2.70_DONE {json.dumps({nm: {a: round(summary['datasets'][nm]['aggregate'][a], 4) for a in ('hybrid', 'bpm_only', 'lm_only')} for nm in names})}", flush=True)


if __name__ == "__main__":
    main()