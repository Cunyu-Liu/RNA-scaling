#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.66 迭代思路1：候选池瓶颈诊断 + 全矩阵解码/MEA（giga 冻结头）。

诊断：giga 冻结老师候选池 recall（K10/K20/K50/all）各数据集——定位是否池覆盖是跨域瓶颈。
迭代：同一 giga head20 全矩阵 raw（score_all 本就全矩阵），对比：
  pooled_K20_MFE (G4fast 复现) / full_MFE (去池限制) / pooled_K20_MEA (G5 复现) / full_MEA / full_K50_MFE。
3 种子，逐序列 pair-F1，配对 CI（full vs pooled）。需 GPU+llr_env。产物 P2_66_fullmatrix/<ds>.json。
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
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402
from p2_42_external_adapter import load_external  # noqa: E402
from p2_42_run_solver import make_pools_k, paired_ci  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_65_generalize"
GIGA = OUT_ROOT / "external_fast" / "RiNALMo-giga"
OUT = BASE / "results" / "P2_66_fullmatrix"
SEEDS = [2701, 2702, 2703]
AVG4 = [11, 16, 22, 32]
D = 1280
ORDER = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
ARMS = ["pooled_K20_MFE", "full_MFE", "pooled_K20_MEA", "full_MEA", "full_K50_MFE"]


def mea_evaluate(raw, bonus, records, pool, w_base, gamma, temperature):
    f1s, precs, recs = [], [], []
    for r, b, rec in zip(raw, bonus, records):
        n = len(rec["ids"])
        dm = np.full((n, n), -1e9, dtype=np.float64)
        for i in range(n):
            for j in range(i + 4, n):
                if pool is not None and (i, j) not in pool:
                    continue
                p = 1.0 / (1.0 + np.exp(-r[i, j] / temperature))
                dm[i, j] = gamma * p + b[i, j]
        sb = p58.gc_stack_bonus(rec["ids"], w_base)
        pred = p25.normalize_pairs(p58.stacking_nussinov(dm, sb))
        f1, pr, rc = p26.prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(pr); recs.append(rc)
    return {"f1": float(np.mean(f1s)), "precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "per_sequence": {"f1": f1s}}


def load_target(nm):
    recs = json.loads((OUT_ROOT / nm / "records.json").read_text())
    for r in recs:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    return recs


def pool_recall(recs, pools):
    out = []
    for rec, pool in zip(recs, pools):
        elig = {p for p in p25.normalize_pairs(rec["pairs"]) if p[1] - p[0] >= 4}
        out.append(len(pool & elig) / len(elig) if elig else 0.0)
    return float(np.mean(out))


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
        print("P2.66 SKIP"); return
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    p43.TOP_LAYERS = AVG4
    names = [n for n in ORDER if (OUT_ROOT / n / "records.json").exists()]
    targets = {nm: load_target(nm) for nm in names}
    print("P2.66 encoding target frozen avg4...", flush=True)
    tgt = {nm: [p43.encode_ft(enc, r["ids"], args.device, False).float().cpu().numpy() for r in recs] for nm, recs in targets.items()}
    per_ds = {}
    for nm in names:
        recs = targets[nm]; hids = tgt[nm]
        per_ds[nm] = {"n_records": len(recs), "per_seed": {}, "per_seq": {a: {} for a in ARMS}, "pool_recall": {}}
    for seed in seeds:
        ck = torch.load(GIGA / f"heads_seed{seed}.pt", map_location=args.device)
        teacher = p25.JointMLP(D).to(args.device); teacher.load_state_dict(ck["teacher"]); teacher.eval()
        head = p25.JointMLP(D).to(args.device); head.load_state_dict(ck["head20"]); head.eval()
        calib = json.loads((GIGA / f"calib_seed{seed}.json").read_text())
        params, w_base = calib["params20"], calib["w20"]
        for nm in names:
            recs = targets[nm]; hids_ = tgt[nm]
            pk20 = make_pools_k(teacher, hids_, recs, args.device, 20)
            pk50 = make_pools_k(teacher, hids_, recs, args.device, 50)
            if seed == seeds[0]:
                for k in (10, 20, 50):
                    per_ds[nm]["pool_recall"][str(k)] = pool_recall(recs, make_pools_k(teacher, hids_, recs, args.device, k))
                per_ds[nm]["pool_recall"]["all"] = 1.0
            raw = []
            bon = []
            for h, rec in zip(hids_, recs):
                raw.append(p25.score_all(head, torch.tensor(h, device=args.device), rec["ids"], 0.5))
                bon.append(p26.bonus_matrix(rec["ids"]))
            m_pk20 = p58.evaluate_gc(raw, bon, recs, pk20, w_base, **params)
            m_full = p58.evaluate_gc(raw, bon, recs, [None] * len(recs), w_base, **params)
            m_pk50 = p58.evaluate_gc(raw, bon, recs, pk50, w_base, **params)
            m_pk20_mea = mea_evaluate(raw, bon, recs, pk20, w_base, 2.0, params["temperature"])
            m_full_mea = mea_evaluate(raw, bon, recs, [None] * len(recs), w_base, 2.0, params["temperature"])
            res = {"pooled_K20_MFE": m_pk20, "full_MFE": m_full, "pooled_K20_MEA": m_pk20_mea, "full_MEA": m_full_mea, "full_K50_MFE": m_pk50}
            per_ds[nm]["per_seed"][seed] = {a: res[a]["f1"] for a in ARMS}
            for a in ARMS:
                per_ds[nm]["per_seq"][a][seed] = [float(x) for x in res[a]["per_sequence"]["f1"]]
            print(f"P2.66 {nm} seed{seed} " + json.dumps({a: round(res[a]["f1"], 4) for a in ARMS}), flush=True)
    summary = {"seeds": seeds, "arms": ARMS, "datasets": {}}
    for nm in names:
        ps = per_ds[nm]["per_seed"]; n = per_ds[nm]["n_records"]
        agg = {a: float(np.mean([ps[s][a] for s in seeds])) for a in ARMS}
        sm = {a: [float(np.mean([per_ds[nm]["per_seq"][a][s][i] for s in seeds])) for i in range(n)] for a in ARMS}
        d_full = [sm["full_MFE"][i] - sm["pooled_K20_MFE"][i] for i in range(n)]
        d_fmea = [sm["full_MEA"][i] - sm["full_MFE"][i] for i in range(n)]
        summary["datasets"][nm] = {"n_records": n, "pool_recall": per_ds[nm]["pool_recall"], "aggregate": agg,
                                   "delta_full_vs_pooled": {"mean": float(np.mean(d_full)), "ci95": paired_ci(d_full, 6611)},
                                   "delta_fullMEA_vs_fullMFE": {"mean": float(np.mean(d_fmea)), "ci95": paired_ci(d_fmea, 6612)}}
        (OUT / f"{nm}.json").write_text(json.dumps(summary["datasets"][nm], indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"P2.66_DONE {json.dumps({nm: {a: round(summary['datasets'][nm]['aggregate'][a], 4) for a in ARMS} for nm in names})}", flush=True)


if __name__ == "__main__":
    main()