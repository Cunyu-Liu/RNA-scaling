#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G5：MEA 期望精度读出 vs MFE-式 DP（机制锚定有界提升，预注册）。

复用 G4fast giga 冻结头（external_fast/RiNALMo-giga/heads_seed*.pt 的 teacher+head20；calib_seed*.json
的 params20/w20，bpRNA-val 冻结，不重训）。对每目标集冻结 avg4 打分 raw；
MEA 臂：p_ij=sigmoid(raw/T)，权重 gamma*p_ij（池内）+ 互补 bonus + GC 堆叠 → stacking_nussinov；
对照 v16-like MFE-DP（p58.evaluate_gc）。gamma 在 bpRNA val[:25] 网格 [0.5,1,2,4] 选，冻结后测。
3 种子，逐序列 pair-F1，配对 CI。六闸：Δ≥+0.01 / CI下界>0 / 种子胜≥2/3。阴性诚实登记。
需 GPU + llr_env。产物 results/P2_65_generalize/mea/RiNALMo-giga/<ds>.json。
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
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402
from p2_42_external_adapter import load_external  # noqa: E402
from p2_42_run_solver import make_pools_k, paired_ci  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_65_generalize"
GIGA = OUT_ROOT / "external_fast" / "RiNALMo-giga"
SEEDS = [2701, 2702, 2703]
GAMMA_GRID = [0.5, 1.0, 2.0, 4.0]
AVG4 = [29, 30, 31, 32]
D = 1280
VAL_SUB = 25
ORDER = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]


def mea_evaluate(scores, bonuses, records, pools, w_base, gamma, temperature):
    f1s, precs, recs = [], [], []
    for raw, bonus, rec, pool in zip(scores, bonuses, records, pools):
        n = len(rec["ids"])
        dm = np.full((n, n), -1e9, dtype=np.float64)
        for i, j in pool:
            p = 1.0 / (1.0 + np.exp(-raw[i, j] / temperature))
            dm[i, j] = gamma * p + bonus[i, j]
        sb = p58.gc_stack_bonus(rec["ids"], w_base)
        pred = p25.normalize_pairs(p58.stacking_nussinov(dm, sb))
        f1, pr, rc = p26.prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(pr); recs.append(rc)
    return {"f1": float(np.mean(f1s)), "precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "per_sequence": {"f1": f1s, "precision": precs, "recall": recs}}


def load_target(nm):
    recs = json.loads((OUT_ROOT / nm / "records.json").read_text())
    for r in recs:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    out_dir = OUT_ROOT / "mea" / "RiNALMo-giga"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists():
        print("G5 SKIP (summary exists)", flush=True); return
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    p43.TOP_LAYERS = AVG4

    def enc_frozen(recs):
        return [p43.encode_ft(enc, r["ids"], args.device, False).float().cpu().numpy() for r in recs]

    tr_pool, te_pool = p25.load_records()
    trn, val, te = p28.build_split(tr_pool, te_pool)
    val_sub = val[:VAL_SUB]
    for r in val_sub:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    names = [n for n in ORDER if (OUT_ROOT / n / "records.json").exists()]
    targets = {nm: load_target(nm) for nm in names}
    print(f"G5 encoding val_sub + {len(names)} targets frozen avg4...", flush=True)
    imp_cache = GIGA / "heads_seed2701.pt"
    # teacher/head hidden for bpRNA val_sub come from frozen cache (same as G4fast); target from fresh enc
    # For val_sub we use P42 cache hidden (consistent with G4fast)
    P42 = BASE / "results" / "P2_42_generalize" / "RiNALMo-giga" / "hidden_cache"
    manifest = json.loads((P42 / "manifest.json").read_text())
    if manifest["layers"]["avg4"] != AVG4: raise RuntimeError("giga layers mismatch")
    hidden_val, _ = v9.load_p28_hidden(P42, {"val": val}, manifest["layers"]["avg4"], sha, "RiNALMo-giga")
    hid_val_sub = hidden_val["val"][:VAL_SUB]
    tgt_frozen = {nm: enc_frozen(recs) for nm, recs in targets.items()}
    per_ds = {nm: {"per_seed": {}, "per_seq": {"mea": {}, "v16_mfe": {}}} for nm in names}
    for seed in seeds:
        ck = torch.load(GIGA / f"heads_seed{seed}.pt", map_location=args.device)
        teacher = p25.JointMLP(D).to(args.device); teacher.load_state_dict(ck["teacher"]); teacher.eval()
        head = p25.JointMLP(D).to(args.device); head.load_state_dict(ck["head20"]); head.eval()
        calib = json.loads((GIGA / f"calib_seed{seed}.json").read_text())
        params, w_base = calib["params20"], calib["w20"]
        # gamma calibration on val_sub
        rv, bv = v9.arm_scores(head, hid_val_sub, val_sub, args.device)
        pool_v = make_pools_k(teacher, hid_val_sub, val_sub, args.device, 20)
        best_g, best_key = 1.0, (-1, -1)
        for g in GAMMA_GRID:
            mv = mea_evaluate(rv, bv, val_sub, pool_v, w_base, g, params["temperature"])
            if (mv["f1"], mv["precision"]) > best_key:
                best_key, best_g = (mv["f1"], mv["precision"]), g
        for nm in names:
            recs = targets[nm]
            pool_t = make_pools_k(teacher, tgt_frozen[nm], recs, args.device, 20)
            raw, bon = v9.arm_scores(head, tgt_frozen[nm], recs, args.device)
            m_mfe = p58.evaluate_gc(raw, bon, recs, pool_t, w_base, **params)
            m_mea = mea_evaluate(raw, bon, recs, pool_t, w_base, best_g, params["temperature"])
            per_ds[nm]["per_seed"][seed] = {"mea": m_mea["f1"], "v16_mfe": m_mfe["f1"], "gamma": best_g,
                                            "mea_precision": m_mea["precision"], "mea_recall": m_mea["recall"]}
            per_ds[nm]["per_seq"]["mea"][seed] = [float(x) for x in m_mea["per_sequence"]["f1"]]
            per_ds[nm]["per_seq"]["v16_mfe"][seed] = [float(x) for x in m_mfe["per_sequence"]["f1"]]
            print(f"G5 {nm} seed{seed} {json.dumps(per_ds[nm]['per_seed'][seed])}", flush=True)
    summary = {"model": "RiNALMo-giga-frozen", "seeds": seeds, "gamma_grid": GAMMA_GRID, "val_sub": VAL_SUB, "datasets": {}}
    for nm in names:
        ps = per_ds[nm]["per_seed"]; n = len(targets[nm])
        agg = {a: float(np.mean([ps[s][a] for s in seeds])) for a in ["mea", "v16_mfe"]}
        sm = {a: [float(np.mean([per_ds[nm]["per_seq"][a][s][i] for s in seeds])) for i in range(n)] for a in ["mea", "v16_mfe"]}
        delta = [sm["mea"][i] - sm["v16_mfe"][i] for i in range(n)]
        ci = paired_ci(delta, 6531)
        wins = sum(1 for s in seeds if ps[s]["mea"] > ps[s]["v16_mfe"])
        gates = {"delta_ge_0.01": bool(agg["mea"] >= agg["v16_mfe"] + 0.01),
                 "ci_lower_gt_0": bool(ci[0] > 0), "seed_wins_ge_2of3": bool(wins >= 2)}
        summary["datasets"][nm] = {"n_records": n, "per_seed": ps, "aggregate": agg,
                                   "delta_mea_v16": {"mean": float(np.mean(delta)), "ci95": ci},
                                   "seed_wins": wins, "gates": gates, "pass": all(gates.values())}
        (out_dir / f"{nm}.json").write_text(json.dumps(summary["datasets"][nm], indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"G5_DONE {json.dumps({nm: summary['datasets'][nm]['aggregate'] for nm in names})}", flush=True)


if __name__ == "__main__":
    main()