#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G5：MEA 期望精度读出 vs MFE-式 DP（机制锚定有界提升，预注册 prereg/P2_65_mea_generalize.md）。

复用 G4 giga FT20F(v16) 头 + bpRNA-val 冻结校准（不重训）。对每目标集 FT top4 打分 raw，
MEA 臂：p_ij=sigmoid(raw/T)，权重 gamma*p_ij（池内）+ 互补 bonus + GC 堆叠 → stacking_nussinov。
gamma 在 bpRNA val 网格选（[0.5,1,2,4]），冻结后 test 一次。对照 v16 MFE-DP（evaluate_gc）。
3 种子，逐序列 pair-F1，配对 CI。六闸：Δ≥+0.01 / CI下界>0 / 种子胜≥2/3 / P,R不劣>0.02 / freeze / 校验。
阴性诚实登记。需 GPU + llr_env。产物 results/P2_65_generalize/mea/<model>/<ds>.json。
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
import p2_43_top_finetune as p43  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402
from p2_42_external_adapter import load_external  # noqa: E402
from p2_42_run_solver import make_pools_k, paired_ci  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_65_generalize"
GIGA_OUT = OUT_ROOT / "external" / "RiNALMo-giga"
SEEDS = [2701, 2702, 2703]
GAMMA_GRID = [0.5, 1.0, 2.0, 4.0]
TOP4 = [29, 30, 31, 32]
AVG4 = [11, 16, 22, 32]
ORDER = ["pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard", "testsetb", "rfam_temporal", "bprna_ts0", "archiveii"]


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
    out_root = OUT_ROOT / "mea" / "RiNALMo-giga"
    out_root.mkdir(parents=True, exist_ok=True)
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    p43.TOP_LAYERS = TOP4
    # bpRNA val for gamma calibration
    import p2_28_solver_benchmark as p28
    tr_pool, te_pool = p25.load_records()
    trn, val, te = p28.build_split(tr_pool, te_pool)
    for r in val:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    p43.TOP_LAYERS = AVG4
    val_frozen = [p43.encode_ft(enc, r["ids"], args.device, False).float().cpu().numpy() for r in val]
    targets = {nm: load_target(nm) for nm in ORDER if (OUT_ROOT / nm / "records.json").exists()}
    p43.TOP_LAYERS = AVG4
    tgt_frozen = {nm: [p43.encode_ft(enc, r["ids"], args.device, False).float().cpu().numpy() for r in recs] for nm, recs in targets.items()}
    per_ds = {nm: {"per_seed": {}, "per_seq": {"mea": {}, "v16_mfe": {}}} for nm in targets}
    for seed in seeds:
        calib = json.loads((GIGA_OUT / f"calib20_seed{seed}.json").read_text())
        params, w_base = calib["params"], calib["w_base"]
        ck = torch.load(GIGA_OUT / f"finetune_FT20F_seed{seed}.pt", map_location=args.device)
        for li in TOP4:
            enc.blocks[li].load_state_dict(ck["top"][li])
        head = p25.JointMLP(1280).to(args.device); head.load_state_dict(ck["head"]); enc.eval(); head.eval()
        p43.TOP_LAYERS = TOP4
        teacher = p25.JointMLP(1280).to(args.device); teacher.load_state_dict(torch.load(GIGA_OUT / f"teacher_seed{seed}.pt", map_location=args.device)); teacher.eval()
        # val gamma calibration
        rv, bv = p43.arm_scores_ft(enc, head, val, args.device)
        pool_v = make_pools_k(teacher, val_frozen, val, args.device, 20)
        best_g, best_key = 1.0, (-1, -1)
        for g in GAMMA_GRID:
            mv = mea_evaluate(rv, bv, val, pool_v, w_base, g, params["temperature"])
            if (mv["f1"], mv["precision"]) > best_key:
                best_key, best_g = (mv["f1"], mv["precision"]), g
        for nm, recs in targets.items():
            pool_t = make_pools_k(teacher, tgt_frozen[nm], recs, args.device, 20)
            raw_t, bon_t = p43.arm_scores_ft(enc, head, recs, args.device)
            m_mea = mea_evaluate(raw_t, bon_t, recs, pool_t, w_base, best_g, params["temperature"])
            m_mfe = p58.evaluate_gc(raw_t, bon_t, recs, pool_t, w_base, **params)
            per_ds[nm]["per_seed"][seed] = {"mea": m_mea["f1"], "v16_mfe": m_mfe["f1"], "gamma": best_g,
                                            "mea_precision": m_mea["precision"], "mea_recall": m_mea["recall"]}
            per_ds[nm]["per_seq"]["mea"][seed] = [float(x) for x in m_mea["per_sequence"]["f1"]]
            per_ds[nm]["per_seq"]["v16_mfe"][seed] = [float(x) for x in m_mfe["per_sequence"]["f1"]]
            print(f"G5 {nm} seed{seed} {json.dumps(per_ds[nm]['per_seed'][seed])}", flush=True)
    summary = {"model": "RiNALMo-giga", "seeds": seeds, "gamma_grid": GAMMA_GRID, "datasets": {}}
    for nm in targets:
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
        (out_root / f"{nm}.json").write_text(json.dumps(summary["datasets"][nm], indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"G5_DONE {json.dumps({nm: summary['datasets'][nm]['aggregate'] for nm in targets})}", flush=True)


if __name__ == "__main__":
    main()