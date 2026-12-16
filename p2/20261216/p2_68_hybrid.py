#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.68 迭代思路2（混合）：LM 读出分数 + 热力学配对概率先验（RNAfold bpp）融合解码。

目标：跨数据集反超热力学模型。决策层 dm = w_lm*sigmoid(raw/T) + w_th*bpp_RNAfold + GC堆叠，
权重 (w_lm,w_th) 在 bpRNA val 校准（零样本到目标集不重校准）。消融：w_lm=0 纯热力学先验；
hybrid 若 > RNAfold 即证 LM 读出提供互补信号（方法学贡献）。
bpp = ViennaRNA fold_compound.pf().bpp()（配分函数配对概率，热力学先验，无训练）。
3 种子，逐序列 pair-F1。需 GPU(llr_env, giga)+ViennaRNA。产物 P2_68_hybrid/<ds>.json。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import RNA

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
OUT = BASE / "results" / "P2_68_hybrid"
SEEDS = [2701, 2702, 2703]
AVG4 = [11, 16, 22, 32]
D = 1280
ORDER = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
W_LM_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
W_TH_GRID = [0.25, 0.5, 1.0, 2.0]
ALPHABET = "ACGU"


def rnafold_bpp(ids):
    seq = "".join(ALPHABET[i] for i in ids)
    fc = RNA.fold_compound(seq)
    fc.pf()
    b = fc.bpp()
    n = len(ids)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            out[i - 1, j - 1] = float(b[i][j])
    return out


def decode_arm(raw, bpp, rec, w_lm, w_th, temperature, w_base):
    n = len(rec["ids"])
    dm = np.full((n, n), -1e9, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-raw / temperature))
    total = w_lm * p + w_th * bpp
    for i in range(n):
        for j in range(i + 4, n):
            if total[i, j] > 0:
                dm[i, j] = total[i, j]
    sb = p58.gc_stack_bonus(rec["ids"], w_base)
    return p25.normalize_pairs(p58.stacking_nussinov(dm, sb))


def evaluate(raws, bpps, recs, w_lm, w_th, temperature, w_base):
    f1s, prs, rcs = [], [], []
    for raw, bpp, rec in zip(raws, bpps, recs):
        pred = decode_arm(raw, bpp, rec, w_lm, w_th, temperature, w_base)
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
        print("P2.68 SKIP"); return
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    p43.TOP_LAYERS = AVG4
    # bpRNA val for weight calibration
    tr_pool, te_pool = p25.load_records()
    trn, val, te = p28.build_split(tr_pool, te_pool)
    for r in val:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    P42 = BASE / "results" / "P2_42_generalize" / "RiNALMo-giga" / "hidden_cache"
    manifest = json.loads((P42 / "manifest.json").read_text())
    hidden_val, _ = v9_load_hidden(P42, {"val": val}, manifest["layers"]["avg4"], sha)
    def encode(recs):
        return [p43.encode_ft(enc, r["ids"], args.device, False).float().cpu().numpy() for r in recs]
    names = [n for n in ORDER if (OUT_ROOT / n / "records.json").exists()]
    targets = {}
    for nm in names:
        recs = json.loads((OUT_ROOT / nm / "records.json").read_text())
        for r in recs:
            r["pairs"] = [tuple(p) for p in r["pairs"]]
        targets[nm] = recs
    print("P2.68 encoding targets + RNAfold bpp...", flush=True)
    tgt_hidden = {nm: encode(recs) for nm, recs in targets.items()}
    tgt_bpp = {nm: [rnafold_bpp(r["ids"]) for r in recs] for nm, recs in targets.items()}
    val_bpp = [rnafold_bpp(r["ids"]) for r in val]
    per_ds = {nm: {"per_seed": {}, "per_seq": {}} for nm in names}
    for seed in seeds:
        ck = torch.load(GIGA / f"heads_seed{seed}.pt", map_location=args.device)
        head = p25.JointMLP(D).to(args.device); head.load_state_dict(ck["head20"]); head.eval()
        calib = json.loads((GIGA / f"calib_seed{seed}.json").read_text())
        T = calib["params20"]["temperature"]; w_base = calib["w20"]
        # calibrate (w_lm,w_th) on val
        rv = [p25.score_all(head, torch.tensor(h, device=args.device), r["ids"], 0.5) for h, r in zip(hidden_val["val"], val)]
        best = (1.0, 1.0); best_key = (-1, -1); curve = []
        for w_lm in W_LM_GRID:
            for w_th in W_TH_GRID:
                mv = evaluate(rv, val_bpp, val, w_lm, w_th, T, w_base)
                curve.append({"w_lm": w_lm, "w_th": w_th, "val_f1": mv["f1"]})
                if (mv["f1"], mv["precision"]) > best_key:
                    best_key = (mv["f1"], mv["precision"]); best = (w_lm, w_th)
        w_lm, w_th = best
        for nm in names:
            recs = targets[nm]
            raw = [p25.score_all(head, torch.tensor(h, device=args.device), r["ids"], 0.5) for h, r in zip(tgt_hidden[nm], recs)]
            m_hyb = evaluate(raw, tgt_bpp[nm], recs, w_lm, w_th, T, w_base)
            m_th = evaluate(raw, tgt_bpp[nm], recs, 0.0, 1.0, T, w_base)  # pure thermodynamic prior
            m_lm = evaluate(raw, tgt_bpp[nm], recs, 1.0, 0.0, T, w_base)  # LM only
            per_ds[nm]["per_seed"][seed] = {"hybrid": m_hyb["f1"], "thermo_prior": m_th["f1"], "lm_only": m_lm["f1"], "w_lm": w_lm, "w_th": w_th}
            for a, mm in (("hybrid", m_hyb), ("thermo_prior", m_th), ("lm_only", m_lm)):
                per_ds[nm]["per_seq"].setdefault(a, {})[seed] = [float(x) for x in mm["per_sequence"]["f1"]]
            print(f"P2.68 {nm} seed{seed} " + json.dumps({k: round(per_ds[nm]['per_seed'][seed][k], 4) for k in ('hybrid', 'thermo_prior', 'lm_only')}) + f" w=({w_lm},{w_th})", flush=True)
    summary = {"seeds": seeds, "w_lm_grid": W_LM_GRID, "w_th_grid": W_TH_GRID, "datasets": {}}
    for nm in names:
        ps = per_ds[nm]["per_seed"]
        agg = {a: float(np.mean([ps[s][a] for s in seeds])) for a in ("hybrid", "thermo_prior", "lm_only")}
        summary["datasets"][nm] = {"n_records": len(targets[nm]), "per_seed": ps, "aggregate": agg,
                                   "weights_per_seed": {str(s): [ps[s]["w_lm"], ps[s]["w_th"]] for s in seeds}}
        (OUT / f"{nm}.json").write_text(json.dumps(summary["datasets"][nm], indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"P2.68_DONE {json.dumps({nm: {a: round(summary['datasets'][nm]['aggregate'][a], 4) for a in ('hybrid', 'thermo_prior', 'lm_only')} for nm in names})}", flush=True)


def v9_load_hidden(P42, records, layers, sha):
    import p2_27_solver_v9_listwise_v2 as v9
    return v9.load_p28_hidden(P42, records, layers, sha, "RiNALMo-giga")


if __name__ == "__main__":
    main()