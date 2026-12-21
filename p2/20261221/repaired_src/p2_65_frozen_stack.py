#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G4-fast：giga 冻结 pool-aware 头 + GC 堆叠零样本（无编码器 FT，快~6×）。

依据 P2.42：giga FT 增益极小（test150 frozen 0.8042 vs FT 0.8049，+0.0007），冻结+堆叠几乎等效。
冻结 enc 各种子相同 → 目标集冻结 avg4 hidden 只编码一次共享。头在 bpRNA 冻结 cache 上训（v9.train_arm
pointwise pool-BCE，无编码器前向，快）。校准 val[:40] 子集提速（零样本校准近似，登记 caveat）。
两臂：frozen_K10_stack / frozen_K20_stack（BCE 冻结头 + GC 堆叠）。baseline=冻结老师 pointwise。
3 种子，逐序列 pair-F1，配对 CI。需 GPU + llr_env。产物 external_fast/RiNALMo-giga/<ds>.json。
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
P42_CACHE = BASE / "results" / "P2_42_generalize" / "RiNALMo-giga" / "hidden_cache"
SEEDS = [2701, 2702, 2703]
AVG4 = [29, 30, 31, 32]
D = 1280
VAL_SUB = 25
ORDER = ["pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard", "testsetb", "rfam_temporal", "bprna_ts0", "archiveii"]
ARMS = ["baseline_frozen", "frozen_K10_stack", "frozen_K20_stack"]


def encode_frozen(enc, recs, device):
    p43.TOP_LAYERS = AVG4
    return [p43.encode_ft(enc, r["ids"], device, False).float().cpu().numpy() for r in recs]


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
    out_dir = OUT_ROOT / "external_fast" / "RiNALMo-giga"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists():
        print("G4fast SKIP (summary exists)", flush=True); return
    enc, sha, _ = load_external("RiNALMo-giga", args.device)
    records = {}
    tr_pool, te_pool = p25.load_records()
    trn, val, te = p28.build_split(tr_pool, te_pool)
    records = {"train": trn, "val": val, "test": te}
    manifest = json.loads((P42_CACHE / "manifest.json").read_text())
    if manifest["layers"]["avg4"] != AVG4: raise RuntimeError("giga layers mismatch")
    hidden, _ = v9.load_p28_hidden(P42_CACHE, records, manifest["layers"]["avg4"], sha, "RiNALMo-giga")
    names = [n for n in ORDER if (OUT_ROOT / n / "records.json").exists()]
    targets = {nm: load_target(nm) for nm in names}
    print(f"G4fast encoding target frozen avg4 (once)...", flush=True)
    tgt_frozen = {nm: encode_frozen(enc, recs, args.device) for nm, recs in targets.items()}
    val_sub = val[:VAL_SUB]
    hid_val_sub = hidden["val"][:VAL_SUB]
    per_ds = {nm: {"per_seed": {}, "per_seq": {a: {} for a in ARMS}} for nm in names}
    for seed in seeds:
        teacher, _ = v9.train_teacher(hidden["train"], records["train"], D, args.device, seed, f"teacher_giga_fast")
        pools10 = {s: make_pools_k(teacher, hidden[s], records[s], args.device, 10) for s in records}
        pools20 = {s: make_pools_k(teacher, hidden[s], records[s], args.device, 20) for s in records}
        head10, _ = v9.train_arm(hidden["train"], records["train"], pools10["train"], hidden["val"], records["val"], pools10["val"], "pointwise", D, args.device, seed, "frozenK10")
        head20, _ = v9.train_arm(hidden["train"], records["train"], pools20["train"], hidden["val"], records["val"], pools20["val"], "pointwise", D, args.device, seed, "frozenK20")
        torch.save({"teacher": teacher.state_dict(), "head10": head10.state_dict(), "head20": head20.state_dict()}, out_dir / f"heads_seed{seed}.pt")
        # calibrate on val subset
        rv10, bv10 = v9.arm_scores(head10, hid_val_sub, val_sub, args.device)
        p10sub = pools10["val"][:VAL_SUB]
        params10, _, _, _ = v9.calibrate(rv10, bv10, val_sub, p10sub)
        w10, _ = p58.calibrate_w(rv10, bv10, val_sub, p10sub, params10)
        rv20, bv20 = v9.arm_scores(head20, hid_val_sub, val_sub, args.device)
        p20sub = pools20["val"][:VAL_SUB]
        params20, _, _, _ = v9.calibrate(rv20, bv20, val_sub, p20sub)
        w20, _ = p58.calibrate_w(rv20, bv20, val_sub, p20sub, params20)
        rbt, bbt = v9.arm_scores(teacher, hid_val_sub, val_sub, args.device)
        pb, _, _, _ = v9.calibrate(rbt, bbt, val_sub, p10sub)
        (out_dir / f"calib_seed{seed}.json").write_text(json.dumps({"params10": params10, "w10": w10, "params20": params20, "w20": w20, "pb": pb, "val_sub": VAL_SUB}))
        for nm in names:
            recs = targets[nm]
            pool10t = make_pools_k(teacher, tgt_frozen[nm], recs, args.device, 10)
            pool20t = make_pools_k(teacher, tgt_frozen[nm], recs, args.device, 20)
            rb, bb = v9.arm_scores(teacher, tgt_frozen[nm], recs, args.device)
            m_base = p26.evaluate(rb, bb, recs, pool10t, **pb)
            r10, b10 = v9.arm_scores(head10, tgt_frozen[nm], recs, args.device)
            m10 = p58.evaluate_gc(r10, b10, recs, pool10t, w10, **params10)
            r20, b20 = v9.arm_scores(head20, tgt_frozen[nm], recs, args.device)
            m20 = p58.evaluate_gc(r20, b20, recs, pool20t, w20, **params20)
            entry = {"baseline_frozen": m_base["f1"], "frozen_K10_stack": m10["f1"], "frozen_K20_stack": m20["f1"],
                     "k10_precision": m10["precision"], "k10_recall": m10["recall"], "k20_precision": m20["precision"], "k20_recall": m20["recall"]}
            per_ds[nm]["per_seed"][seed] = entry
            for a, mm in (("baseline_frozen", m_base), ("frozen_K10_stack", m10), ("frozen_K20_stack", m20)):
                per_ds[nm]["per_seq"][a][seed] = [float(x) for x in mm["per_sequence"]["f1"]]
            print(f"G4fast {nm} seed{seed} {json.dumps(entry)}", flush=True)
    summary = {"model": "RiNALMo-giga", "method": "frozen pool-aware head + GC stack (no encoder FT; P2.42 FT gain negligible)",
               "val_sub": VAL_SUB, "seeds": seeds, "arms": ARMS, "encoder_sha256": sha, "datasets": {}}
    for nm in names:
        ps = per_ds[nm]["per_seed"]; n = len(targets[nm])
        agg = {a: float(np.mean([ps[s][a] for s in seeds])) for a in ARMS}
        sd = {a: float(np.std([ps[s][a] for s in seeds], ddof=1)) for a in ARMS}
        sm = {a: [float(np.mean([per_ds[nm]["per_seq"][a][s][i] for s in seeds])) for i in range(n)] for a in ARMS}
        best = max(ARMS, key=lambda a: agg[a])
        delta = [sm[best][i] - sm["baseline_frozen"][i] for i in range(n)]
        summary["datasets"][nm] = {"n_records": n, "per_seed": ps, "aggregate": agg, "sd": sd, "best_arm": best,
                                   "delta_best_baseline": {"mean": float(np.mean(delta)), "ci95": paired_ci(delta, 6541)}}
        (out_dir / f"{nm}.json").write_text(json.dumps(summary["datasets"][nm], indent=1))
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"G4fast_DONE {json.dumps({nm: summary['datasets'][nm]['aggregate'] for nm in names})}", flush=True)


if __name__ == "__main__":
    main()