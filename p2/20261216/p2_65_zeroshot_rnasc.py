#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G3：RNA-Sc-650M 求解器零样本到多数据集（v15 + v16/focal）。

零样本=目标集不重训/不重校准。候选池老师=冻结 v7（jointmlp_best.pt，与 P2.58 一致）；
v15=P43 FT ckpt(top4[24-27]) + K10 池 + GC 堆叠（params_v15/w_base_v15 取自 P58 bpRNA-val 冻结）；
v16=P45 FT20F focal ckpt + K20 池 + GC 堆叠（params_ft20f/w_base_ft20f 取自 P58）。
baseline_frozen=冻结 v7 老师 pointwise + v8 校准（K10 池，无 FT/堆叠）。
3 种子{2701,2702,2703}，逐序列 pair-F1 macro，配对 bootstrap CI。freeze-before-test，每集每臂每种子一次。
真实运行需 GPU（wait_gpu 机会调度）。产物 results/P2_65_generalize/rnasc/<ds>.json + summary。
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
from p2_42_run_solver import make_pools_k, paired_ci  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_65_generalize"
P43_OUT = BASE / "results" / "P2_43_top_finetune"
P45_OUT = BASE / "results" / "P2_45_focal_k20"
P58_SUM = BASE / "results" / "P2_58_focal_stack" / "summary.json"
V8_JSON = BASE / "results" / "P2_26_solver_v8" / "solver_v8_calibration.json"
AVG4 = [9, 14, 18, 27]
TOP4 = [24, 25, 26, 27]
SEEDS = [2701, 2702, 2703]
ARMS = ["baseline_frozen", "v15_ft_stack", "v16_focal_stack"]


def encode_hidden(enc, recs, layers, device):
    p43.TOP_LAYERS = layers
    out = []
    with torch.no_grad():
        for rec in recs:
            out.append(p43.encode_ft(enc, rec["ids"], device, False).float().cpu().numpy())
    return out


def load_target(name):
    recs = json.loads((OUT_ROOT / name / "records.json").read_text())
    for r in recs:
        r["pairs"] = [tuple(p) for p in r["pairs"]]
    return recs


def reset_top(enc, base_top):
    for li in TOP4:
        enc.blocks[li].load_state_dict(base_top[li])


def run_dataset(name, enc, base_top, v7_net, v8_params, p58models, device, seeds):
    recs = load_target(name)
    reset_top(enc, base_top)  # 还原冻结 top4（avg4 含 L27∈top4，须先还原再编码冻结 hidden）
    torch.cuda.empty_cache()
    p43.TOP_LAYERS = AVG4
    frozen_hidden = encode_hidden(enc, recs, AVG4, device)
    pools10 = make_pools_k(v7_net, frozen_hidden, recs, device, 10)
    pools20 = make_pools_k(v7_net, frozen_hidden, recs, device, 20)
    raw_v7, bon_v7 = v9.arm_scores(v7_net, frozen_hidden, recs, device)
    per_seed = {}
    per_seq = {a: {} for a in ARMS}
    for seed in seeds:
        m = p58models[f"seed{seed}"]
        # baseline frozen v7 + v8 calib (K10)
        m_base = p26.evaluate(raw_v7, bon_v7, recs, pools10, **v8_params)
        # v15: P43 FT ckpt + K10 + GC stack
        head = p25.JointMLP(1408).to(device)
        p58.load_model(enc, head, str(P43_OUT / f"finetune_FT_seed{seed}.pt"), device)
        p43.TOP_LAYERS = TOP4
        raw15, bon15 = p43.arm_scores_ft(enc, head, recs, device)
        m15 = p58.evaluate_gc(raw15, bon15, recs, pools10, m["w_base_v15"], **m["params_v15"])
        # v16: P45 FT20F focal ckpt + K20 + GC stack
        head20 = p25.JointMLP(1408).to(device)
        p58.load_model(enc, head20, str(P45_OUT / f"finetune_FT20F_seed{seed}.pt"), device)
        p43.TOP_LAYERS = TOP4
        raw16, bon16 = p43.arm_scores_ft(enc, head20, recs, device)
        m16 = p58.evaluate_gc(raw16, bon16, recs, pools20, m["w_base_ft20f"], **m["params_ft20f"])
        per_seed[seed] = {"baseline_frozen": m_base["f1"], "v15_ft_stack": m15["f1"],
                          "v16_focal_stack": m16["f1"],
                          "v15_precision": m15["precision"], "v15_recall": m15["recall"],
                          "v16_precision": m16["precision"], "v16_recall": m16["recall"]}
        for a, mm in (("baseline_frozen", m_base), ("v15_ft_stack", m15), ("v16_focal_stack", m16)):
            per_seq[a][seed] = [float(x) for x in mm["per_sequence"]["f1"]]
        # 还原冻结 top4 供下一 seed（不重载整编码器，避免显存累积 OOM）
        del head, head20
        reset_top(enc, base_top)
        torch.cuda.empty_cache()
        p43.TOP_LAYERS = AVG4
        print(f"G3 {name} seed{seed} {json.dumps(per_seed[seed])}", flush=True)
    n = len(recs)
    seedmean = {a: [float(np.mean([per_seq[a][s][i] for s in seeds])) for i in range(n)] for a in ARMS}
    agg = {a: float(np.mean([per_seed[s][a] for s in seeds])) for a in ARMS}
    sd = {a: float(np.std([per_seed[s][a] for s in seeds], ddof=1)) for a in ARMS}
    d15 = [seedmean["v15_ft_stack"][i] - seedmean["baseline_frozen"][i] for i in range(n)]
    d16 = [seedmean["v16_focal_stack"][i] - seedmean["baseline_frozen"][i] for i in range(n)]
    d1615 = [seedmean["v16_focal_stack"][i] - seedmean["v15_ft_stack"][i] for i in range(n)]
    paired = {"delta_v15_baseline": {"mean": float(np.mean(d15)), "ci95": paired_ci(d15, 6511)},
              "delta_v16_baseline": {"mean": float(np.mean(d16)), "ci95": paired_ci(d16, 6512)},
              "delta_v16_v15": {"mean": float(np.mean(d1615)), "ci95": paired_ci(d1615, 6513)}}
    return {"dataset": name, "n_records": n, "seeds": seeds, "per_seed": per_seed,
            "aggregate": agg, "sd": sd, "paired_bootstrap": paired,
            "best_arm": max(ARMS, key=lambda a: agg[a]),
            "per_sequence_f1": {a: {str(s): per_seq[a][s] for s in seeds} for a in ARMS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--datasets", default=None, help="comma list; default all parsed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU fallback forbidden")
    out_root = Path(args.out) if args.out else OUT_ROOT / "rnasc"
    out_root.mkdir(parents=True, exist_ok=True)
    p58models = json.loads(P58_SUM.read_text())["models"]
    v8_params = json.loads(V8_JSON.read_text())["selected_params"]
    enc, _ = p43.load_frozen_encoder(args.device)
    base_top = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in TOP4}
    v7_net = p25.JointMLP(1408).to(args.device)
    v7_net.load_state_dict(torch.load(p25.V7_DIR / "jointmlp_best.pt", map_location=args.device))
    v7_net.eval()
    if args.datasets:
        names = args.datasets.split(",")
    else:
        # 小数据集优先，rfam_fam(10420) 默认排除（Rfam 用 rfam_temporal 代表；rfam_fam 需显式 --datasets）
        order = ["bprna_test150", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard", "testsetb", "rfam_temporal", "bprna_ts0", "archiveii"]
        names = [n for n in order if (OUT_ROOT / n / "records.json").exists()]
    summary = {}
    for name in names:
        ds_out = out_root / f"{name}.json"
        if ds_out.exists():
            print(f"G3 SKIP {name} (exists)", flush=True)
            summary[name] = json.loads(ds_out.read_text())["aggregate"]
            continue
        res = run_dataset(name, enc, base_top, v7_net, v8_params, p58models, args.device, seeds)
        ds_out.write_text(json.dumps(res, indent=1))
        summary[name] = res["aggregate"]
        print(f"G3_DATASET_DONE {name} {json.dumps(res['aggregate'])} best={res['best_arm']}", flush=True)
    (out_root / "rnasc_summary.json").write_text(json.dumps(
        {"model": "RNA-Sc-650M_s17", "arms": ARMS, "per_dataset": summary,
         "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    print("G3_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()