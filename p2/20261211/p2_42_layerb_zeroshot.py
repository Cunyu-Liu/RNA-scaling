#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 层B 零样本评测：bpRNA 训练的 v15 求解器零样本应用到独立数据集（ArchiveII/testsetB）。

协议（与 RNA-Sc 管线一致，零样本=不在目标集上重训/重校准）：
  冻结老师（bpRNA 训的 jointmlp_PW）在目标 frozen avg4 上生成 K10 候选池；
  v15 FT 头（bpRNA 训的 finetune_FT ckpt top-4[24-27]+head）在目标 FT top4 上打分；
  用 bpRNA val 校准的 selected_params + w_base（P2.50 summary）直接 GC 堆叠解码 → pair-F1。
  baseline = 冻结 PW 头同池解码（无堆叠）。报告每数据集 v15 vs baseline F1（3 种子）。
真实运行需 GPU（RNA-Sc-650M 前向 ArchiveII 2466/testsetB 428）+ 授权。--smoke 合成 CPU 验证接线。
"""
import argparse
import json
import sys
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
from p2_42_run_solver import make_pools_k  # noqa: E402

BASE = p25.BASE
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
P43_OUT = BASE / "results" / "P2_43_top_finetune"
P50_OUT = BASE / "results" / "P2_50_seq_stack"
OUT_ROOT = BASE / "results" / "P2_42_generalize"
AVG4 = [9, 14, 18, 27]
TOP4 = [24, 25, 26, 27]
SEEDS = [2701, 2702, 2703]
DATASETS = {"archiveii": OUT_ROOT / "layerB_archiveii" / "records.json",
            "testsetb": OUT_ROOT / "layerB_testsetb" / "records.json"}


def encode_hidden(enc, recs, layers, device):
    p43.TOP_LAYERS = layers
    out = []
    with torch.no_grad():
        for rec in recs:
            h = p43.encode_ft(enc, rec["ids"], device, False)
            out.append(h.float().cpu().numpy())
    return out


def load_target(name):
    recs = json.loads(DATASETS[name].read_text())
    for r in recs:
        r["pairs"] = [tuple(p) for p in r["pairs"]]  # JSON list -> tuple (p26.evaluate set() hashable)
    return recs


def run_real(device, seeds, out_root):
    p50 = json.loads((P50_OUT / "summary.json").read_text())
    enc, _ = p43.load_frozen_encoder(device)
    d = 1408
    results = {}
    for dsname in DATASETS:
        recs = load_target(dsname)
        # 冻结 avg4（FT ckpt 加载前=原始预训练权重）
        frozen_hidden = encode_hidden(enc, recs, AVG4, device)
        per_seed = {}
        for seed in seeds:
            entry = p50["models"][f"FT_seed{seed}"]
            params = entry["selected_params"]; w_base = entry["w_base"]
            # 冻结 PW 老师头 → 候选池
            pw = p25.JointMLP(d).to(device)
            pw.load_state_dict(torch.load(P43_OUT / f"jointmlp_PW_seed{seed}.pt", map_location=device))
            pw.eval()
            pools = make_pools_k(pw, frozen_hidden, recs, device, 10)
            raw_pw, bon_pw = v9.arm_scores(pw, frozen_hidden, recs, device)
            m_base = p26.evaluate(raw_pw, bon_pw, recs, pools, **params)
            # 加载 v15 FT ckpt → FT top4 打分 → 堆叠解码
            head = p25.JointMLP(d).to(device)
            cp = entry["checkpoint"]
            cp = cp if Path(cp).is_absolute() else str(P43_OUT / cp)
            p58.load_model(enc, head, cp, device)
            p43.TOP_LAYERS = TOP4
            raw_ft, bon_ft = p43.arm_scores_ft(enc, head, recs, device)
            m_v15 = p58.evaluate_gc(raw_ft, bon_ft, recs, pools, w_base, **params)
            per_seed[seed] = {"baseline_frozen": m_base["f1"], "v15_ft_stack": m_v15["f1"],
                              "v15_precision": m_v15["precision"], "v15_recall": m_v15["recall"]}
            print(f"P2_42_LAYERB {dsname} seed{seed} {json.dumps(per_seed[seed])}", flush=True)
            # 还原冻结权重供下一 seed/数据集（reload 原始 enc）
            enc, _ = p43.load_frozen_encoder(device)
        agg = {a: float(np.mean([per_seed[s][a] for s in seeds])) for a in ["baseline_frozen", "v15_ft_stack"]}
        results[dsname] = {"n_records": len(recs), "per_seed": per_seed, "aggregate": agg,
                           "delta_v15_baseline": agg["v15_ft_stack"] - agg["baseline_frozen"]}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "layerb_zeroshot_summary.json").write_text(json.dumps(results, indent=1))
    print(f"P2_42_LAYERB_DONE {json.dumps({k: v['aggregate'] for k, v in results.items()})}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out_root = Path(args.out) if args.out else OUT_ROOT
    run_real(args.device, seeds, out_root)


if __name__ == "__main__":
    main()