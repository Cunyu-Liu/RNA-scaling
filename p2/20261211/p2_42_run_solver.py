#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 层A 通用求解器 runner：在外部模型表征上跑 v10/v14/v15，检验因果杠杆跨模型泛化。

每模型独立冻结老师（v9.train_teacher，v7-recipe hard-neg BCE，cache-generic，**不依赖 RNA-Sc**，
消除 v7 池老师训于 RNA-Sc 的混杂）→ 候选池 → 三臂：
  v10_frozen   = pool-aware pointwise 头（冻结外部 avg4 cache，K10）；
  v14_ft       = 外部编码器 top-4 相对深度微调 + JointMLP 头（p43.train_ft，TOP_LAYERS 按模型 override）；
  v15_ft_stack = v14 FT 打分 + GC 缩放序列依赖堆叠 DP（p58.calibrate_w/evaluate_gc，w_base val 校准）。
对照基线 = 各模型冻结老师 pointwise（v7 等价）。val 校准、freeze 后 test 一次、3 种子{2701,2702,2703}。

真实运行（29874 llr_env，需 GPU 授权 + 协调 rna-ft-eval 泳道）：
  PYTHONPATH=...pypath:rna-ft-eval:rna-sc-p2 HF_HOME=/root/hf_home \
  /home/cunyuliu/llr_env/bin/python p2_42_run_solver.py --model RiNALMo-micro --device cuda:0
--smoke：合成 cache + 合成编码器，CPU 微型，端到端跑通三臂代码路径（部署前冒烟，非真实指标）。
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402
from p2_42_external_adapter import load_external  # noqa: E402

BASE = p25.BASE
OUT_ROOT = BASE / "results" / "P2_42_generalize"
SEEDS = [2701, 2702, 2703]


def make_pools_k(net, hidden, recs, device, K):
    net.eval()
    pools = []
    with torch.no_grad():
        for h, rec in zip(hidden, recs):
            scores = p25.score_all(net, torch.tensor(h, device=device), rec["ids"], 0.5)
            pools.append(p25.candidate_pool(scores, K))
    return pools


def frozen_arm(hidden, records, device, seed, K=10):
    """每模型冻结老师 → K 池 → pool-aware pointwise 头 → val 校准 → test。返回 (metrics, raw_te, bonus_te, pools_te, params)。"""
    d = hidden["train"][0].shape[1]
    teacher, _ = v9.train_teacher(hidden["train"], records["train"], d, device, seed, f"teacher_K{K}")
    pools = {s: make_pools_k(teacher, hidden[s], records[s], device, K) for s in records}
    net, _ = v9.train_arm(hidden["train"], records["train"], pools["train"],
                          hidden["val"], records["val"], pools["val"], "pointwise", d, device, seed, f"v10_K{K}")
    raw_val, bonus_val = v9.arm_scores(net, hidden["val"], records["val"], device)
    params, _, _, _ = v9.calibrate(raw_val, bonus_val, records["val"], pools["val"])
    raw_te, bonus_te = v9.arm_scores(net, hidden["test"], records["test"], device)
    metrics = p26.evaluate(raw_te, bonus_te, records["test"], pools["test"], **params)
    return metrics, raw_te, bonus_te, pools["test"], params, raw_val, bonus_val, pools["val"]


def ft_arm(enc, head_d, records, pools, device, seed, top4, tag):
    """外部编码器 top-4 微调（复用 p43，TOP_LAYERS override）→ test 打分。"""
    p43.TOP_LAYERS = top4
    for p in enc.parameters():
        p.requires_grad = False
    for li in top4:
        for p in enc.blocks[li].parameters():
            p.requires_grad = True
    head = p25.JointMLP(head_d).to(device)
    p43.train_ft(enc, head, records["train"], pools["train"], records["val"], pools["val"], device, seed, tag)
    raw_val, bonus_val = p43.arm_scores_ft(enc, head, records["val"], device)
    raw_te, bonus_te = p43.arm_scores_ft(enc, head, records["test"], device)
    return raw_val, bonus_val, raw_te, bonus_te


def stack_arm(raw_val, bonus_val, raw_te, bonus_te, records, pools_val, pools_te):
    params, _, _, _ = v9.calibrate(raw_val, bonus_val, records["val"], pools_val)
    w_base, curve = p58.calibrate_w(raw_val, bonus_val, records["val"], pools_val, params)
    metrics = p58.evaluate_gc(raw_te, bonus_te, records["test"], pools_te, w_base, **params)
    return metrics, w_base, params


class SynthEncoder(nn.Module):
    """冒烟用合成编码器：确定性 embedding+blocks，暴露 .blocks 与 return_all_hiddens 接口。"""
    def __init__(self, d, n_layers):
        super().__init__()
        self.emb = nn.Embedding(4, d)
        self.blocks = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])

    def forward(self, ids, targets=None, return_all_hiddens=False):
        x = self.emb(ids)
        hiddens = []
        for blk in self.blocks:
            x = blk(x)
            hiddens.append(x)
        return None, None, hiddens


def setup_smoke():
    device, d, n_layers = "cpu", 16, 4
    rng = random.Random(p28.SPLIT_SEED)
    np_rng = np.random.default_rng(p28.SPLIT_SEED)
    train_pool, hmap_tr = p28.make_synthetic(40, d, rng, np_rng)
    test_pool, hmap_te = p28.make_synthetic(8, d, rng, np_rng)
    hmap = {**hmap_tr, **hmap_te}
    trn, val, te = p28.build_split(train_pool, test_pool, n_total=30, n_val=6, n_test=6)
    records = {"train": trn, "val": val, "test": te}
    hidden = {s: [hmap[p28.record_signature(r)] for r in recs] for s, recs in records.items()}
    enc = SynthEncoder(d, n_layers).to(device)
    top4 = list(range(n_layers - 4, n_layers))
    v9.TEACHER_EPOCHS = 2; v9.MAX_EPOCHS = 2; v9.PATIENCE = 1
    p43.MAX_EPOCHS = 2; p43.PATIENCE = 1
    return records, hidden, enc, top4, device


def setup_real(model_key, device):
    records_full = build_records()
    cache = OUT_ROOT / model_key / "hidden_cache"
    manifest = json.loads((cache / "manifest.json").read_text())
    top4 = manifest["layers"]["avg4"]
    weight_sha = manifest["encoder_weight_sha256"]
    hidden, _ = v9.load_p28_hidden(cache, records_full, top4, weight_sha, model_key)
    enc, sha2, top4b = load_external(model_key, device)
    if sha2 != weight_sha or top4b != top4:
        raise RuntimeError(f"external encoder/cache mismatch for {model_key}")
    return records_full, hidden, enc, top4, device


def build_records():
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"unexpected split sizes {len(trn)}/{len(val)}/{len(te)}")
    return {"train": trn, "val": val, "test": te}


def paired_ci(deltas, seed, draws=2000):
    rng = np.random.default_rng(seed)
    arr = np.asarray(deltas, dtype=float)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    est = arr[idx].mean(axis=1)
    return [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


ARMS4 = ["baseline_frozen", "v10_frozen", "v14_ft", "v15_ft_stack"]


def run_model(model_key, records, hidden, enc, top4, device, seeds, out_dir):
    d = hidden["train"][0].shape[1]
    results = {}
    per_seq = {arm: {} for arm in ARMS4}
    for seed in seeds:
        # v10 冻结 pool-aware（K10），同时产出冻结老师 K10 池供 FT 复用
        m10, raw10, bon10, pte10, params10, rv10, bv10, pv10 = frozen_arm(hidden, records, device, seed, K=10)
        # 冻结老师基线（pointwise，无 pool-aware）：用同一老师直接打分
        teacher, _ = v9.train_teacher(hidden["train"], records["train"], d, device, seed, "baseline_teacher")
        pools_base = {s: make_pools_k(teacher, hidden[s], records[s], device, 10) for s in records}
        rb, bb = v9.arm_scores(teacher, hidden["test"], records["test"], device)
        pb, _, _, _ = v9.calibrate(*v9.arm_scores(teacher, hidden["val"], records["val"], device), records["val"], pools_base["val"])
        m_base = p26.evaluate(rb, bb, records["test"], pools_base["test"], **pb)
        # v14 FT（K10 池）+ v15 FT+堆叠
        rv14, bv14, rt14, bt14 = ft_arm(enc, d, records, pools_base, device, seed, top4, f"v14_{model_key}")
        params14, _, _, _ = v9.calibrate(rv14, bv14, records["val"], pools_base["val"])
        m14 = p26.evaluate(rt14, bt14, records["test"], pools_base["test"], **params14)
        m15, w15, _ = stack_arm(rv14, bv14, rt14, bt14, records, pools_base["val"], pools_base["test"])
        results[seed] = {"baseline_frozen": m_base["f1"], "v10_frozen": m10["f1"],
                         "v14_ft": m14["f1"], "v15_ft_stack": m15["f1"], "w_base_v15": w15,
                         "v15_precision": m15["precision"], "v15_recall": m15["recall"]}
        for arm, m in (("baseline_frozen", m_base), ("v10_frozen", m10), ("v14_ft", m14), ("v15_ft_stack", m15)):
            per_seq[arm][seed] = [float(x) for x in m["per_sequence"]["f1"]]
        print(f"P2_42_RUN {model_key} seed{seed} {json.dumps(results[seed])}", flush=True)
    agg = {arm: float(np.mean([results[s][arm] for s in seeds])) for arm in ARMS4}
    n = len(records["test"])
    seedmean = {arm: [float(np.mean([per_seq[arm][s][i] for s in seeds])) for i in range(n)] for arm in ARMS4}
    d_v15_base = [seedmean["v15_ft_stack"][i] - seedmean["baseline_frozen"][i] for i in range(n)]
    d_v15_v10 = [seedmean["v15_ft_stack"][i] - seedmean["v10_frozen"][i] for i in range(n)]
    paired = {"delta_v15_baseline": {"mean_delta": float(np.mean(d_v15_base)), "ci95": paired_ci(d_v15_base, 4201)},
              "delta_v15_v10": {"mean_delta": float(np.mean(d_v15_v10)), "ci95": paired_ci(d_v15_v10, 4202)}}
    gates = {"delta_v15_baseline_ci_lower_gt_0": bool(paired["delta_v15_baseline"]["ci95"][0] > 0),
             "v15_mean_ge_baseline": bool(agg["v15_ft_stack"] >= agg["baseline_frozen"])}
    summary = {"model": model_key, "top4": top4, "hidden_dim": d, "seeds": seeds,
               "per_seed": results, "aggregate_test150": agg,
               "per_sequence_f1": {arm: {str(s): per_seq[arm][s] for s in seeds} for arm in ARMS4},
               "paired_bootstrap_test150": paired, "gates": gates,
               "delta_v15_baseline": agg["v15_ft_stack"] - agg["baseline_frozen"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{model_key}.json").write_text(json.dumps(summary, indent=1))
    print(f"P2_42_MODEL_DONE {model_key} {json.dumps(agg)} delta_v15_baseline_ci={paired['delta_v15_baseline']['ci95']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="RiNALMo-micro")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.smoke:
        records, hidden, enc, top4, device = setup_smoke()
        out_root = Path(args.out) if args.out else HERE / "p2_42_run_smoke"
        model_key = "synthetic-smoke"
        seeds = seeds[:1]
    else:
        records, hidden, enc, top4, device = setup_real(args.model, args.device)
        out_root = Path(args.out) if args.out else OUT_ROOT
        model_key = args.model
    run_model(model_key, records, hidden, enc, top4, device, seeds, out_root)


if __name__ == "__main__":
    main()