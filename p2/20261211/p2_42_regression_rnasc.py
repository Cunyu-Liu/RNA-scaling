#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 runner 回归校验：通用 runner 的冻结 v10 臂指向 RNA-Sc-650M 真实 P2.28 cache，
检验是否复现已知 v10=0.6117（3 种子均值）。证明新接线（每模型老师→池→pool-aware 头→val 校准→test）
忠实于已验证的 RNA-Sc 管线，跨模型应用可信。CPU（cache 上 MLP+DP，无模型前向）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)  # CPU 逐序列微型 MLP：单线程避免多线程同步开销灾难
import os
DEVICE = os.environ.get("REGRESSION_DEVICE", "cuda:0")  # 冻结臂用现有 cache+小 MLP，GPU 轻量（<1GB）；CPU 全矩阵打分过慢

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
from p2_42_run_solver import frozen_arm, build_records  # noqa: E402

BASE = p25.BASE
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
OUT = BASE / "results" / "P2_42_generalize"
SEEDS = [2701, 2702, 2703]
V10_MEAN = 0.6117
TOL = 0.01


def main():
    cache = P28_OUT / "hidden_cache"
    m = json.loads((cache / "manifest.json").read_text())
    records = build_records()
    hidden, _ = v9.load_p28_hidden(cache, records, m["layers"]["avg4"],
                                   m["encoder_weight_sha256"], "RNA-Sc-650M_s17")
    d = hidden["train"][0].shape[1]
    print(f"REGRESSION_START dim={d} avg4={m['layers']['avg4']} seeds={SEEDS}", flush=True)
    per = {}
    t0 = time.time()
    for seed in SEEDS:
        metrics, *_ = frozen_arm(hidden, records, DEVICE, seed, K=10)
        per[seed] = metrics["f1"]
        print(f"REGRESSION_SEED {seed} v10_f1={metrics['f1']:.4f} P={metrics['precision']:.4f} "
              f"R={metrics['recall']:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
    mean = float(np.mean(list(per.values())))
    delta = mean - V10_MEAN
    passed = abs(delta) <= TOL
    summary = {"protocol": "P2.42 runner regression on RNA-Sc-650M P2.28 cache; frozen v10 arm vs known 0.6117",
               "per_seed_v10_f1": per, "mean_v10_f1": mean, "reference_v10": V10_MEAN,
               "delta": delta, "tol": TOL, "pass": passed,
               "interpretation": "runner frozen-arm wiring faithful to validated RNA-Sc pipeline" if passed
               else "MISMATCH: runner wiring deviates from validated pipeline; investigate before cross-model use"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "regression_rnasc.json").write_text(json.dumps(summary, indent=1))
    print(f"REGRESSION_DONE {json.dumps({'mean': mean, 'reference': V10_MEAN, 'delta': delta, 'pass': passed})}", flush=True)


if __name__ == "__main__":
    main()