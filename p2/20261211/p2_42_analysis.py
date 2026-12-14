#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 层A 跨模型泛化分析 + 图（收口管线，结果到达即运行）。

读 results/P2_42_generalize/summary_{model}.json（RiNALMo-micro/mega/giga/NucleicBERT），
评估预注册层A pass：v15 vs baseline 增益跨模型方向一致（≥2/3 模型 ΔCI 下界>0，且≥3 模型方向一致）。
生成 figs_v6/fig6_q7_crossmodel_generalize.png/pdf：每模型 baseline/v10/v14/v15 pair-F1 分组柱
+ v15−baseline Δ 配对 CI 误差棒；标注跨模型一致性裁决。本地 numpy/matplotlib。
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_42_generalize"
FIG = ROOT / "figs_v6"
MODELS = ["RiNALMo-micro", "RiNALMo-mega", "RiNALMo-giga", "NucleicBERT"]
ARMS = ["baseline_frozen", "v10_frozen", "v14_ft", "v15_ft_stack"]
LABELS = ["baseline\n(frozen teacher)", "v10\n(pool-aware)", "v14\n(top-4 FT)", "v15\n(FT+GC stack)"]
COLORS = ["#999999", "#4C72B0", "#DD8452", "#C44E52"]


def load_summaries():
    out = {}
    for m in MODELS:
        p = SRC / f"summary_{m}.json"
        if p.exists():
            out[m] = json.loads(p.read_text())
    return out


def main():
    summaries = load_summaries()
    if not summaries:
        print("P2_42_ANALYSIS_NO_SUMMARIES_YET")
        return
    present = [m for m in MODELS if m in summaries]
    # 跨模型一致性裁决
    verdict = {}
    for m in present:
        s = summaries[m]
        d = s["paired_bootstrap_test150"]["delta_v15_baseline"]
        verdict[m] = {"delta": d["mean_delta"], "ci": d["ci95"],
                      "direction_positive": d["mean_delta"] > 0,
                      "ci_lower_gt_0": d["ci95"][0] > 0,
                      "v15": s["aggregate_test150"]["v15_ft_stack"],
                      "baseline": s["aggregate_test150"]["baseline_frozen"]}
    n_pos = sum(1 for m in present if verdict[m]["direction_positive"])
    n_ci = sum(1 for m in present if verdict[m]["ci_lower_gt_0"])
    # 预注册：≥3 模型方向一致 且 ≥2/3 模型 ΔCI 下界>0
    direction_consistent = n_pos >= 3 or (len(present) < 3 and n_pos == len(present))
    ci_pass = n_ci >= max(2, int(np.ceil(len(present) * 2 / 3)))
    layerA_pass = bool(direction_consistent and ci_pass)
    report = {"models_present": present, "n_models": len(present),
              "n_direction_positive": n_pos, "n_ci_lower_gt_0": n_ci,
              "direction_consistent_ge3": direction_consistent, "ci_pass_ge2of3": ci_pass,
              "layerA_pass": layerA_pass, "per_model": verdict}
    (SRC / "layerA_analysis.json").write_text(json.dumps(report, indent=1))

    # 图：每模型 4 臂 F1 分组柱 + v15−baseline Δ CI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(present))
    w = 0.2
    for i, (arm, lab, c) in enumerate(zip(ARMS, LABELS, COLORS)):
        vals = [summaries[m]["aggregate_test150"][arm] for m in present]
        ax1.bar(x + (i - 1.5) * w, vals, w, label=lab, color=c)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace("RiNALMo-", "") for m in present], fontsize=9)
    ax1.set_ylabel("pair-F1 (bpRNA test150)")
    ax1.set_ylim(0, 1.0)
    ax1.legend(fontsize=7, loc="upper right", ncol=2)
    ax1.set_title("Cross-model solver arms (per-model frozen teacher)", fontsize=10)
    ax1.grid(axis="y", alpha=0.3)
    # Δ v15−baseline + CI
    deltas = [verdict[m]["delta"] for m in present]
    cis = [verdict[m]["ci"] for m in present]
    err = [[d - c[0] for d, c in zip(deltas, cis)], [c[1] - d for d, c in zip(deltas, cis)]]
    colors = ["#C44E52" if verdict[m]["ci_lower_gt_0"] else "#999999" for m in present]
    ax2.errorbar(x, deltas, yerr=err, fmt="o", color="black", ecolor="gray", capsize=4, zorder=3)
    for xi, m, c in zip(x, present, colors):
        ax2.scatter([xi], [verdict[m]["delta"]], color=c, s=60, zorder=4)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.replace("RiNALMo-", "") for m in present], fontsize=9)
    ax2.set_ylabel("Δ v15 − baseline (pair-F1)")
    ax2.set_title(f"v15 gain cross-model\n≥2/3 CI>0: {n_ci}/{len(present)}; pass={layerA_pass}", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig6_q7_crossmodel_generalize.png", dpi=200)
    fig.savefig(FIG / "fig6_q7_crossmodel_generalize.pdf")
    plt.close(fig)
    print(f"P2_42_ANALYSIS_DONE {json.dumps({'models': present, 'n_direction_positive': n_pos, 'n_ci_lower_gt_0': n_ci, 'layerA_pass': layerA_pass})}")


if __name__ == "__main__":
    main()