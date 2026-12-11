#!/usr/bin/env python3
# Fig.9 — 读出机制敏感性增强批（P2.30 探针析因 / P2.34 表征敏感性 / P2.29 COV 重打分）。
# 数据：补证_P2_20261125/results/{P2_30_probe_factorial,P2_34_repr_sensitivity,P2_29_cov_rerank_v2}/summary.json
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results"
OUT = ROOT / "figs_v6"
BLUE = "#0F4D92"; RED = "#B64342"; TEAL = "#2E7D8A"; GREY = "#767676"; ORANGE = "#E0A458"
SCALES = ["1M", "10M", "30M", "100M", "300M", "650M"]


def load(n):
    return json.loads((RES / n / "summary.json").read_text())


def main():
    p30 = load("P2_30_probe_factorial")
    p34 = load("P2_34_repr_sensitivity")
    p29 = load("P2_29_cov_rerank_v2")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    # (a) P2.30 main effects on random-family delta
    ax = axes[0]
    cw = [p30["aggregate"][s]["main_effect_class_weighting"] for s in SCALES]
    opt = [p30["aggregate"][s]["main_effect_optimizer_fullbatch_vs_minibatch"] for s in SCALES]
    x = np.arange(len(SCALES)); w = 0.38
    ax.bar(x - w/2, cw, w, color=TEAL, label="class weighting (cap10−none)")
    ax.bar(x + w/2, opt, w, color=ORANGE, label="optimizer (fullbatch−minibatch)")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, SCALES); ax.set_ylabel("main effect on random−family Δ")
    ax.set_title("a  P2.30: optimizer protocol dominates\n(bundled probe effect, recovered cohort)", loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    # (b) P2.34 representation arms
    ax = axes[1]
    arms = ["avg4", "l15", "l27"]
    means = [p34["aggregate_test150"][a]["f1"]["mean"] for a in arms]
    sds = [p34["aggregate_test150"][a]["f1"]["sd"] for a in arms]
    colors = [BLUE, GREY, TEAL]
    ax.bar(np.arange(3), means, yerr=sds, capsize=5, color=colors, alpha=0.85)
    for i, (m, sd) in enumerate(zip(means, sds)):
        ax.text(i, m + sd + 0.008, f"{m:.3f}", ha="center", fontsize=9)
    ax.axhline(p29["test150"]["A_static"]["f1"], color=RED, ls="--", lw=1, label="v10 calibrated ref")
    ax.set_xticks(np.arange(3), ["avg4\n[9,14,18,27]", "L15\nsingle", "L27\nsingle"])
    ax.set_ylabel("test150 pair-F1"); ax.set_ylim(0.45, 0.68)
    ax.set_title("b  P2.34: multi-layer vs single-layer\n(fixed pool-aware objective, 3 seeds)", loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    # (c) P2.29 COV rerank negative
    ax = axes[2]
    a = p29["test150"]["A_static"]["f1"]; b = p29["test150"]["B_cov"]["f1"]
    ax.bar([0, 1], [a, b], color=[BLUE, RED], alpha=0.85)
    ax.text(0, a + 0.008, f"{a:.3f}", ha="center", fontsize=9)
    ax.text(1, b + 0.008, f"{b:.3f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], ["A: static\nbonus", "B: +COV\nrerank"])
    ax.set_ylabel("test150 pair-F1"); ax.set_ylim(0.55, 0.68)
    d = p29["paired_B_minus_A"]
    ax.set_title(f"c  P2.29: COV rerank negative\nλ=0 selected, Δ={d['mean_delta']:+.3f} CI[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]",
                 loc="left", fontsize=10, fontweight="bold")

    fig.suptitle("Readout-mechanism sensitivity enhancements (descriptive; recovered/frozen-650M cohorts)",
                 fontsize=12, fontweight="bold", x=0.06, ha="left", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig9_enhancements.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig9_enhancements.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG9_OK")


if __name__ == "__main__":
    main()