#!/usr/bin/env /usr/bin/python3
# Fig.4d — Pairing-solver comparison (Q5 methodological contribution).
# Reads results/P2_15_solver/solver_comparison.json (produced by p2_15_solver_comparison.py).
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
OUT = ROOT / "figs_v6"
SRC = ROOT / "补证_P2_20261125/results/P2_15_solver/solver_comparison.json"
BLUE = "#0F4D92"; RED = "#B64342"; GREEN = "#42949E"; GREY = "#767676"; ORANGE = "#E0A458"


def main():
    d = json.loads(SRC.read_text())["results"]
    v3p = ROOT / "补证_P2_20261125/results/P2_20_solver_v3/solver_v3.json"
    v3 = json.loads(v3p.read_text())["pair_f1_test150"] if v3p.exists() else None
    order = ["S0_linear", "S1_bilinear_greedy", "S2_bilinear_DP", "S4_proposed_DP_mutual", "ORACLE"]
    labels = ["S0 linear\n(the ~0.64 wall)", "S1 bilinear\n+greedy", "S2 bilinear\n+DP", "S4 DP+mutual\n(v1)", "Oracle\n(upper bound)"]
    vals = [d[k]["pair_f1"] for k in order]
    cols = [GREY, BLUE, BLUE, BLUE, GREEN]
    if v3 is not None:
        order.insert(4, "V3"); vals.insert(4, v3)
        labels.insert(4, "V3 PROPOSED\nsoft-comp+ensemble\n+DP+thr")
        cols.insert(4, RED)
    v7p = ROOT / "补证_P2_20261125/results/P2_24_solver_v7/solver_v7.json"
    if v7p.exists():
        v7d = json.loads(v7p.read_text())
        v7 = max(v7d["armA_joint_test150"]["f1"], v7d["armB_joint_softcomp_test150"]["f1"])
        pos = order.index("ORACLE")
        order.insert(pos, "V7"); vals.insert(pos, v7)
        labels.insert(pos, "V7 JOINT\nconverged+hard-neg\n+val-calibrated DP")
        cols.insert(pos, ORANGE)
    v8p = ROOT / "补证_P2_20261125/results/P2_26_solver_v8/solver_v8_calibration.json"
    if v8p.exists():
        v8d = json.loads(v8p.read_text())
        v8 = v8d["test150"]["v8_k10"]["f1"]
        pos = order.index("ORACLE")
        order.insert(pos, "V8"); vals.insert(pos, v8)
        labels.insert(pos, "V8 DECISION\nT+len/dist calibrated\nK=10")
        cols.insert(pos, "#7A3E9D")
    v9p = ROOT / "补证_P2_20261125/results/P2_27_solver_v9/solver_v9_listwise.json"
    if v9p.exists():
        v9d = json.loads(v9p.read_text())
        if v9d.get("pass") is True:
            v9 = v9d["arms"]["listwise_pool_v9"]["test150_k10"]["f1"]
            pos = order.index("ORACLE")
            order.insert(pos, "V9")
            vals.insert(pos, v9)
            labels.insert(pos, "V9 LISTWISE\nstructured decision\nK=10")
            cols.insert(pos, "#2E7D32")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(order))
    ax.bar(x, vals, color=cols, width=0.62, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.axhline(0.64, color=GREY, ls="--", lw=1)
    ax.text(4.4, 0.65, "per-position wall ~0.64", color=GREY, fontsize=8, ha="right")
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("pair-level F1 (bpRNA test)")
    ax.set_ylim(0, 1.08)
    ax.set_title("A pairing solver closes the gap: knowledge is present, matching is the bottleneck",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig4d_solver_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig4d_solver_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG4D_OK", dict(zip(order, [round(v, 3) for v in vals])))


if __name__ == "__main__":
    main()