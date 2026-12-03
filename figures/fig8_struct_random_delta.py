#!/usr/bin/env python3
"""Fig.8 — structure/random channel budget-delta error bands (P2.17 remeasurement).
Paired 5.9B-2B deltas across 5 probe seeds, mean +/- sample SD, two channels x four scales."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_17_struct_random_remeasure/struct_random_remeasure.json"
BLUE = "#0F4D92"; TEAL = "#42949E"; GREY = "#767676"

d = json.loads(SRC.read_text())["budget_deltas"]
scales = ["30M", "100M", "300M", "650M"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
for ax, ch, col, title in [(axes[0], "struct", BLUE, "Structure channel (paired-F1)"),
                           (axes[1], "random", TEAL, "Random-split family channel (macro-F1)")]:
    m = np.array([d[s][f"{ch}_delta_pp_mean"] for s in scales])
    sd = np.array([d[s][f"{ch}_delta_pp_sd"] for s in scales])
    x = np.arange(len(scales))
    ax.plot(x, m, color=col, lw=2, marker="o", ms=5, zorder=3)
    ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.22, linewidth=0)
    ax.axhline(0, color=GREY, ls="--", lw=1)
    ax.set_xticks(x, scales)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("model scale")
    for i, v in enumerate(m):
        ax.text(i, v + sd[i] + 0.15, f"{v:+.2f}", ha="center", fontsize=9, color=col)
axes[0].set_ylabel("5.9B − 2B budget effect (pp, mean ± SD, 5 probe seeds)")
fig.suptitle("Repeated measurement: budget effects by channel (P2.17, probe seeds {17,29,43,61,79})",
             x=0.02, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(ROOT / "figs_v6/fig8_struct_random_delta.png", dpi=300, bbox_inches="tight")
fig.savefig(ROOT / "figs_v6/fig8_struct_random_delta.pdf", bbox_inches="tight")
print("FIG8_OK", {s: d[s] for s in scales})