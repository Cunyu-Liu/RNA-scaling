from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[4]
RES = REPO / "p2/20261217/results_p279_locked_layer/summary.json"
OUT = ROOT / "figs_v6"
BLUE = "#0F4D92"
TEAL = "#42949E"
RED = "#B64342"
GREY = "#767676"
ORANGE = "#E0A458"


def main() -> None:
    data = json.loads(RES.read_text())
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.20, top=0.78, wspace=0.34)

    ax = axes[0]
    seeds = ["s17", "s29", "s43"]
    x = np.arange(len(seeds))
    l7 = [data["recovered_fixed_layers"]["650M"][s]["L7"] for s in seeds]
    l24 = [data["recovered_fixed_layers"]["650M"][s]["L24"] for s in seeds]
    w = 0.34
    ax.bar(x - w / 2, l7, w, color=ORANGE, edgecolor="white", linewidth=0.6, label="L7")
    ax.bar(x + w / 2, l24, w, color=BLUE, edgecolor="white", linewidth=0.6, label="L24")
    for xi, a, b in zip(x, l7, l24):
        ax.text(xi - w / 2, a + 0.003, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(xi + w / 2, b + 0.003, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(xi, 0.285, f"Δ{b-a:+.3f}", ha="center", va="bottom", fontsize=7, color=RED)
    ax.axhline(0, color=GREY, linewidth=0.6)
    ax.set_xticks(x, seeds)
    ax.set_ylim(0.28, 0.395)
    ax.set_ylabel("family macro-F1")
    ax.set_title("a  650M fixed-layer contrast is seed-dependent", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    ax.text(0.02, 0.02, "Original-split s17: L8 0.363 vs L27 0.344", transform=ax.transAxes, fontsize=7, color=GREY)

    ax = axes[1]
    labels = ["L8", "L27"]
    full = [data["p1_transport"]["650M"]["fixed_L8"]["full"], data["p1_transport"]["650M"]["fixed_L27"]["full"]]
    derna = [data["p1_transport"]["650M"]["fixed_L8"]["derna"], data["p1_transport"]["650M"]["fixed_L27"]["derna"]]
    x = np.arange(2)
    ax.bar(x - w / 2, full, w, color=GREY, edgecolor="white", linewidth=0.6, label="full class")
    ax.bar(x + w / 2, derna, w, color=TEAL, edgecolor="white", linewidth=0.6, label="de-rRNA")
    for xi, a, b in zip(x, full, derna):
        ax.text(xi - w / 2, a + 0.004, f"{a:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(xi + w / 2, b + 0.004, f"{b:.3f}", ha="center", va="bottom", fontsize=7)
    ax.annotate("deep shift\n+0.0625", xy=(1 + w / 2, derna[1]), xytext=(0.52, 0.475),
                arrowprops={"arrowstyle": "->", "color": RED, "lw": 1}, color=RED, fontsize=8, ha="center")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.30, 0.51)
    ax.set_ylabel("family macro-F1")
    ax.set_title("b  P1 deep shift survives fixed layers", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")

    ax = axes[2]
    rows = data["trajectory_10M"]["rows"]
    nt = np.array([r["nt"] for r in rows]) / 1e9
    own = np.array([r["own_best_f1"] for r in rows])
    locked = np.array([r["locked_L11_f1"] for r in rows])
    ax.plot(nt, own, color=GREY, marker="o", markersize=3, linewidth=1.4, label="own-best layer")
    ax.plot(nt, locked, color=RED, marker="s", markersize=3, linewidth=1.6, label="locked L11")
    peak_i = int(np.argmax(own))
    ax.scatter([nt[peak_i]], [own[peak_i]], s=42, facecolors="white", edgecolors=BLUE, linewidths=1.4, zorder=5)
    ax.annotate("peak 0.255", xy=(nt[peak_i], own[peak_i]), xytext=(nt[peak_i] + 0.12, 0.267),
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9}, color=BLUE, fontsize=8)
    ax.annotate("terminal 0.173", xy=(nt[-1], own[-1]), xytext=(nt[-1] - 0.55, 0.145),
                arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.9}, color=GREY, fontsize=8)
    ax.set_xlabel("pretraining tokens (B)")
    ax.set_ylabel("family macro-F1")
    ax.set_ylim(0.13, 0.29)
    ax.set_title("c  10M erosion persists at locked L11", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle("Locked-layer reanalysis separates robust interventions from argmax-sensitive layer coordinates",
                 x=0.06, ha="left", y=0.97, fontsize=13, fontweight="bold", color=BLUE)
    fig.text(0.06, 0.885,
             "Recovered 650M shallow readout is seed-dependent; P1 de-rRNA deepening and 10M temporal erosion remain under fixed-layer analyses.",
             fontsize=9, color=BLUE, fontweight="bold")
    fig.text(0.06, 0.035,
             "Existing aggregate profiles only; original and recovered split cohorts are not merged. Sample split-half is unavailable without per-sample predictions.",
             fontsize=7.5, color=GREY)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_q4_locked_layer.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_q4_locked_layer.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG_Q4_LOCKED_LAYER_OK")


if __name__ == "__main__":
    main()
