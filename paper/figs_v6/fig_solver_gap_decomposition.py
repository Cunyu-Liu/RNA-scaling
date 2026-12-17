from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[4]
RES = REPO / "p2/20261217/results_p283_gap/summary.json"
OUT = ROOT / "figs_v6"
BLUE = "#0F4D92"
TEAL = "#42949E"
RED = "#B64342"
GREY = "#767676"
ORANGE = "#E0A458"


def main() -> None:
    data = json.loads(RES.read_text())["overall"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.20, top=0.78, wspace=0.32)

    ax = axes[0]
    labels = ["Eligible\noracle", "K20 candidate\noracle", "No-stack\nFT20F", "Stacked\nv16"]
    vals = [data["eligible_oracle_f1"], data["candidate_oracle_f1"], data["no_stack_f1"], data["stacked_f1"]]
    colors = [BLUE, TEAL, GREY, RED]
    x = np.arange(4)
    ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.8, width=0.68)
    for xi, value in zip(x, vals):
        ax.text(xi, value + 0.008, f"{value:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.annotate("recall loss\n−0.0293", xy=(1, vals[1]), xytext=(0.55, 0.76),
                arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1}, color=TEAL, ha="center", fontsize=9)
    ax.annotate("scoring/basic decode\n−0.3089", xy=(2, vals[2]), xytext=(1.55, 0.47),
                arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.1}, color=RED, ha="center", fontsize=9)
    ax.annotate("stacking gain\n+0.0119", xy=(3, vals[3]), xytext=(2.62, 0.79),
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.1}, color=BLUE, ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("pair-F1")
    ax.set_title("a  From candidate oracle to v16", loc="left", fontweight="bold")

    ax = axes[1]
    shares = data["shares_of_eligible_oracle_gap"]
    parts = [shares["candidate_recall"], shares["scoring_basic_decode"], shares["global_decode"]]
    labels2 = ["Candidate recall", "Scoring / basic decode", "Global decode"]
    colors2 = [TEAL, RED, BLUE]
    y = np.arange(3)
    ax.barh(y, parts, color=colors2, edgecolor="white", linewidth=0.8, height=0.58)
    for yi, value in zip(y, parts):
        ax.text(value + (0.02 if value >= 0 else -0.02), yi, f"{value:.1%}",
                va="center", ha="left" if value >= 0 else "right", fontsize=9, fontweight="bold")
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.set_yticks(y, labels2)
    ax.invert_yaxis()
    ax.set_xlim(-0.12, 1.08)
    ax.set_xlabel("share of eligible-oracle gap")
    ax.set_title("b  Scoring dominates the gap", loc="left", fontweight="bold")

    fig.suptitle("Solver selection gap: candidate recall is secondary; readout discrimination is the main lever",
                 x=0.07, ha="left", y=0.97, fontsize=13, fontweight="bold", color=BLUE)
    fig.text(0.07, 0.885, "Global stacking improves F1 by 0.0119 over no-stack decoding; it does not explain the remaining oracle gap.",
             fontsize=9, color=BLUE, fontweight="bold")
    fig.text(0.07, 0.035, "bpRNA test150, 3 seeds. Eligible oracle excludes true pairs with distance <4; decomposition sums exactly to eligible-oracle F1 − v16 F1.",
             fontsize=7.5, color=GREY)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_solver_gap_decomposition.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_solver_gap_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG_SOLVER_GAP_OK")


if __name__ == "__main__":
    main()
