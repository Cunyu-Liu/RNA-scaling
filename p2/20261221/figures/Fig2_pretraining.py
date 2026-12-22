"""Pretraining recipe endpoints, checkpoint trajectory and composition contrast."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "budget"


def main():
    endpoints = pd.read_csv(DATA / "budget_by_seed.csv")
    trajectory = pd.read_csv(DATA / "trajectory_30M.csv")
    cap = pd.read_csv(DATA / "rfamcap_30M.csv")
    sizes = [30, 100, 300, 650]
    fig, axs = plt.subplots(2, 2, figsize=(8.7, 6.0))
    fig.subplots_adjust(left=.10, right=.98, top=.93, bottom=.095, wspace=.34, hspace=.51)
    titles = ("Pairing status under two budgets", "RNA type under two budgets",
              "A 30M training trajectory", "Corpus composition at 30M")
    for letter, ax, title in zip("abcd", axs.flat, titles):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#8C9BA6")
        ax.tick_params(colors="#415965", labelsize=9)
        ax.grid(axis="y", color="#E4EBEE", linewidth=.65)
        ax.set_axisbelow(True)
        ax.text(-.18, 1.06, letter, transform=ax.transAxes, fontsize=14, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=10.5, pad=9, fontweight="bold", color="#203947")
    for ax, field, color in zip(axs[0], ["position_delta_pp", "type_delta_pp"], ["#287E93", "#AC663D"]):
        ax.axhline(0, color="#60717C", lw=.8, ls="--")
        for j, size in enumerate(sizes):
            values = endpoints.loc[endpoints.scale_M == size].sort_values("probe_seed")[field]
            ax.scatter(j+np.linspace(-.13,.13,len(values)), values, s=18, color=color)
            ax.hlines(values.mean(), j-.26, j+.26, color="#203947", linewidth=1.5)
        ax.set(xticks=range(4), xticklabels=[f"{s}M" for s in sizes],
               xlabel="Encoder size", ylabel="Long − short F1 (pp)", ylim=(-6.5,7.5))
    ax = axs[1,0]
    for channel, label, color in (("family", "Family split", "#00796D"), ("random", "Random split", "#8C7062")):
        data = trajectory[trajectory.channel == channel].sort_values("ckpt_nt")
        ax.plot(data.ckpt_nt / 1e9, data.best_f1_macro, color=color, lw=1.2,
                marker=".", markersize=2.8, label=label)
    ax.set(xlabel="Training nucleotides (billions)", ylabel="Best-layer type macro F1", xlim=(0,6))
    ax.legend(fontsize=8, frameon=False, loc="center right")
    ax = axs[1,1]
    for row in cap.itertuples():
        ax.plot([0,1], [row.main_f1,row.rfamcap_f1], color="#9EBAB7", marker="o", markersize=4, lw=1)
    ax.plot([0,1], [cap.main_f1.mean(),cap.rfamcap_f1.mean()], color="#00796D", lw=2, marker="s", ms=5)
    ax.set(xticks=[0,1], xticklabels=["Standard","Rfam-cap"], xlim=(-.24,1.24),
           ylabel="Best-layer paired-position F1", xlabel="Pretraining corpus recipe")
    for ext in ("pdf","svg","png"):
        fig.savefig(HERE / f"Fig2_pretraining.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
