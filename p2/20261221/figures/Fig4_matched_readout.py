"""Plot the fixed-exposure pretraining-by-readout comparison from the P2.92 tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SCALES = ["30M", "100M", "300M", "650M"]
PANELS = [("dev", "Development", "#708597", "o"), ("test", "bpRNA test", "#2779A7", "s"),
          ("archive", "ArchiveII", "#C86C37", "^"), ("new", "New snoRNA families", "#00796D", "D")]
ARMS = [("bilinear", "Bilinear", "#586B7D", "s"), ("mined", "Mined MLP", "#377FA6", "o"),
        ("pool", "Equal-pool MLP", "#00796D", "D"), ("fullpool", "Full-pool MLP", "#B56334", "^")]


def main():
    cells = pd.read_csv(DATA / "p2_92_cells.csv")
    effects = pd.read_csv(DATA / "p2_92_interactions.csv")
    families = pd.read_csv(DATA / "p2_92_by_family.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8C9BA6", "text.color": "#203947", "axes.labelcolor": "#203947",
                         "xtick.color": "#415965", "ytick.color": "#415965", "legend.frameon": False})
    fig, axs = plt.subplots(2, 2, figsize=(8.8, 6.55))
    fig.subplots_adjust(left=.088, right=.978, bottom=.14, top=.93, wspace=.30, hspace=.53)
    titles = ("100M on new snoRNA families", "100M negative-sampling interaction",
              "Equal-pool MLP versus mined MLP", "Mined MLP versus bilinear")
    for letter, ax, title in zip("abcd", axs.flat, titles):
        ax.text(-.15, 1.07, letter, transform=ax.transAxes, fontsize=14, fontweight="bold")
        ax.set_title(title, fontsize=10.2, loc="left", pad=9, fontweight="bold")
        ax.grid(axis="y", color="#E4EBEE", linewidth=.65)
        ax.set_axisbelow(True)

    ax = axs[0, 0]
    sub = cells.query("metric == 'AP' and panel == 'new' and weighting == 'family' and scale == '100M'").set_index("arm")
    offsets = np.linspace(-.03, .03, len(ARMS))
    for (arm, label, color, marker), off in zip(ARMS, offsets):
        ax.plot(np.array([0, 1]) + off, sub.loc[arm, ["short", "long"]].astype(float),
                marker=marker, color=color, lw=1.6, markersize=5, label=label)
    ax.set(xticks=[0, 1], xticklabels=["2B", "5.9B"], xlim=(-.17, 1.17),
           xlabel="Nominal pretraining budget (nt)", ylabel="Family-mean candidate AP")
    ax.legend(fontsize=7.3, loc="upper left", borderpad=.2, handlelength=1.3)

    ax = axs[0, 1]
    sub = families.query("metric == 'AP' and panel == 'new' and scale == '100M' and improved == 'pool' and baseline == 'mined'").sort_values("interaction")
    primary = effects.query("metric == 'AP' and panel == 'new' and scale == '100M' and improved == 'pool' and baseline == 'mined' and weighting == 'family'").iloc[0]
    ax.axhspan(primary.low, primary.high, color="#C6E5DF", alpha=.8, label="95% interval for mean")
    ax.axhline(primary.interaction, color="#00796D", lw=1.2)
    ax.axhline(0, color="#52616A", lw=.9, ls="--")
    ax.scatter(np.arange(1, len(sub)+1), sub.interaction, color="#184D56", s=17, zorder=3)
    ax.set(xlabel=f"{len(sub)} families ordered by interaction", ylabel="AP interaction",
           xlim=(0, len(sub)+1), xticks=[1, 10, 20, len(sub)])
    ax.legend(fontsize=7.3, loc="upper left", borderpad=.2)

    for ax, improved, baseline in zip(axs[1], ("pool", "mined"), ("mined", "bilinear")):
        ax.axhline(0, color="#52616A", lw=.9, ls="--")
        for (panel, _, color, marker), offset in zip(PANELS, np.linspace(-.24, .24, 4)):
            weighting = "family" if panel == "new" else "record"
            sub = effects[(effects.metric == "AP") & (effects.panel == panel) &
                          (effects.weighting == weighting) & (effects.improved == improved) &
                          (effects.baseline == baseline)].set_index("scale").loc[SCALES]
            ax.errorbar(np.arange(4) + offset, sub.interaction,
                        yerr=np.vstack((sub.interaction - sub.low, sub.high - sub.interaction)),
                        fmt=marker, ms=4.2, capsize=2, lw=1.05, color=color)
        ax.set(xticks=np.arange(4), xticklabels=SCALES, xlim=(-.44, 3.44),
               xlabel="Encoder size", ylabel="AP interaction")
    handles = [Line2D([], [], marker=m, color=c, lw=0, markersize=5, label=label) for _, label, c, m in PANELS]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.51, .018), fontsize=8.5)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"Fig4_matched_readout.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
