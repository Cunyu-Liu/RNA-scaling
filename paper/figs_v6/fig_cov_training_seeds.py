from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[4]
RES = REPO / "p2/20261217/results_p280_cov/analysis/cov_training_seed_analysis.json"
OUT = ROOT / "figs_v6"
BLUE = "#0F4D92"; TEAL = "#42949E"; RED = "#B64342"; GREY = "#767676"


def main() -> None:
    data = json.loads(RES.read_text())
    rows = data["training_seeds"]
    labels = ["s17 reference", "s29", "s43"]
    means = [data["reference_s17"]["mean"]] + [r["mean"] for r in rows]
    sds = [data["reference_s17"]["sd"]] + [r["sd"] for r in rows]
    colors = [BLUE, TEAL, RED]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    x = np.arange(3)
    ax.bar(x, means, color=colors, edgecolor="white", linewidth=0.8, width=0.62)
    ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="#272727", capsize=5, linewidth=1.2)
    for xi, m, sd in zip(x, means, sds):
        ax.text(xi, m + sd + 0.003, f"{m:.4f}±{sd:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ref = data["reference_s17"]["mean"]; refsd = data["reference_s17"]["sd"]
    ax.axhspan(ref - 2 * refsd, ref + 2 * refsd, color=BLUE, alpha=0.10, label="s17 mean ±2SD")
    ax.axhline(0, color=GREY, linewidth=0.7)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.125)
    ax.set_ylabel("COV−CTRL")
    ax.set_title("COV direction is positive across training seeds; amplitude is lower in s29/s43", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_cov_training_seeds.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_cov_training_seeds.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG_COV_TRAIN_SEEDS_OK")


if __name__ == "__main__":
    main()
