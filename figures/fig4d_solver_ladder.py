#!/usr/bin/env /usr/bin/python3
# Fig.4d solver ladder — self-evident redesign (PPT slide 11). Aspect ~2.08 to fit placeholder.
# Horizontal ladder: random floor -> v8 -> v10 (proposed) -> candidate-Oracle -> true-Oracle.
# Takeaway: v10 recovers ~60% of the random->perfect gap; remaining headroom is decision-layer.
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
OUT = ROOT / "figs_v6"
P28 = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark/summary.json"
P32 = ROOT / "补证_P2_20261125/results/P2_32_objective_attribution/summary.json"
P25 = ROOT / "补证_P2_20261125/results/P2_25_solver_candidate_recall/candidate_recall.json"
P43 = ROOT / "补证_P2_20261125/results/P2_43_top_finetune/summary.json"
BLUE = "#0F4D92"; BLUE2 = "#3775BA"; GREEN = "#42949E"; GREY = "#9AA5B1"; RED = "#B64342"; DARK = "#272727"; GOLD = "#E0A458"


def main():
    s = json.loads(P28.read_text())
    p32 = json.loads(P32.read_text())
    p25 = json.loads(P25.read_text())
    p43 = json.loads(P43.read_text())
    s0 = s["arms"]["S0_linear_position_probe"]["test150"]["f1"]
    v8 = s["arms"]["v8_calibrated_frozen"]["test150"]["f1"]
    v10 = p32["aggregate_test150"]["poolaware"]["f1"]["mean"]
    v10sd = p32["aggregate_test150"]["poolaware"]["f1"]["sd"]
    v14 = p43["aggregate_test150"]["FT"]["f1"]["mean"]
    v14sd = p43["aggregate_test150"]["FT"]["f1"]["sd"]
    coracle = next(r["candidate_set_oracle_f1_eligible"] for r in p25["results"] if r["K"] == "10")
    toracle = s["oracle_by_construction"]["pair_f1"]

    labels = ["Random floor\n(no pairing knowledge)", "v8 calibrated\n(frozen v7 + calibration)",
              "v10 pool-aware\n(frozen, 3 seeds)", "v14 top-layer adapt\n(finetune L24-27, 3 seeds)",
              "Candidate-Oracle K10\n(pool ceiling, not deployable)", "True-Oracle\n(perfect, constructive)"]
    vals = [s0, v8, v10, v14, coracle, toracle]
    colors = [GREY, BLUE2, BLUE, GOLD, GREEN, GREEN]
    y = np.arange(len(vals))
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 12, "ytick.labelsize": 9.5, "xtick.labelsize": 10})
    fig, ax = plt.subplots(figsize=(8.0, 3.85))
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.16, top=0.90)
    bars = ax.barh(y, vals, color=colors, edgecolor=DARK, linewidth=0.6, height=0.62, zorder=3)
    bars[4].set_hatch("//"); bars[4].set_alpha(0.55)
    bars[5].set_alpha(0.30)
    ax.errorbar(v10, 2, xerr=v10sd, fmt="none", ecolor=DARK, elinewidth=1.2, capsize=4, zorder=4)
    ax.errorbar(v14, 3, xerr=v14sd, fmt="none", ecolor=DARK, elinewidth=1.2, capsize=4, zorder=4)
    for yi, v in zip(y, vals):
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=10.5,
                fontweight="bold" if yi in (2, 3) else "normal", color=BLUE if yi == 2 else (GOLD if yi == 3 else DARK))
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("test150 pair-F1  (fraction of predicted pairs that are correct)")
    ax.set_title("Readout-layer task adaptation raises the solver score", loc="left", fontweight="bold", fontsize=13)
    recovery = (v14 - s0) / (toracle - s0) * 100
    gain = (v14 - v10) * 100
    ax.text(0.60, 0.42, f"v14 recovers {recovery:.0f}% of the random→perfect gap\n(+{gain:.1f} pp over v10, 3/3 seeds, CI lower>0)\nremaining headroom = decision layer (Oracle {coracle:.2f})",
            transform=ax.transAxes, fontsize=9.5, color=BLUE, fontweight="bold", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F5F6", edgecolor=BLUE2, lw=0.8))
    ax.grid(axis="x", color="#CCCCCC", alpha=0.4, linestyle=":", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig4d_solver_ladder.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig4d_solver_ladder.pdf", bbox_inches="tight")
    plt.close(fig)
    rows = ["item,value,source",
            f"random_floor_S0,{s0:.4f},P2_28 summary arms.S0.test150.f1",
            f"v8,{v8:.4f},P2_28 summary arms.v8.test150.f1",
            f"v10,{v10:.4f},P2_32 summary aggregate.poolaware.f1.mean",
            f"v14,{v14:.4f},P2_43 summary aggregate.FT.f1.mean",
            f"candidate_oracle_K10,{coracle:.4f},P2_25 candidate_recall K10 eligible",
            f"true_oracle,{toracle:.4f},P2_28 oracle_by_construction",
            f"recovery_pct_v14,{recovery:.1f},(v14-S0)/(oracle-S0)*100",
            f"v14_gain_over_v10_pp,{gain:.2f},(v14-v10)*100"]
    (OUT / "fig4d_solver_ladder_numbers.csv").write_text("\n".join(rows) + "\n")
    print("FIG4D_LADDER_OK", {"v14": round(v14, 4), "recovery_pct": round(recovery, 1), "gain_pp": round(gain, 2)})


if __name__ == "__main__":
    main()