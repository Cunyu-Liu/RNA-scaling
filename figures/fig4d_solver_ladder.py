#!/usr/bin/env /usr/bin/python3
# Fig.4d solver ladder — self-evident redesign (PPT slide 11). Aspect ~1.95 to fit placeholder.
# Horizontal ladder: random floor -> v8 -> v10 -> v14 -> v15 -> focal K20+stacking (new best) -> Oracle.
# Takeaway: v15 = readout adaptation + sequence-dependent thermodynamic stacking prior (paradigm break);
#           focal hard-neg readout + K20 + stacking pushes to new absolute peak 0.6641.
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
P50 = ROOT / "补证_P2_20261125/results/P2_50_seq_stack/summary.json"
P58 = ROOT / "补证_P2_20261125/results/P2_58_focal_stack/summary.json"
BLUE = "#0F4D92"; BLUE2 = "#3775BA"; GREEN = "#42949E"; GREY = "#9AA5B1"; RED = "#B64342"; DARK = "#272727"; GOLD = "#E0A458"; AMBER = "#C46210"


def main():
    s = json.loads(P28.read_text())
    p32 = json.loads(P32.read_text())
    p25 = json.loads(P25.read_text())
    p43 = json.loads(P43.read_text())
    p50 = json.loads(P50.read_text())
    p58 = json.loads(P58.read_text())
    s0 = s["arms"]["S0_linear_position_probe"]["test150"]["f1"]
    v8 = s["arms"]["v8_calibrated_frozen"]["test150"]["f1"]
    v10 = p32["aggregate_test150"]["poolaware"]["f1"]["mean"]
    v10sd = p32["aggregate_test150"]["poolaware"]["f1"]["sd"]
    v14 = p43["aggregate_test150"]["FT"]["f1"]["mean"]
    v14sd = p43["aggregate_test150"]["FT"]["f1"]["sd"]
    v15 = p50["aggregate_test150"]["FTseq"]["f1"]["mean"]
    v15sd = p50["aggregate_test150"]["FTseq"]["f1"]["sd"]
    focal = p58["aggregate_test150"]["FT20Fstack"]["f1"]["mean"]
    focalsd = p58["aggregate_test150"]["FT20Fstack"]["f1"]["sd"]
    coracle = next(r["candidate_set_oracle_f1_eligible"] for r in p25["results"] if r["K"] == "20")
    toracle = s["oracle_by_construction"]["pair_f1"]

    labels = ["Random floor\n(no pairing knowledge)", "v8 calibrated\n(frozen v7 + calibration)",
              "v10 pool-aware\n(frozen, 3 seeds)", "v14 top-layer adapt\n(finetune L24-27, 3 seeds)",
              "v15 + stacking prior\n(seq-dep thermo DP, paradigm break)", "focal readout + K20\n+ stacking (new best)",
              "Candidate-Oracle K20\n(pool ceiling, not deployable)",
              "True-Oracle\n(perfect, constructive)"]
    vals = [s0, v8, v10, v14, v15, focal, coracle, toracle]
    colors = [GREY, BLUE2, BLUE, BLUE2, GOLD, AMBER, GREEN, GREEN]
    y = np.arange(len(vals))
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 12, "ytick.labelsize": 9.5, "xtick.labelsize": 10,
                         "axes.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.13, top=0.90)
    bars = ax.barh(y, vals, color=colors, edgecolor=DARK, linewidth=1.2, height=0.62, zorder=3)
    bars[6].set_hatch("//"); bars[6].set_alpha(0.55)
    bars[7].set_alpha(0.30)
    ax.errorbar(v10, 2, xerr=v10sd, fmt="none", ecolor=DARK, elinewidth=1.2, capsize=4, zorder=4)
    ax.errorbar(v14, 3, xerr=v14sd, fmt="none", ecolor=DARK, elinewidth=1.2, capsize=4, zorder=4)
    ax.errorbar(v15, 4, xerr=v15sd, fmt="none", ecolor=DARK, elinewidth=1.2, capsize=4, zorder=4)
    ax.errorbar(focal, 5, xerr=focalsd, fmt="none", ecolor=DARK, elinewidth=1.2, capsize=4, zorder=4)
    for yi, v in zip(y, vals):
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=10.5,
                fontweight="bold" if yi in (2, 4, 5) else "normal",
                color=BLUE if yi == 2 else (GOLD if yi == 4 else (AMBER if yi == 5 else DARK)))
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("test150 pair-F1  (fraction of predicted pairs that are correct)")
    ax.set_title("Readout adaptation + stacking prior, then focal hard-neg readout: new peak 0.664", loc="left", fontweight="bold", fontsize=12)
    recovery = (focal - s0) / (toracle - s0) * 100
    gain14 = (v14 - v10) * 100
    gain15 = (v15 - v14) * 100
    gain10 = (v15 - v10) * 100
    gainf = (focal - v15) * 100
    ax.text(0.62, 0.30, f"v14 readout adapt: +{gain14:.1f} pp over v10 (3/3 seeds)\n"
            f"v15 stacking prior: +{gain15:.1f} pp over v14 (6 gates pass)\n"
            f"focal readout + K20: +{gainf:.1f} pp over v15 → new peak {focal:.3f}\n"
            f"(focal isolated +2.3 pp CI lower>0; 3/3 seeds over v15)",
            transform=ax.transAxes, fontsize=8.0, color=BLUE, fontweight="bold", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F5F6", edgecolor=BLUE2, lw=0.8))
    ax.annotate("", xy=(v15 + 0.005, 4.32), xytext=(v14 - 0.005, 3.68),
                arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=1.6, connectionstyle="arc3,rad=0.2"))
    ax.annotate("", xy=(focal + 0.005, 5.32), xytext=(v15 - 0.005, 4.68),
                arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.6, connectionstyle="arc3,rad=0.2"))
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
            f"v15,{v15:.4f},P2_50 summary aggregate.FTseq.f1.mean",
            f"focal_K20_stacking,{focal:.4f},P2_58 summary aggregate.FT20Fstack.f1.mean",
            f"candidate_oracle_K20,{coracle:.4f},P2_25 candidate_recall K20 eligible",
            f"true_oracle,{toracle:.4f},P2_28 oracle_by_construction",
            f"recovery_pct_focal,{recovery:.1f},(focal-S0)/(oracle-S0)*100",
            f"v14_gain_over_v10_pp,{gain14:.2f},(v14-v10)*100",
            f"v15_gain_over_v14_pp,{gain15:.2f},(v15-v14)*100",
            f"v15_gain_over_v10_pp,{gain10:.2f},(v15-v10)*100",
            f"focal_gain_over_v15_pp,{gainf:.2f},(focal-v15)*100"]
    (OUT / "fig4d_solver_ladder_numbers.csv").write_text("\n".join(rows) + "\n")
    print("FIG4D_LADDER_OK", {"v15": round(v15, 4), "focal": round(focal, 4), "recovery_pct": round(recovery, 1), "v15_gain_v14_pp": round(gain15, 2), "focal_gain_v15_pp": round(gainf, 2)})


if __name__ == "__main__":
    main()