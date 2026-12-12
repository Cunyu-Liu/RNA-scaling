#!/usr/bin/env /usr/bin/python3
# Fig.1c — single unified panel (aspect ~1.74 to fit PPT slide-6 placeholder without distortion).
# One log-parameter axis 1M->1T: trained ladder vs random/moment-matched (original split, s17)
# + Q2 strict 3-seed random band (recovered cohort, 650M/1.2B/2.5B) + 1T infeasible region.
# Takeaway: scale without pretraining plateaus ~0.2; even 1T random stays below trained 650M.
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
OUT = ROOT / "figs_v6"
B = ROOT / "backup_mirror/eval_evidence_logs/evidence"
Q2 = ROOT / "补证_P2_20261125/results/P2_Q2_random_multiseed/summary.json"
BLUE = "#0F4D92"; RED = "#B64342"; TEAL = "#42949E"; GREY = "#767676"
SCALES = ["1M", "10M", "30M", "100M", "300M", "650M"]
PARAMS = np.array([1e6, 10e6, 30e6, 100e6, 300e6, 650e6])
Q2_SCALES = ["650M", "1.2B", "2.5B"]
Q2_PARAMS = np.array([650e6, 1.2e9, 2.5e9])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    r = json.loads((B / "s4_randinit_table.json").read_text())
    m = json.loads((B / "s5_mommatch_table.json").read_text())
    q2 = json.loads(Q2.read_text())
    main_f1 = [0.1650, 0.1535, 0.2651, 0.3394, 0.3445, 0.3632]
    rand = [r[s]["randinit"] for s in SCALES]
    mom = [m[s]["mommatch"] for s in SCALES]
    x = np.log10(PARAMS)
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.16, top=0.88)

    # 1T infeasible region
    ax.axvspan(np.log10(2.5e9), 12.0, color="#EEEEEE", alpha=0.7, zorder=0)
    ax.text(np.log10(1.2e11), 0.40, "1T random\n~2–4TB VRAM\ninfeasible on 2×32GB",
            ha="center", va="top", fontsize=9.5, color=GREY)

    ref = q2["reference_f1"]
    ax.axhline(ref, color=BLUE, lw=1.2, ls=":", zorder=1)
    ax.text(np.log10(1.3e6), ref + 0.006, f"trained 650M reference {ref:.3f}", color=BLUE, fontsize=9.5)

    ax.plot(x, main_f1, color=BLUE, lw=2.4, marker="o", ms=6, zorder=4, label="Pretrained (trained weights)")
    ax.plot(x, rand, color=RED, lw=1.8, ls="--", marker="v", ms=5, zorder=3, label="Random init (original split, s17)")
    ax.plot(x, mom, color=TEAL, lw=1.6, ls=":", marker="s", ms=4, zorder=3, label="Moment-matched (s17)")

    x2 = np.log10(Q2_PARAMS)
    means = np.array([q2["scales"][s]["mean"] for s in Q2_SCALES])
    sds = np.array([q2["scales"][s]["sd"] for s in Q2_SCALES])
    ax.fill_between(x2, means - sds, means + sds, color=RED, alpha=0.22, linewidth=0, zorder=2)
    ax.plot(x2, means, color=RED, lw=2.2, marker="D", ms=6, zorder=5, label="Random init, 3 seeds (Q2, recovered)")
    for i, s in enumerate(Q2_SCALES):
        for seed, v in q2["scales"][s]["per_seed"].items():
            ax.plot(x2[i], v, marker=".", ms=5, color=RED, alpha=0.6, zorder=5)

    ax.annotate("random plateaus ~0.2;\neven 1T stays BELOW trained 650M\n→ transfer needs pretraining, not size",
                xy=(np.log10(2.5e9), means[-1]), xytext=(np.log10(2.2e7), 0.135),
                fontsize=10, color=RED, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0})

    ticks = [1e6, 10e6, 30e6, 100e6, 300e6, 650e6, 1.2e9, 2.5e9, 1e12]
    ticklabels = ["1M", "10M", "30M", "100M", "300M", "650M", "1.2B", "2.5B", "1T"]
    ax.set_xticks(np.log10(ticks), ticklabels)
    ax.set_xlim(np.log10(8e5), 12.0)
    ax.set_ylim(0.05, 0.43)
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Family-held-out macro-F1")
    ax.set_title("Scale without pretraining does not buy transfer", loc="left", fontweight="bold", fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.99))
    fig.savefig(OUT / "fig1c_random_scale.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig1c_random_scale.pdf", bbox_inches="tight")
    plt.close(fig)

    rows = ["panel,series,scale,value,source,source_sha256"]
    for s, v in zip(SCALES, main_f1):
        rows.append(f"single,pretrained_s17,{s},{v},fig1 canonical,")
    for s, v in zip(SCALES, rand):
        rows.append(f"single,randinit_s17,{s},{v},s4_randinit_table.json,{sha256(B / 's4_randinit_table.json')}")
    for s, v in zip(SCALES, mom):
        rows.append(f"single,mommatch_s17,{s},{v},s5_mommatch_table.json,{sha256(B / 's5_mommatch_table.json')}")
    qsha = sha256(Q2)
    for s in Q2_SCALES:
        d = q2["scales"][s]
        rows.append(f"single,random3_mean,{s},{d['mean']},P2_Q2_random_multiseed/summary.json,{qsha}")
        rows.append(f"single,random3_sd,{s},{d['sd']},P2_Q2_random_multiseed/summary.json,{qsha}")
    rows.append(f"single,pretrained_reference,650M,{ref},P2_Q2_random_multiseed/summary.json,{qsha}")
    (OUT / "fig1c_random_scale_numbers.csv").write_text("\n".join(rows) + "\n")
    print("FIG1C_OK")


if __name__ == "__main__":
    main()