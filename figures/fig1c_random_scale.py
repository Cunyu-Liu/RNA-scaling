#!/usr/bin/env /usr/bin/python3
# Fig.1c — Would a huge random / moment-matched model beat pretrained 650M? (user 1T question)
# Random & moment-matched F1 rise only ~0.10->0.21 across 1M->650M, far below pretrained 0.165->0.363.
# 1T params infeasible on 2x32GB (~2-4TB); extrapolated random stays below trained 650M.
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
OUT = ROOT / "figs_v6"
B = Path("/Volumes/orico-disc/A100 大量项目文件备份/03_RNA迁移学习_rna-sc/eval_evidence_logs/evidence")
BLUE = "#0F4D92"; RED = "#B64342"; TEAL = "#42949E"; GREY = "#767676"
SCALES = ["1M", "10M", "30M", "100M", "300M", "650M"]
PARAMS = np.array([1e6, 10e6, 30e6, 100e6, 300e6, 650e6])


def main():
    r = json.loads((B / "s4_randinit_table.json").read_text())
    m = json.loads((B / "s5_mommatch_table.json").read_text())
    main_f1 = [0.1650, 0.1535, 0.2651, 0.3394, 0.3445, 0.3632]
    rand = [r[s]["randinit"] for s in SCALES]
    mom = [m[s]["mommatch"] for s in SCALES]
    x = np.log10(PARAMS)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(x, main_f1, color=BLUE, lw=2.2, marker="o", ms=6, label="Pretrained (trained weights)")
    ax.plot(x, rand, color=RED, lw=1.8, ls="--", marker="v", ms=5, label="Random init (no pretraining)")
    ax.plot(x, mom, color=TEAL, lw=1.8, ls="--", marker="s", ms=5, label="Moment-matched (no pretraining)")
    ax.axhline(0.3632, color=BLUE, lw=0.8, ls=":")
    ax.text(2.8, 0.37, "trained 650M = 0.363", color=BLUE, fontsize=8, ha="right")
    ax.annotate("random/mommatch plateau ~0.2\neven at 650M; 1T extrapolation\nstays BELOW trained 650M",
                (2.81, 0.21), xytext=(1.6, 0.30), fontsize=8.5, color=GREY,
                arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.8})
    ax.set_xticks(x, SCALES)
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Family-held-out macro-F1")
    ax.set_ylim(0.05, 0.42)
    ax.set_title("Scale without pretraining does not buy transfer: 1T random would not beat trained 650M",
                 loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig1c_random_scale.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig1c_random_scale.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG1C_OK")


if __name__ == "__main__":
    main()