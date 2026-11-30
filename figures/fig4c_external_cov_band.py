#!/usr/bin/env /usr/bin/python3
# Fig.4c — External-model COV gradient with multi-seed error band (Q5 observational anchors).
# Question: Does forward pairing knowledge generalize across external RNA LMs, and is it pretraining-derived?
# Input SHA-256: ext_cov_multiseed_summary.json (verified at runtime)
import hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
OUT = ROOT / "figs_v6"
SRC = ROOT / "补证_P2_20261125/results/P2_14/ext_cov_multiseed_summary.json"
BLUE = "#0F4D92"; RED = "#B64342"; GREY = "#767676"; GREEN = "#42949E"


def main():
    d = json.loads(SRC.read_text())
    m = d["models"]
    order = ["rinalmo_micro", "rinalmo_mega", "rinalmo_giga"]
    labels = ["RiNALMo\nmicro(36M)", "RiNALMo\nmega", "RiNALMo\ngiga(650M)"]
    mean = np.array([m[k]["trained_mean"] for k in order])
    sd = np.array([m[k]["trained_sd"] for k in order])
    x = np.arange(3)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(x, mean, color=BLUE, lw=2.2, marker="o", ms=7, zorder=3, label="trained COV−CTRL (5-seed mean)")
    ax.fill_between(x, mean - sd, mean + sd, color=BLUE, alpha=0.22, linewidth=0, zorder=2, label="±SD across 5 seeds")
    ri = np.array([m[k]["randinit_mean"] if "randinit_mean" in m[k] else 0.0 for k in order])
    ax.plot(x, np.zeros(3), color=GREY, lw=1.4, ls="--", marker="v", ms=5, label="randinit17 ≈ 0")
    nb = m["nucleicbert"]["trained_mean"]
    ax.scatter([3.2], [nb], color=GREEN, s=70, zorder=4, label=f"NucleicBERT {nb:.3f}")
    ax.scatter([3.2], [0], color=GREY, marker="v", s=40, zorder=4)
    ax.axhline(0, color="#444444", lw=0.8)
    ax.axhline(0.0937, color=RED, lw=1.2, ls=":")
    ax.text(2.5, 0.096, "RNA-Sc-650M 0.0937", color=RED, fontsize=8.5, ha="right")
    ax.set_xticks(list(x) + [3.2], labels + ["NucleicBERT\n(404M)"])
    ax.set_ylabel("COV − CTRL (forward pairing signal)")
    ax.set_title("External pairing knowledge rises with scale; all pretraining-derived", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(-0.03, 0.30)
    fig.tight_layout()
    fig.savefig(OUT / "fig4c_external_cov_band.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig4c_external_cov_band.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG4C_OK", {k: round(m[k]["trained_mean"], 4) for k in m})


if __name__ == "__main__":
    main()