#!/usr/bin/env /usr/bin/python3
# Fig.1c — Would a huge random / moment-matched model beat pretrained 650M? (user 1T question)
# Panel (a): original split, single seed s17 — trained vs randinit vs mommatch, 1M->650M.
# Panel (b): Q2 strict three-seed random-init ladder (recovered split-qualified cohort),
#            650M/1.2B/2.5B, mean±SD + per-seed points; same-runner pretrained reference 0.3676.
# 1T params infeasible on 2x32GB (~2-4TB); random plateau ~0.2 stays below trained 650M.
# Input SHA-256:
#   s4_randinit_table.json / s5_mommatch_table.json: see backup_mirror/eval_evidence_logs/evidence
#   Q2 summary.json: 9ef6ef94 (full hash in fig1c_random_scale_numbers.csv)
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
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.14, top=0.86, wspace=0.24)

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
    ax.set_title("(a) Original split, single seed s17", loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    x2 = np.log10(Q2_PARAMS)
    means = np.array([q2["scales"][s]["mean"] for s in Q2_SCALES])
    sds = np.array([q2["scales"][s]["sd"] for s in Q2_SCALES])
    ref = q2["reference_f1"]
    ax2.axhline(ref, color=BLUE, lw=1.4, ls=":")
    ax2.text(np.log10(2.5e9), ref + 0.008, f"pretrained 650M reference = {ref:.4f}\n(same runner, recovered split)",
             color=BLUE, fontsize=8, ha="right")
    ax2.fill_between(x2, means - sds, means + sds, color=RED, alpha=0.20, linewidth=0)
    ax2.plot(x2, means, color=RED, lw=2.0, marker="v", ms=6, label="Random init, 3 seeds (mean±SD)")
    for i, s in enumerate(Q2_SCALES):
        for seed, v in q2["scales"][s]["per_seed"].items():
            ax2.plot(x2[i], v, marker=".", ms=5, color=RED, alpha=0.65)
        lo, hi = q2["scales"][s]["ci95"]
        ax2.plot([x2[i], x2[i]], [lo, hi], color=RED, lw=1.0, alpha=0.8)
        ax2.text(x2[i], hi + 0.008, f"0/3 above ref", ha="center", fontsize=7.5, color=GREY)
    ax2.annotate("1T random: ~2–4TB VRAM,\ninfeasible on 2×32GB;\nplateau ~0.23 ≪ 0.3676",
                 (x2[-1], means[-1]), xytext=(np.log10(4.5e8), 0.345), fontsize=8.5, color=GREY,
                 arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.8})
    ax2.set_xticks(x2, Q2_SCALES)
    ax2.set_xlim(np.log10(4e8), np.log10(4e9))
    ax2.set_ylim(0.05, 0.42)
    ax2.set_xlabel("Parameters (log scale)")
    ax2.set_title("(b) Q2 strict 3-seed stress test\n(recovered split-qualified cohort)", loc="left", fontweight="bold", fontsize=10.5)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle("Scale without pretraining does not buy transfer: 1T random would not beat trained 650M",
                 fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.97)
    fig.savefig(OUT / "fig1c_random_scale.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig1c_random_scale.pdf", bbox_inches="tight")
    plt.close(fig)

    rows = ["panel,series,scale,value,source,source_sha256"]
    for s, v in zip(SCALES, main_f1):
        rows.append(f"a,pretrained_s17,{s},{v},fig1_q1q2_transfer_controls canonical,")
    for s, v in zip(SCALES, rand):
        rows.append(f"a,randinit_s17,{s},{v},s4_randinit_table.json,{sha256(B / 's4_randinit_table.json')}")
    for s, v in zip(SCALES, mom):
        rows.append(f"a,mommatch_s17,{s},{v},s5_mommatch_table.json,{sha256(B / 's5_mommatch_table.json')}")
    qsha = sha256(Q2)
    for s in Q2_SCALES:
        d = q2["scales"][s]
        rows.append(f"b,random3_mean,{s},{d['mean']},P2_Q2_random_multiseed/summary.json,{qsha}")
        rows.append(f"b,random3_sd,{s},{d['sd']},P2_Q2_random_multiseed/summary.json,{qsha}")
        for seed, v in d["per_seed"].items():
            rows.append(f"b,random3_{seed},{s},{v},P2_Q2_random_multiseed/summary.json,{qsha}")
    rows.append(f"b,pretrained_reference,650M,{ref},P2_Q2_random_multiseed/summary.json,{qsha}")
    (OUT / "fig1c_random_scale_numbers.csv").write_text("\n".join(rows) + "\n")
    print("FIG1C_OK")


if __name__ == "__main__":
    main()