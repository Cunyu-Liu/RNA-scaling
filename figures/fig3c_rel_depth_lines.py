#!/usr/bin/env /usr/bin/python3
# Fig.3c — Relative readout depth across all controlled experiments (Q4), error-band style.
# Question: How does the best readout depth shift with scale, budget, corpus, and training time?
# Panels: (a) main 2B (3-seed mean±SD band) vs 5.9B; (b) de-rRNA before/after;
#         (c) depth vs pretraining nt (10M erosion, 650M shallow reversal); (d) corpus arms.
# Input SHA-256 (verified at runtime):
# probe_results.jsonl: a9bc5f93232ed51d094e66634e2609794e1221af6667d20beafc5a778e0e0315
# p1_derna_discriminator.json: (see load)
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
OUT = ROOT / "figs_v6"
B = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/backup_mirror/eval_evidence_logs")
PROBE = B / "eval" / "probe_results.jsonl"
P1 = B / "evidence" / "p1_derna_discriminator.json"
BLUE = "#0F4D92"; BLUE2 = "#3775BA"; GREEN = "#42949E"; RED = "#B64342"; GREY = "#767676"; ORANGE = "#E0A458"; PURPLE = "#8E6C8A"
SCALES = ["1M", "10M", "30M", "100M", "300M", "650M"]
X = np.arange(len(SCALES))


def best_rel():
    rows = [json.loads(l) for l in open(PROBE)]
    byrun = defaultdict(list)
    for r in rows:
        byrun[r["run"]].append(r)
    best = {}
    for run, rr in byrun.items():
        mx = max(r["ckpt_nt"] for r in rr)
        fin = [r for r in rr if r["ckpt_nt"] == mx]
        L = max(r["layer"] for r in fin) + 1
        b = max(fin, key=lambda r: r["f1_macro"])
        best[run] = (b["layer"] / (L - 1), b["f1_macro"], mx)
    return best


def band(ax, x, mean, sd, color, label):
    mean = np.asarray(mean); sd = np.asarray(sd)
    ax.plot(x, mean, color=color, lw=2, marker="o", ms=5, label=label, zorder=3)
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.22, linewidth=0, zorder=2)


def main():
    digest = hashlib.sha256(PROBE.read_bytes()).hexdigest()
    assert digest == "a9bc5f93232ed51d094e66634e2609794e1221af6667d20beafc5a778e0e0315", digest
    best = best_rel()
    p1 = json.loads(P1.read_text())

    def rel(run):
        return best[run][0] if run in best else None

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))
    fig.subplots_adjust(hspace=0.42, wspace=0.30, left=0.07, right=0.95, bottom=0.08, top=0.86)

    # (a) main 2B 3-seed band vs 5.9B
    ax = axes[0, 0]
    m_mean, m_sd, xs = [], [], []
    for i, s in enumerate(SCALES):
        seeds = ["s17", "s29", "s43"] if s in ["1M", "10M", "30M", "100M"] else ["s17"]
        vals = [rel(f"RNA-Sc-{s}_{sd}") for sd in seeds if rel(f"RNA-Sc-{s}_{sd}") is not None]
        m_mean.append(np.mean(vals)); m_sd.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0); xs.append(i)
    band(ax, xs, m_mean, m_sd, BLUE, "main 2B (3-seed ±SD)")
    b59 = [rel(f"RNA-Sc-{s}_s17_b59") for s in ["30M", "100M", "300M", "650M"]]
    ax.plot([2, 3, 4, 5], b59, color=GREEN, lw=2, marker="^", ms=5, label="5.9B (s17)")
    ax.set_xticks(X, SCALES); ax.set_ylabel("best-layer relative depth")
    ax.set_title("a  Budget shifts readout depth", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); ax.set_ylim(-0.05, 1.1)

    # (b) de-rRNA before/after
    ax = axes[0, 1]
    ss = ["100M", "300M", "650M"]
    full = [rel(f"RNA-Sc-{s}_s17") for s in ss]
    der = [p1[s]["best"]["rel"] for s in ss]
    ax.plot(range(3), full, color=GREY, lw=2, marker="o", ms=6, label="full corpus (rRNA present)")
    ax.plot(range(3), der, color=RED, lw=2, marker="s", ms=6, label="de-rRNA (P1 intervention)")
    for i, (f, d) in enumerate(zip(full, der)):
        ax.annotate("", xy=(i, d), xytext=(i, f), arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.2})
    ax.set_xticks(range(3), ss); ax.set_ylabel("best-layer relative depth")
    ax.set_title("b  Removing rRNA restores deep readout", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); ax.set_ylim(-0.05, 1.1)

    # (c) depth vs nt time axis
    ax = axes[1, 0]
    for scale, color, mk in [("10M", ORANGE, "o"), ("650M", PURPLE, "s")]:
        pts = []
        for run, (r, f1, nt) in best.items():
            m = re.match(rf"RNA-Sc-{scale}_s17(_ck(\d+))?$", run)
            if m:
                pts.append((nt, r))
        pts.sort()
        ax.plot([p[0] / 1e9 for p in pts], [p[1] for p in pts], color=color, lw=2, marker=mk, ms=4, label=f"{scale} s17")
    ax.set_xlabel("pretraining tokens (B)"); ax.set_ylabel("best-layer relative depth")
    ax.set_title("c  10M erodes shallow; 650M reverses shallow", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); ax.set_ylim(-0.05, 1.1)

    # (d) corpus arms
    ax = axes[1, 1]
    ax.plot(X, [rel(f"RNA-Sc-{s}_s17") for s in SCALES], color=BLUE, lw=2, marker="o", ms=5, label="main")
    for tag, color, mk, ss in [("_rfamcap", PURPLE, "D", ["30M", "100M"]),
                               ("_rinalmocorpus", GREEN, "^", ["30M", "100M", "300M"]),
                               ("_rw1", ORANGE, "v", ["10M", "30M", "100M"])]:
        xs = [SCALES.index(s) for s in ss]
        ax.plot(xs, [rel(f"RNA-Sc-{s}_s17{tag}") for s in ss], color=color, lw=2, marker=mk, ms=5, label=tag.strip("_"))
    ax.set_xticks(X, SCALES); ax.set_ylabel("best-layer relative depth")
    ax.set_title("d  Corpus recipe moves readout depth", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); ax.set_ylim(-0.05, 1.1)

    fig.suptitle("Where family signal is readable: depth shifts with scale, budget, corpus and time",
                 fontsize=13, fontweight="bold", x=0.07, ha="left", y=0.97)
    fig.text(0.07, 0.935,
             "TAKEAWAY: the best readout layer is not fixed — it migrates deep with scale, then reverses shallow at 650M "
             "(rRNA-dominated); removing rRNA restores deep readout. Readout position is a protocol/scale-dependent coordinate, not a stable model property.",
             fontsize=9.5, color=BLUE, fontweight="bold", ha="left", wrap=True)
    fig.savefig(OUT / "fig3c_rel_depth_lines.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig3c_rel_depth_lines.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG3C_OK")


if __name__ == "__main__":
    main()