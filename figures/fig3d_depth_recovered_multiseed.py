#!/usr/bin/env python3
# Fig.3d — Recovered-split multi-seed readout depth at 300M/650M (Q4, split-qualified extension).
# Question: With three training seeds, where is family signal readable at high scale, and how
#           stable is the best-layer coordinate? Complements fig3b/fig3c (original-split cohort).
# Input: 补证_P2_20261125/results/P2_33_depth_profiles/{depth_profiles,provenance}.json
#   - P2.33 per-layer family macro-F1 profiles, recovered split, 20k/4k, layer_seed=17+layer.
#   - Fail-closed: provenance.status=validated, every run p218_consistency.match=True,
#     and depth_profiles sha256 must equal EXPECTED_SHA (filled after sha256-verified pull).
# Caliber: recovered-split cohort ONLY; original-split s17 best-layer rel shown as hollow
#   reference points (300M 0.957, 650M 0.296) and NEVER averaged with recovered seeds.
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_33_depth_profiles"
OUT = ROOT / "figs_v6"
EXPECTED_SHA = "70e3785391bdfa3e49e0c63615f66f615c22ce06c4dfdbd56911e9cae459fa54"  # sha256-verified pull 2026-12-10
BLUE = "#0F4D92"; RED = "#B64342"; GREY = "#767676"; TEAL = "#2E7D8A"
SCALES = ["300M", "650M"]
SEEDS = ["s17", "s29", "s43"]
ORIG_S17_REL = {"300M": 0.957, "650M": 0.296}  # original-split s17, fig3b/s1_final_verdict


def main():
    dp = RES / "depth_profiles.json"
    pv = RES / "provenance.json"
    if not dp.exists() or not pv.exists():
        raise SystemExit("P233_NOT_READY")
    sha = hashlib.sha256(dp.read_bytes()).hexdigest()
    if EXPECTED_SHA and sha != EXPECTED_SHA:
        raise SystemExit(f"SHA_MISMATCH {sha}")
    d = json.loads(dp.read_text())
    prov = json.loads(pv.read_text())
    if prov.get("status") != "validated":
        raise SystemExit("PROVENANCE_NOT_VALIDATED")
    for k, v in prov.get("p218_consistency", {}).items():
        if not v.get("match"):
            raise SystemExit(f"P218_CONSISTENCY_FAIL {k}")
    if set(prov.get("p218_consistency", {})) != {f"{s}_{seed}" for s in SCALES for seed in SEEDS}:
        raise SystemExit("P233_RUNS_INCOMPLETE")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # (a) per-seed best-layer relative depth + mean±SD, original-split s17 as hollow reference
    ax = axes[0]
    xs = np.arange(len(SCALES))
    means, sds = [], []
    for i, s in enumerate(SCALES):
        rels = [d["per_run"][f"{s}_{seed}"]["rel_depth"] for seed in SEEDS]
        means.append(float(np.mean(rels))); sds.append(float(np.std(rels, ddof=1)))
        ax.scatter([i - 0.12, i, i + 0.12], rels, color=BLUE, s=42, zorder=4,
                   label="per-seed best layer (recovered)" if i == 0 else None)
    ax.errorbar(xs, means, yerr=sds, fmt="D", color=RED, ms=8, capsize=5, lw=1.6,
                label="mean ± SD (3 seeds, recovered)", zorder=5)
    ax.scatter(xs, [ORIG_S17_REL[s] for s in SCALES], marker="o", s=90, facecolors="none",
               edgecolors=GREY, linewidths=1.8, label="original-split s17 (fig3b)", zorder=6)
    for i, s in enumerate(SCALES):
        ax.text(i, means[i] + sds[i] + 0.04, f"{means[i]:.3f}±{sds[i]:.3f}",
                ha="center", fontsize=9, color=RED)
    ax.set_xticks(xs, SCALES); ax.set_ylabel("best-layer relative depth  layer/(n_layers−1)")
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("a  Best-layer coordinate is seed- and protocol-dependent", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # (b) per-layer mean F1 profile across seeds (recovered), mean±SD band on rel-depth grid
    ax = axes[1]
    grid = np.linspace(0, 1, 200)
    for s, color in zip(SCALES, [BLUE, TEAL]):
        profs = []
        for seed in SEEDS:
            run = d["per_run"][f"{s}_{seed}"]
            L = run["n_layers"]
            f1 = np.array([row["f1"] for row in run["layers"]])
            rel = np.arange(L) / (L - 1)
            profs.append(np.interp(grid, rel, f1))
        m = np.mean(profs, axis=0); sd = np.std(profs, axis=0, ddof=1)
        ax.plot(grid, m, color=color, lw=2, label=f"{s} (3-seed mean, recovered)")
        ax.fill_between(grid, m - sd, m + sd, color=color, alpha=0.20, linewidth=0)
    ax.set_xlabel("relative depth  layer/(n_layers−1)"); ax.set_ylabel("family macro-F1 (recovered pool)")
    ax.set_title("b  Per-layer family readout, mean ± SD over seeds", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("High-scale readout depth, three training seeds (recovered-split cohort, split-qualified)",
                 fontsize=12, fontweight="bold", x=0.06, ha="left", y=1.02)
    fig.text(0.06, -0.04,
             "Recovered split only; not merged with the original-split 1M–100M curve. Hollow points = original-split s17 "
             "best layer (fig3b). P2.33 best-layer values reproduce P2.18 exactly (fail-closed consistency gate).",
             fontsize=8.5, color=GREY, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig3d_depth_recovered_multiseed.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig3d_depth_recovered_multiseed.pdf", bbox_inches="tight")
    plt.close(fig)

    rows = [["item", "value", "source", "caliber"]]
    src = "project:补证_P2_20261125/results/P2_33_depth_profiles/depth_profiles.json"
    for s in SCALES:
        sm = d["summary"][s]
        rows.append([f"{s} recovered rel_depth mean", f"{sm['rel_depth_mean']:.4f}", f"{src}:summary.{s}.rel_depth_mean", "Mean over s17/s29/s43 best-layer rel_depth; recovered split"])
        rows.append([f"{s} recovered rel_depth SD", f"{sm['rel_depth_sd']:.4f}", f"{src}:summary.{s}.rel_depth_sd", "Sample SD ddof=1 over three seeds"])
        for seed in SEEDS:
            rows.append([f"{s} recovered {seed} rel_depth", f"{sm['rel_depth_per_seed'][seed]:.4f}", f"{src}:summary.{s}.rel_depth_per_seed.{seed}", "Per-seed best-layer rel_depth; recovered split"])
    (OUT / "fig3d_depth_recovered_multiseed_numbers.csv").write_text(
        "\n".join(",".join(r) for r in rows) + "\n")
    print("FIG3D_OK", sha)
    print(json.dumps(d["summary"], indent=2))


if __name__ == "__main__":
    main()