#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOTS = (
    ROOT / "paper/figs_v6",
    ROOT / "figures",
    ROOT / "p2/20261217/results_p8182_joint",
)
OUT = ROOT / "paper/main_figures_20261220"
Q1_STEM = "fig_q1_recovered_split"
Q6_STEM = "fig_q6_training_seed_budget"


def has_asset(stem: str) -> bool:
    return any((root / f"{stem}.png").exists() for root in ASSET_ROOTS)


def asset(stem: str) -> Path:
    for root in ASSET_ROOTS:
        for ext in ("png", "pdf"):
            path = root / f"{stem}.{ext}"
            if path.exists() and ext == "png":
                return path
    raise FileNotFoundError(stem)


def panel(fig, rect, stem, label):
    ax = fig.add_axes(rect)
    with Image.open(asset(stem)) as im:
        ax.imshow(im)
    ax.axis("off")
    fig.text(rect[0], rect[1] + rect[3] + 0.012, label, fontsize=13, fontweight="bold", color="#12304A")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure1():
    fig = plt.figure(figsize=(12, 9))
    panel(fig, [0.03, 0.52, 0.94, 0.42], "fig1_q1q2_transfer_controls", "A")
    panel(fig, [0.03, 0.06, 0.94, 0.40], Q1_STEM if has_asset(Q1_STEM) else "fig1d_3seed", "B")
    save(fig, "NMI_Figure_1")


def figure2():
    fig = plt.figure(figsize=(12, 8))
    panel(fig, [0.03, 0.05, 0.94, 0.86], "fig2_q3_dualworld", "A")
    save(fig, "NMI_Figure_2")


def figure3():
    fig = plt.figure(figsize=(12, 10))
    panel(fig, [0.03, 0.68, 0.94, 0.25], "fig3d_depth_recovered_multiseed", "A")
    panel(fig, [0.03, 0.38, 0.94, 0.24], "fig3_q4", "B")
    panel(fig, [0.03, 0.06, 0.94, 0.25], "fig_q4_locked_layer", "C")
    save(fig, "NMI_Figure_3")


def figure4():
    fig = plt.figure(figsize=(12, 12))
    panel(fig, [0.03, 0.68, 0.94, 0.26], "fig4_q5_readout_chain", "A")
    panel(fig, [0.03, 0.38, 0.94, 0.23], "fig4d_solver_ladder", "B")
    panel(fig, [0.03, 0.06, 0.94, 0.25], "fig_solver_gap_decomposition", "C")
    save(fig, "NMI_Figure_4")


def figure5():
    if has_asset(Q6_STEM):
        fig = plt.figure(figsize=(12, 14))
        panel(fig, [0.03, 0.77, 0.94, 0.17], "fig5_q6_supply_p237", "A")
        panel(fig, [0.03, 0.55, 0.94, 0.17], "fig_giga_solver_heads_corrected", "B")
        panel(fig, [0.03, 0.33, 0.94, 0.17], "fig_cov_training_seeds", "C")
        panel(fig, [0.03, 0.05, 0.94, 0.23], Q6_STEM, "D")
    else:
        fig = plt.figure(figsize=(12, 12))
        panel(fig, [0.03, 0.69, 0.94, 0.24], "fig5_q6_supply_p237", "A")
        panel(fig, [0.03, 0.40, 0.94, 0.22], "fig_giga_solver_heads_corrected", "B")
        panel(fig, [0.03, 0.08, 0.94, 0.25], "fig_cov_training_seeds", "C")
    save(fig, "NMI_Figure_5")


def main():
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    for path in sorted(OUT.glob("*")):
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
