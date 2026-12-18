from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[4]
RES = REPO / "p2/20261217/results_p278_probe_solver/giga_summary.json"
OUT = ROOT / "figs_v6"
DATASETS = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
ARMS = ["baseline_frozen", "S2_bilinear_DP", "naive_pair_MLP", "K10+GC", "K20+GC", "K20+GC+MEA"]
LABELS = ["baseline", "S2 linear-bilinear", "naive pair-MLP", "K10+GC", "K20+GC", "K20+GC+MEA"]


def main() -> None:
    data = json.loads(RES.read_text())["datasets"]
    mat = []
    for arm in ARMS:
        row = []
        for ds in DATASETS:
            if arm in ["S2_bilinear_DP", "naive_pair_MLP"]:
                row.append(data[ds]["K20+GC"][arm]["probe_mean"])
            else:
                row.append(data[ds][arm]["S2_bilinear_DP"]["solver_mean"])
        mat.append(row)
    mat = np.array(mat)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11.8, 4.4))
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0.45, vmax=0.86)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if mat[i,j] > 0.68 else "#272727")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xticks(range(len(DATASETS)), DATASETS, rotation=25, ha="right")
    ax.add_patch(plt.Rectangle((-0.5, 3.5), 8, 1, fill=False, edgecolor="#B64342", linewidth=2))
    ax.set_title("Representation-matched giga: K20+GC is the strongest pre-specified arm", loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("pair-F1")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_giga_solver_heads_corrected.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_giga_solver_heads_corrected.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIG_GIGA_CORRECTED_OK", mat.mean(axis=1).tolist())


if __name__ == "__main__":
    main()
