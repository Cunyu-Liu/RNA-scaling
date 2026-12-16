#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.73 固定 RiNALMo-giga，只比不同求解器头（跨 8 数据集，零样本，3 种子）。

叙事：结构信息在 giga 冻结表征里，需要设计求解器读出。
求解器臂（全部固定 giga 表征，无模型对比）：
  baseline         = 冻结老师 pointwise（无求解器读出设计）
  K10+GC           = 候选池 K10 + LM 读出 + 序列依赖 GC 堆叠先验
  K20+GC           = 候选池 K20 + LM 读出 + 序列依赖 GC 堆叠先验
  K20+GC+MEA       = 同上 + MEA 期望精度解码
数据源：external_fast/RiNALMo-giga/<ds>.json (G4fast) + mea/RiNALMo-giga/<ds>.json (G5)。
cell = 3 种子均值±SD（SD 由 per_seed 复算）；最优头加粗。语义配色统一（基线灰/进阶蓝/最佳红）。
产物：SOLVER_GIGA_HEADS_TABLE_20261217.md + fig_giga_solver_heads.{png,pdf}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/p265_results")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
DATASETS = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
DS_LABEL = {"archiveii": "ArchiveII", "testsetb": "testsetB", "rfam_temporal": "Rfam-temp", "bprna_ts0": "bpRNA-TS0",
            "pdb_ts1": "PDB-TS1", "pdb_ts2": "PDB-TS2", "pdb_ts3": "PDB-TS3", "pdb_ts_hard": "PDB-TS-hard"}
# solver head -> (source file getter, arm key, semantic color)
HEADS = [
    ("baseline", "ext", "baseline_frozen", "#767676"),
    ("K10+GC", "ext", "frozen_K10_stack", "#42949E"),
    ("K20+GC", "ext", "frozen_K20_stack", "#3775BA"),
    ("K20+GC+MEA", "mea", "mea", "#B64342"),
]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def stat(source, arm, ds):
    d = load(ROOT / "external_fast" / "RiNALMo-giga" / f"{ds}.json") if source == "ext" else load(ROOT / "mea" / "RiNALMo-giga" / f"{ds}.json")
    if not d or "aggregate" not in d or arm not in d["aggregate"]:
        return None, None, None
    per_seed = d.get("per_seed", {})
    vals = []
    for s, v in per_seed.items():
        if isinstance(v, dict) and arm in v and isinstance(v[arm], (int, float)):
            vals.append(float(v[arm]))
    m = float(np.mean(vals)) if vals else float(d["aggregate"][arm])
    sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
    return m, sd, vals


def main():
    means = {h[0]: {} for h in HEADS}
    sds = {h[0]: {} for h in HEADS}
    for label, src, arm, _ in HEADS:
        for ds in DATASETS:
            m, sd, _ = stat(src, arm, ds)
            means[label][ds], sds[label][ds] = m, sd
    best = {}
    for ds in DATASETS:
        cand = [(means[h][ds], h) for h, _, _, _ in HEADS if means[h][ds] is not None]
        best[ds] = max(cand)[1] if cand else None
    md = ["# 固定 RiNALMo-giga：不同求解器头跨数据集对比（pair-F1，3 种子均值±SD）", "",
          "叙事：结构信息存在于冻结 giga 表征中，但需设计求解器（候选池供给 + 读出 + 序列依赖堆叠先验 + 解码）才能读出。",
          "协议：零样本（目标集不重训/不重校准，校准参数来自 bpRNA val）；指标=逐序列 pair-F1 宏平均；单位无量纲（0–1）。", "",
          "| 求解器臂（固定 giga） | " + " | ".join(DS_LABEL[d] for d in DATASETS) + " |",
          "|---|" + "---|" * len(DATASETS)]
    for label, _, _, _ in HEADS:
        cells = []
        for ds in DATASETS:
            m, sd = means[label][ds], sds[label][ds]
            if m is None:
                cells.append("—")
            else:
                c = f"{m:.4f}±{sd:.4f}"
                if best[ds] == label:
                    c = f"**{c}**"
                cells.append(c)
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md += ["", "## 每数据集最佳求解器臂", "", "| 数据集 | 最佳臂 | F1 | 次优臂(Δ) |", "|---|---|---|---|"]
    for ds in DATASETS:
        cand = sorted([(means[h][ds], h) for h, _, _, _ in HEADS if means[h][ds] is not None], reverse=True)
        if not cand:
            continue
        b1 = cand[0]
        if len(cand) > 1:
            md.append(f"| {DS_LABEL[ds]} | {b1[1]} | {b1[0]:.4f} | {cand[1][1]}(Δ{cand[1][0]-b1[0]:+.4f}) |")
        else:
            md.append(f"| {DS_LABEL[ds]} | {b1[1]} | {b1[0]:.4f} | — |")
    md += ["", "## 各臂 8 数据集平均 F1（描述性）", "", "| 求解器臂 | 平均 F1 |", "|---|---|"]
    avgs = {h[0]: float(np.mean([means[h[0]][ds] for ds in DATASETS if means[h[0]][ds] is not None])) for h in HEADS}
    for label, a in sorted(avgs.items(), key=lambda x: -x[1]):
        md.append(f"| {label} | {a:.4f} |")
    md += ["", "注：**粗体** = 该数据集最优臂；所有数值回溯 external_fast/RiNALMo-giga/<ds>.json 与 mea/RiNALMo-giga/<ds>.json 的 per_seed 复算。"]

    # --- figure: heatmap (heads x datasets) with semantic color per head as row accent ---
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SOLVER_GIGA_HEADS_TABLE_20261217.md").write_text("\n".join(md))
    print("\n".join(md[:12]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    labels = [h[0] for h in HEADS]
    mat = np.array([[means[l][ds] if means[l][ds] is not None else np.nan for ds in DATASETS] for l in labels])
    cmap = LinearSegmentedColormap.from_list("sem", ["#f0f0f0", "#42949E", "#0F4D92"])
    fig, ax = plt.subplots(figsize=(12, 4.4))
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.30, vmax=0.78)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], rotation=25, ha="right", fontsize=10)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    # row label colors = semantic
    for tick, h in zip(ax.get_yticklabels(), HEADS):
        tick.set_color(h[3]); tick.set_fontweight("bold")
    for i, l in enumerate(labels):
        for j, ds in enumerate(DATASETS):
            v = mat[i, j]
            if not np.isnan(v):
                star = "★" if best[ds] == l else ""
                ax.text(j, i, f"{v:.3f}{star}", ha="center", va="center",
                        color="white" if v > 0.58 else "#232B38", fontsize=9,
                        fontweight="bold" if best[ds] == l else "normal")
    ax.set_title("RiNALMo-giga fixed: different solver heads across 8 datasets (pair-F1, 3-seed mean; ★=best)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="pair-F1")
    fig.tight_layout()
    fig.savefig(OUT / "fig_giga_solver_heads.png", dpi=150)
    fig.savefig(OUT / "fig_giga_solver_heads.pdf")
    print("FIG saved")


if __name__ == "__main__":
    main()