#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.72 求解器头对头（head-to-head）跨数据集对比表 + 图。

用户要求：不同求解器头之间在不同数据集上的对比（头 vs 头，非头 vs 其他模型）。
读 results root（本地拉回镜像：rnasc/、external_fast/RiNALMo-giga/、mea/RiNALMo-giga/，可选 context/、bpm/）：
  heads（行）：
    RNA-Sc baseline / v15(FT+K10+GC) / v16(focal K20+GC)
    giga baseline / giga K10+GC / giga K20+GC / giga K20+GC+MEA
    (可选) giga context head (p2_71) / giga full-matrix lm (p2_70)
  列：8 数据集。cell = 3 种子均值 ± SD（最优头加粗）。
产物 SOLVER_HEAD_TO_HEAD_TABLE_20261217.md + fig_headtohead.{png,pdf}。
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
HEADS = [
    ("RNA-Sc baseline", "rnasc", "baseline_frozen"),
    ("RNA-Sc v15(FT+K10+GC)", "rnasc", "v15_ft_stack"),
    ("RNA-Sc v16(focal K20+GC)", "rnasc", "v16_focal_stack"),
    ("giga baseline", "ext", "baseline_frozen"),
    ("giga K10+GC", "ext", "frozen_K10_stack"),
    ("giga K20+GC", "ext", "frozen_K20_stack"),
    ("giga K20+GC+MEA", "mea", "mea"),
]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def get_mean_sd(source, arm, ds):
    if source == "rnasc":
        d = load(ROOT / "rnasc" / f"{ds}.json")
    elif source == "ext":
        d = load(ROOT / "external_fast" / "RiNALMo-giga" / f"{ds}.json")
    elif source == "mea":
        d = load(ROOT / "mea" / "RiNALMo-giga" / f"{ds}.json")
    else:
        d = load(ROOT / source / f"{ds}.json")
    if not d or "aggregate" not in d or arm not in d["aggregate"]:
        return None, None
    m = d["aggregate"][arm]
    sd = d.get("sd", {}).get(arm) if isinstance(d.get("sd"), dict) else None
    if sd is None:
        ps = d.get("per_seed", {})
        vals = []
        for s, v in ps.items():
            if isinstance(v, dict) and arm in v and isinstance(v[arm], (int, float)):
                vals.append(float(v[arm]))
        if len(vals) >= 2:
            m = float(np.mean(vals)); sd = float(np.std(vals, ddof=1))
    return m, sd


def main():
    # table
    means = {h[0]: {} for h in HEADS}
    sds = {h[0]: {} for h in HEADS}
    for label, src, arm in HEADS:
        for ds in DATASETS:
            m, sd = get_mean_sd(src, arm, ds)
            means[label][ds] = m
            sds[label][ds] = sd
    # best per dataset
    best = {}
    for ds in DATASETS:
        cand = [(means[h][ds], h) for h, _, _ in HEADS if means[h][ds] is not None]
        best[ds] = max(cand)[1] if cand else None
    md = ["# 求解器头对头对比（pair-F1，3 种子均值±SD；跨 8 数据集零样本）", "",
          "cohort：全部为零样本到目标集（不重训/不重校准；校准参数来自 bpRNA val）。BPfold/RNAfold 为外部对照（见 G6 表），本表只做**求解器头之间**的头对头。", "",
          "| 求解器头 | " + " | ".join(DS_LABEL[d] for d in DATASETS) + " |",
          "|---|" + "---|" * len(DATASETS)]
    for label, _, _ in HEADS:
        cells = []
        for ds in DATASETS:
            m, sd = means[label][ds], sds[label][ds]
            if m is None:
                cells.append("—")
            else:
                c = f"{m:.4f}" + (f"±{sd:.4f}" if sd is not None else "")
                if best[ds] == label:
                    c = f"**{c}**"
                cells.append(c)
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    # summary of best head per dataset
    md += ["", "## 每数据集最佳求解器头", "", "| 数据集 | 最佳头 | F1(均值) | 次优头(Δ) |", "|---|---|---|---|"]
    for ds in DATASETS:
        cand = sorted([(means[h][ds], h) for h, _, _ in HEADS if means[h][ds] is not None], reverse=True)
        if not cand:
            continue
        b1 = cand[0]
        b2 = cand[1] if len(cand) > 1 else (None, "—")
        md.append(f"| {DS_LABEL[ds]} | {b1[1]} | {b1[0]:.4f} | {b2[1]}(Δ{b2[0]-b1[0]:+.4f}) |" if b2[0] is not None else f"| {DS_LABEL[ds]} | {b1[1]} | {b1[0]:.4f} | — |")
    # average over datasets per head
    md += ["", "## 各头 8 数据集平均 F1（描述性）", "", "| 求解器头 | 平均 F1 |", "|---|---|"]
    avgs = {}
    for label, _, _ in HEADS:
        vals = [means[label][ds] for ds in DATASETS if means[label][ds] is not None]
        if vals:
            avgs[label] = float(np.mean(vals))
    for label, a in sorted(avgs.items(), key=lambda x: -x[1]):
        md.append(f"| {label} | {a:.4f} |")
    (OUT / "SOLVER_HEAD_TO_HEAD_TABLE_20261217.md").write_text("\n".join(md))
    print("\n".join(md[:14]))
    # figure: grouped bars (dataset x head)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        heavy = [h for h, _, _ in HEADS if not h.startswith("RNA-Sc baseline")]
        x = np.arange(len(DATASETS))
        w = 0.13
        fig, ax = plt.subplots(figsize=(13, 4.8))
        for i, h in enumerate(heavy):
            vals = [means[h][ds] if means[h][ds] is not None else np.nan for ds in DATASETS]
            ax.bar(x + (i - len(heavy) / 2 + 0.5) * w, vals, width=w, label=h)
        ax.set_xticks(x)
        ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("pair-F1 (3-seed mean)")
        ax.set_title("Head-to-head: solver heads across 8 datasets (zero-shot)")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / "fig_headtohead.png", dpi=150)
        fig.savefig(OUT / "fig_headtohead.pdf")
        print("FIG saved")
    except Exception as e:
        print("fig skipped", e)


if __name__ == "__main__":
    main()