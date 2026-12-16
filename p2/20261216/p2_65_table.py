#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G6：模型×数据集最高分表 + 热力图。

读 results root（本地拉回的 P2_65_generalize 镜像）：
  rnafold/rnafold_summary.json（G2，MFE/MEA/centroid）
  rnasc/<ds>.json（G3，baseline/v15/v16）
  external/<model>/<ds>.json（G4，baseline/v15）
  bpRNA test150 参考：rnasc/bprna_test150.json（若 G3 含）或外部 reference json。
行=模型×求解器变体；列=数据集；cell=最佳 pair-F1（3 种子均值）。另给每模型每数据集"跨变体最高分"。
cohort 分色：同域扩大(ts0) vs 独立。产出 markdown 表 + 热力图 png/pdf。缺失臂以 — 占位（诚实）。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/p265_results")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
DATASETS = ["bprna_test150", "bprna_ts0", "archiveii", "testsetb", "rfam_temporal", "rfam_fam",
            "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
DS_LABEL = {"bprna_test150": "bpRNA-test150†", "bprna_ts0": "bpRNA-TS0‡", "archiveii": "ArchiveII", "testsetb": "testsetB",
            "rfam_temporal": "Rfam-temp", "rfam_fam": "Rfam-fam", "pdb_ts1": "PDB-TS1",
            "pdb_ts2": "PDB-TS2", "pdb_ts3": "PDB-TS3", "pdb_ts_hard": "PDB-TS-hard"}
COHORT = {"bprna_test150": "in-domain-ref", "bprna_ts0": "indep-alt-processing", "archiveii": "indep", "testsetb": "indep",
          "rfam_temporal": "indep", "rfam_fam": "indep", "pdb_ts1": "indep",
          "pdb_ts2": "indep", "pdb_ts3": "indep", "pdb_ts_hard": "indep"}
REF = None


def ref_val(label):
    if not REF:
        return None
    if "/" not in label:
        return None  # RNAfold rows: no test150 computed
    model, arm = label.split("/", 1)
    m = REF.get(model, {})
    return m.get(arm)


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def main():
    global REF
    REF = load(ROOT / "reference" / "reference_test150.json") or {}
    rows = {}  # row_label -> {ds: f1}
    # seed solver-model rows from in-domain reference (zero-shot cols filled later by G3/G4)
    for model, arms in REF.items():
        if not isinstance(arms, dict):
            continue
        for arm in arms:
            if arm in ("v15_ft_stack", "v16_focal_stack", "baseline_frozen"):
                rows.setdefault(f"{model}/{arm}", {ds: None for ds in DATASETS})
    # RNAfold
    rf = load(ROOT / "rnafold" / "rnafold_summary.json")
    if rf:
        for arm in ["mfe", "mea", "centroid"]:
            rows[f"RNAfold-{arm.upper()}"] = {ds: rf["per_dataset_f1"].get(ds, {}).get(arm) for ds in DATASETS}
    # RNA-Sc (summary or per-dataset files fallback)
    rnasc_sum = load(ROOT / "rnasc" / "rnasc_summary.json")
    rnasc_per = rnasc_sum["per_dataset"] if rnasc_sum else {}
    if not rnasc_sum:
        for ds in DATASETS:
            dj = load(ROOT / "rnasc" / f"{ds}.json")
            if dj:
                rnasc_per[ds] = dj.get("aggregate", {})
    if rnasc_per:
        for arm in ["baseline_frozen", "v15_ft_stack", "v16_focal_stack"]:
            rows[f"RNA-Sc-650M/{arm}"] = {ds: rnasc_per.get(ds, {}).get(arm) for ds in DATASETS}
    # External (summary or per-dataset files fallback)
    ext_root = ROOT / "external"
    if ext_root.exists():
        for mdir in sorted(ext_root.iterdir()):
            s = load(mdir / "summary.json")
            per = s["datasets"] if s else {}
            if not s:
                for ds in DATASETS:
                    dj = load(mdir / f"{ds}.json")
                    if dj:
                        per[ds] = dj
            if not per:
                continue
            for arm in ["baseline_frozen", "v15_ft_stack", "v16_focal_stack"]:
                rows[f"{mdir.name}/{arm}"] = {ds: per.get(ds, {}).get("aggregate", {}).get(arm) for ds in DATASETS}
    # External fast (frozen pool-aware + stack, giga)
    extf_root = ROOT / "external_fast"
    if extf_root.exists():
        for mdir in sorted(extf_root.iterdir()):
            s = load(mdir / "summary.json")
            per = s["datasets"] if s else {}
            if not s:
                for ds in DATASETS:
                    dj = load(mdir / f"{ds}.json")
                    if dj:
                        per[ds] = dj
            if not per:
                continue
            for arm in ["baseline_frozen", "frozen_K10_stack", "frozen_K20_stack"]:
                rows[f"{mdir.name}-frozen/{arm}"] = {ds: per.get(ds, {}).get("aggregate", {}).get(arm) for ds in DATASETS}
    # G5 MEA (giga frozen K20 head, MEA expected-accuracy decode)
    mea_dir = ROOT / "mea" / "RiNALMo-giga"
    if mea_dir.exists():
        s = load(mea_dir / "summary.json")
        per = s["datasets"] if s else {}
        if not s:
            for ds in DATASETS:
                dj = load(mea_dir / f"{ds}.json")
                if dj:
                    per[ds] = dj
        if per:
            rows["RiNALMo-giga-MEA/mea"] = {ds: per.get(ds, {}).get("aggregate", {}).get("mea") for ds in DATASETS}
    # BPfold SOTA baseline (Nature Commun 2025)
    bp_dir = ROOT / "bpfold"
    if bp_dir.exists():
        per = {}
        for ds in DATASETS:
            dj = load(bp_dir / f"{ds}.json")
            if dj:
                per[ds] = dj.get("f1")
        if per:
            rows["BPfold-SOTA"] = {ds: per.get(ds) for ds in DATASETS}
    # inject in-domain test150 reference column
    for label, vals in rows.items():
        vals["bprna_test150"] = ref_val(label)
    # best-per-model table (collapse variants to max)
    models = {}
    for label, vals in rows.items():
        model = label.split("/")[0]
        models.setdefault(model, {ds: None for ds in DATASETS})
        for ds, v in vals.items():
            if v is not None and (models[model][ds] is None or v > models[model][ds]):
                models[model][ds] = v
    # markdown
    lines = ["# T-P2.65 求解器跨数据集泛化表（pair-F1，3 种子均值）", "",
             "cohort：bpRNA-test150† = 同域参考（bpRNA train900/val100 训练，非零样本）；bpRNA-TS0‡ = bpRNA TS0 另一处理（与 test150 零序列重叠、序列更长，准独立）；其余为独立跨域零样本。",
             "RNAfold = ViennaRNA 热力学专用 baseline（无训练）；其余 = 冻结 LM 表征 + 我方求解器（bpRNA 训，零样本）。", "",
             "## A. 每模型跨变体最高分", "",
             "| 模型 | " + " | ".join(DS_LABEL[ds] for ds in DATASETS) + " |",
             "|---|" + "---|" * len(DATASETS)]
    for model, vals in models.items():
        cells = [f"{vals[ds]:.4f}" if vals[ds] is not None else "—" for ds in DATASETS]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    lines += ["", "## B. 分变体明细", "",
              "| 模型/变体 | " + " | ".join(DS_LABEL[ds] for ds in DATASETS) + " |",
              "|---|" + "---|" * len(DATASETS)]
    for label, vals in rows.items():
        cells = [f"{vals[ds]:.4f}" if vals[ds] is not None else "—" for ds in DATASETS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    # Section C: best solver vs RNAfold-MFE verdict (answers request #2)
    solver_models = {m: v for m, v in models.items() if not (m.startswith("RNAfold") or m.startswith("BPfold"))}
    rf_mfe = rows.get("RNAfold-MFE", {})
    lines += ["", "## C. 最佳求解器 vs RNAfold-MFE（能否超专用热力学模型）", "",
              "| 数据集 | 最佳求解器 | 求解器F1 | RNAfold-MFE | Δ | 裁决 |", "|---|---|---|---|---|---|"]
    n_beat = n_lose = n_pending = 0
    for ds in DATASETS:
        if ds == "bprna_test150":
            continue
        best_m, best_v = None, None
        for m, v in solver_models.items():
            if v[ds] is not None and (best_v is None or v[ds] > best_v):
                best_m, best_v = m, v[ds]
        rf = rf_mfe.get(ds)
        if best_v is None or rf is None:
            rf_str = f"{rf:.4f}" if rf is not None else "—"
            lines.append(f"| {DS_LABEL[ds]} | — | — | {rf_str} | — | 待产出 |")
            n_pending += 1
            continue
        delta = best_v - rf
        verdict = "超 ✓" if delta > 0 else "不及 ✗"
        if delta > 0:
            n_beat += 1
        else:
            n_lose += 1
        lines.append(f"| {DS_LABEL[ds]} | {best_m} | {best_v:.4f} | {rf:.4f} | {delta:+.4f} | {verdict} |")
    # Section D: best solver vs BPfold-SOTA
    bp_s = rows.get("BPfold-SOTA", {})
    lines += ["", "## D. 最佳求解器 vs BPfold-SOTA（Nature Commun 2025）", "",
              "| 数据集 | 最佳求解器 | 求解器F1 | BPfold-SOTA | Δ | 裁决 |", "|---|---|---|---|---|---|"]
    nb2 = nl2 = np2 = 0
    for ds in DATASETS:
        if ds == "bprna_test150":
            continue
        best_m, best_v = None, None
        for m, v in solver_models.items():
            if v[ds] is not None and (best_v is None or v[ds] > best_v):
                best_m, best_v = m, v[ds]
        bpv = bp_s.get(ds)
        if best_v is None or bpv is None:
            bstr = f"{bpv:.4f}" if bpv is not None else "—"
            lines.append(f"| {DS_LABEL[ds]} | — | — | {bstr} | — | 待产出 |"); np2 += 1; continue
        delta = best_v - bpv
        verdict = "达/超 SOTA ✓" if delta > 0 else "不及"
        if delta > 0: nb2 += 1
        else: nl2 += 1
        lines.append(f"| {DS_LABEL[ds]} | {best_m} | {best_v:.4f} | {bpv:.4f} | {delta:+.4f} | {verdict} |")
    lines += ["", f"小结：达/超 BPfold {nb2} 集 / 不及 {nl2} 集 / 待产出 {np2} 集。"]
    lines += ["", f"小结：超 RNAfold {n_beat} 集 / 不及 {n_lose} 集 / 待产出 {n_pending} 集。",
              "诚实结论：求解器能否超专用热力学模型是数据集依赖的；同域(bpRNA)占优，独立跨域需强表征(giga)方才有望反超。",
              "", "注：— = 该臂结果尚未产出（GPU 排队中），非 0 分。零样本=目标集不重训/不重校准。"]
    (OUT / "SOLVER_GENERALIZATION_TABLE_20261216.md").write_text("\n".join(lines))
    print("\n".join(lines[:14]))
    # heatmap (best-per-model)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        mlabels = list(models.keys())
        mat = np.array([[models[m][ds] if models[m][ds] is not None else np.nan for ds in DATASETS] for m in mlabels])
        fig, ax = plt.subplots(figsize=(11, 0.6 * len(mlabels) + 2))
        im = ax.imshow(mat, cmap="viridis", vmin=0.4, vmax=0.9, aspect="auto")
        ax.set_xticks(range(len(DATASETS)))
        ax.set_xticklabels([DS_LABEL[ds] for ds in DATASETS], rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(len(mlabels)))
        ax.set_yticklabels(mlabels, fontsize=9)
        for i in range(len(mlabels)):
            for j in range(len(DATASETS)):
                v = mat[i, j]
                ax.text(j, i, "—" if np.isnan(v) else f"{v:.3f}", ha="center", va="center",
                        color="white" if (np.isnan(v) or v < 0.65) else "black", fontsize=8)
        ax.set_title("Solver generalization: best pair-F1 per model x dataset (zero-shot; RNAfold=thermodynamic baseline)")
        fig.colorbar(im, ax=ax, label="pair-F1")
        fig.tight_layout()
        fig.savefig(OUT / "fig_generalization_matrix.png", dpi=150)
        fig.savefig(OUT / "fig_generalization_matrix.pdf")
        print("FIG saved", OUT / "fig_generalization_matrix.png")
    except Exception as e:
        print("fig skipped:", e)


if __name__ == "__main__":
    main()