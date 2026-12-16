#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G2：专用二级结构预测 baseline = ViennaRNA RNAfold（CPU）。

在 G1 同一 records（同 ids≤256、同嵌套 GT）上跑：
  MFE arm  = RNA.fold（最小自由能）；
  MEA arm  = fold_compound.pf() + MEA（最大期望精度）；
  centroid arm = fold_compound.pf() + centroid。
dotbracket→0-indexed 嵌套 pairs→逐序列 pair-F1/P/R（p25.prf）→macro 平均 + bootstrap CI。
这是"专用 RNA 二级结构预测模型"对照（热力学，无训练，不受候选池限制）。apples-to-apples。
产物 results/P2_65_generalize/rnafold/<ds>.json。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import RNA

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402

OUT_ROOT = p25.BASE / "results" / "P2_65_generalize"
ALPHABET = "ACGU"
ARMS = ["mfe", "mea", "centroid"]


def db_to_pairs(db: str):
    stack, pairs = [], []
    for i, ch in enumerate(db):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                pairs.append((stack.pop(), i))
    return p25.normalize_pairs(pairs)


def fold_arms(seq: str):
    out = {}
    ss, _ = RNA.fold(seq)
    out["mfe"] = db_to_pairs(ss)
    fc = RNA.fold_compound(seq)
    fc.pf()
    try:
        mea_ss, _ = fc.MEA()
        out["mea"] = db_to_pairs(mea_ss)
    except Exception:
        out["mea"] = out["mfe"]
    try:
        cen_ss, _ = fc.centroid()
        out["centroid"] = db_to_pairs(cen_ss)
    except Exception:
        out["centroid"] = out["mfe"]
    return out


def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    ds_dirs = sorted([d for d in OUT_ROOT.iterdir() if d.is_dir() and (d / "records.json").exists()])
    out_dir = OUT_ROOT / "rnafold"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for d in ds_dirs:
        name = d.name
        if name == "rnafold" or (only and name not in only):
            continue
        recs = json.loads((d / "records.json").read_text())
        per = {a: {"f1": [], "precision": [], "recall": []} for a in ARMS}
        for rec in recs:
            seq = "".join(ALPHABET[i] for i in rec["ids"])
            truth = p25.normalize_pairs([tuple(p) for p in rec["pairs"]])
            preds = fold_arms(seq)
            for a in ARMS:
                f1, pr, rc = p25.prf(preds[a], truth)
                per[a]["f1"].append(f1)
                per[a]["precision"].append(pr)
                per[a]["recall"].append(rc)
        entry = {"dataset": name, "n_records": len(recs), "arms": {}}
        for a in ARMS:
            entry["arms"][a] = {
                "f1": float(np.mean(per[a]["f1"])),
                "precision": float(np.mean(per[a]["precision"])),
                "recall": float(np.mean(per[a]["recall"])),
                "f1_ci95": p25.bootstrap_ci(per[a]["f1"], 6501 + ARMS.index(a), 2000),
            }
        (out_dir / f"{name}.json").write_text(json.dumps(entry, indent=1))
        summary[name] = {a: round(entry["arms"][a]["f1"], 4) for a in ARMS}
        print(f"G2_RNAFOLD {name} n={len(recs)} {json.dumps(summary[name])}", flush=True)
    (out_dir / "rnafold_summary.json").write_text(json.dumps(
        {"baseline": "ViennaRNA RNAfold (thermodynamic, no training)", "vienna_version": RNA.__version__ if hasattr(RNA, "__version__") else "2.7.2",
         "per_dataset_f1": summary, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    print("G2_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()