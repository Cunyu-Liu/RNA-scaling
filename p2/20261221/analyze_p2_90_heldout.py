#!/usr/bin/env python3
"""Analyze P2.90 frozen confirmation results on the unseen test-split panel."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCALES = ("30M", "100M", "300M", "650M")
BUDGETS = ("2B", "5.9B")
ARMS = ("bilinear", "mined", "pool", "fullpool")
SEEDS = (2701, 2702, 2703)
COMPARISONS = (("mined", "bilinear"), ("pool", "bilinear"), ("fullpool", "bilinear"),
               ("pool", "mined"), ("fullpool", "mined"), ("fullpool", "pool"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap(values, seed=9001, draws=2000):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, (draws, len(values)), replace=True).mean(axis=1)
    return {"n_sequences": int(len(values)), "mean": float(values.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def analyze_scale(root, scale, draws):
    path = root / f"per_sequence_{scale}.csv"
    frame = pd.read_csv(path)
    if len(frame) != 7200 or frame.duplicated(["arm", "budget", "seed", "index"]).any():
        raise ValueError(f"{scale}: expected 7200 unique rows")
    if set(frame.arm) != set(ARMS) or set(frame.budget) != set(BUDGETS) or set(frame.seed) != set(SEEDS):
        raise ValueError(f"{scale}: unexpected factorial levels")
    if not frame.AP.dropna().between(0, 1).all():
        raise ValueError(f"{scale}: AP outside [0,1]")
    out = {}
    for metric in ("AP", "f1"):
        wide = frame.pivot_table(index=["index", "seed"], columns=["arm", "budget"], values=metric, aggfunc="first")
        wide = wide.dropna().groupby(level="index").mean()
        cells = {f"{a}_{b}": float(wide[(a, b)].mean()) for a in ARMS for b in BUDGETS}
        budget_gain = {a: float((wide[(a, "5.9B")] - wide[(a, "2B")]).mean()) for a in ARMS}
        comparisons = {}
        for improved, base in COMPARISONS:
            inter = (wide[(improved, "5.9B")] - wide[(base, "5.9B")]) - (wide[(improved, "2B")] - wide[(base, "2B")])
            comparisons[f"{improved}_minus_{base}"] = bootstrap(inter.to_numpy(), draws=draws)
        out["F1" if metric == "f1" else "AP"] = {"cells": cells, "budget_gain": budget_gain,
                                                 "comparisons": comparisons}
    return {"per_sequence_sha256": sha(path), "n_rows": len(frame)}, out


def main():
    root = ROOT / "results/P2_90_heldout_test/results"
    meta_path = ROOT / "results/P2_90_heldout_test/panel_meta.json"
    report = {"protocol": "P2.90 frozen confirmation on unseen test-split panel (300 RNAs)",
              "panel": json.loads(meta_path.read_text()) if meta_path.exists() else None,
              "scales": {}}
    rows = []
    for scale in SCALES:
        hashes, metrics = analyze_scale(root, scale, 2000)
        report["scales"][scale] = {"hash": hashes, "metrics": metrics}
        for metric in ("AP", "F1"):
            r = metrics[metric]
            for comparison, c in r["comparisons"].items():
                rows.append({"scale": scale, "metric": metric, "comparison": comparison,
                             **{f"cell_{k}": v for k, v in r["cells"].items()},
                             **{f"budget_{a}": r["budget_gain"][a] for a in ARMS},
                             "interaction": c["mean"], "ci_low": c["ci95"][0],
                             "ci_high": c["ci95"][1], "n_sequences": c["n_sequences"]})
    out = ROOT / "data/p2_90_heldout.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row['comparison'] in ('mined_minus_bilinear', 'pool_minus_bilinear', 'fullpool_minus_bilinear', 'pool_minus_mined'):
            print(f"{row['scale']:>4} {row['metric']:<2} {row['comparison']:<26} "
                  f"2B=({row['cell_bilinear_2B']:.4f},{row['cell_mined_2B']:.4f},{row['cell_pool_2B']:.4f},{row['cell_fullpool_2B']:.4f}) "
                  f"5.9B=({row['cell_bilinear_5.9B']:.4f},{row['cell_mined_5.9B']:.4f},{row['cell_pool_5.9B']:.4f},{row['cell_fullpool_5.9B']:.4f}) "
                  f"inter={row['interaction']:+.4f} [{row['ci_low']:+.4f},{row['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
