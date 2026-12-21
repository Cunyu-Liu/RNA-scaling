#!/usr/bin/env python3
"""Analyze P2.91 ArchiveII external family-annotated confirmation results."""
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


def boot(values, seed=9101, draws=2000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "n": int(len(values))}


def cluster_boot(values, clusters, seed=9102, draws=2000):
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    families = sorted(set(clusters))
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        chosen = rng.choice(families, size=len(families), replace=True)
        vals = np.concatenate([values[clusters == f] for f in chosen])
        means.append(vals.mean())
    return {"mean": float(values.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "n_clusters": len(families), "clusters": families}


def main():
    root = ROOT / "results/P2_91_external_family"
    panel = json.loads((root / "panel_records.json").read_text())
    families = [rec["family"] for rec in panel]
    meta = json.loads((root / "panel_meta.json").read_text())
    report = {"protocol": "P2.91 frozen confirmation on external ArchiveII family-annotated panel (336 RNAs)",
              "panel": meta, "scales": {}}
    rows, family_rows = [], []
    for scale in SCALES:
        frame = pd.read_csv(root / "results" / f"per_sequence_{scale}.csv")
        if len(frame) != 8064 or frame.duplicated(["arm", "budget", "seed", "index"]).any():
            raise ValueError(f"{scale}: expected 8064 unique rows")
        if set(frame.arm) != set(ARMS) or set(frame.budget) != set(BUDGETS) or set(frame.seed) != set(SEEDS):
            raise ValueError(f"{scale}: unexpected levels")
        if not frame.AP.dropna().between(0, 1).all():
            raise ValueError(f"{scale}: AP outside [0,1]")
        frame["family"] = [families[i] for i in frame["index"]]
        report["scales"][scale] = {"per_sequence_sha256": sha(root / "results" / f"per_sequence_{scale}.csv")}
        for metric in ("AP", "f1"):
            wide = frame.pivot_table(index=["index", "seed"], columns=["arm", "budget"], values=metric, aggfunc="first")
            wide = wide.dropna().groupby(level="index").mean()
            cells = {f"{a}_{b}": float(wide[(a, b)].mean()) for a in ARMS for b in BUDGETS}
            bg = {a: float((wide[(a, "5.9B")] - wide[(a, "2B")]).mean()) for a in ARMS}
            comparisons = {}
            for improved, base in COMPARISONS:
                inter = (wide[(improved, "5.9B")] - wide[(base, "5.9B")]) - (wide[(improved, "2B")] - wide[(base, "2B")])
                rb = boot(inter.to_numpy())
                cb = cluster_boot(inter.to_numpy(), families)
                comparisons[f"{improved}_minus_{base}"] = {"rna_bootstrap": rb, "family_cluster_bootstrap": cb}
                rows.append({"scale": scale, "metric": "F1" if metric == "f1" else "AP",
                             "comparison": f"{improved}_minus_{base}",
                             **{f"cell_{k}": v for k, v in cells.items()},
                             **{f"budget_{a}": bg[a] for a in ARMS},
                             "interaction": rb["mean"], "ci_low": rb["ci95"][0], "ci_high": rb["ci95"][1],
                             "family_ci_low": cb["ci95"][0], "family_ci_high": cb["ci95"][1],
                             "n_rna": rb["n"], "n_families": cb["n_clusters"]})
            # Per-family point estimates for the interactions.
            for improved, base in COMPARISONS:
                inter = (wide[(improved, "5.9B")] - wide[(base, "5.9B")]) - (wide[(improved, "2B")] - wide[(base, "2B")])
                for family in sorted(set(families)):
                    mask = np.array([f == family for f in families])
                    family_rows.append({"scale": scale, "metric": "F1" if metric == "f1" else "AP",
                                        "comparison": f"{improved}_minus_{base}", "family": family,
                                        "n_rna": int(mask.sum()), "interaction": float(inter.to_numpy()[mask].mean()),
                                        "cell_mean": float(wide.mean(axis=1).to_numpy()[mask].mean())})
            report["scales"][scale][metric] = {"cells": cells, "budget_gain": bg, "comparisons": comparisons}
    out = ROOT / "data/p2_91_external_family.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / "data/p2_91_by_family.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(family_rows[0]))
        writer.writeheader()
        writer.writerows(family_rows)
    for row in rows:
        if row["metric"] == "AP" and row["comparison"] in ("mined_minus_bilinear", "pool_minus_bilinear",
                                                           "fullpool_minus_bilinear", "pool_minus_mined"):
            print(f"{row['scale']:>4} AP {row['comparison']:<26} inter={row['interaction']:+.4f} "
                  f"RNA[{row['ci_low']:+.4f},{row['ci_high']:+.4f}] "
                  f"FAM[{row['family_ci_low']:+.4f},{row['family_ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
