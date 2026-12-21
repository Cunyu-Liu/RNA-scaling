#!/usr/bin/env python3
"""Independently verify P2.87 bilinear baseline and compute baseline interactions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCALES = ("30M", "100M", "300M", "650M")
BUDGETS = ("2B", "5.9B")
ARMS = ("bilinear", "mined", "pool", "fullpool")
IMPROVED = ("mined", "pool", "fullpool")
SEEDS = (2701, 2702, 2703)
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scale_dir(root, scale):
    return root / ("P2_84_budget_readout" if scale == "100M" else f"P2_85_cross_scale/{scale}")


def wide_seed_mean(frame, metric):
    wide = frame.pivot_table(index=["index", "seed"], columns=["budget", "arm"], values=metric, aggfunc="first")
    return wide.dropna().groupby(level="index").mean()


def bootstrap(values, seed=8701, draws=2000):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, (draws, len(values)), replace=True).mean(axis=1)
    return {"n_sequences": int(len(values)), "mean": float(values.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def load_scale(root, scale, draws):
    base = scale_dir(root, scale)
    b_dir = root / "P2_87_bilinear" / scale
    f_dir = root / "P2_86_fullpool" / scale
    frames = [pd.read_csv(base / "per_sequence.csv"), pd.read_csv(f_dir / "per_sequence.csv"), pd.read_csv(b_dir / "per_sequence.csv")]
    if len(frames[0]) != 1800 or len(frames[1]) != 900 or len(frames[2]) != 900:
        raise ValueError(f"{scale}: unexpected per-sequence row counts")
    bil = frames[2]
    if set(bil.arm) != {"bilinear"} or set(bil.budget) != set(BUDGETS) or set(bil.seed) != set(SEEDS):
        raise ValueError(f"{scale}: unexpected bilinear factorial levels")
    if not bil.AP.dropna().between(0, 1).all():
        raise ValueError(f"{scale}: bilinear AP outside [0,1]")
    summary = json.loads((b_dir / "summary.json").read_text())
    freeze = json.loads((b_dir / "freeze_manifest.json").read_text())
    if len(freeze.get("calibration", {})) != 6:
        raise ValueError(f"{scale}: expected 6 frozen bilinear calibrations")
    for metric in ("AP", "f1"):
        key = "AP_budget_contrast" if metric == "AP" else "F1_budget_contrast"
        sm = wide_seed_mean(bil, metric)
        diff = sm[("5.9B", "bilinear")] - sm[("2B", "bilinear")]
        if abs(float(diff.mean()) - summary[key]["mean"]) > 1e-12:
            raise ValueError(f"{scale} {metric}: bilinear budget contrast mismatch")
        for budget in BUDGETS:
            absolute = float(sm[(budget, "bilinear")].mean())
            if abs(absolute - summary["absolute"][f"{budget}_bilinear"][metric]) > 1e-12:
                raise ValueError(f"{scale} {metric}: bilinear absolute mismatch")
    combined = pd.concat(frames, ignore_index=True)
    if len(combined) != 3600 or combined.duplicated(["budget", "arm", "seed", "index"]).any():
        raise ValueError(f"{scale}: expected 3,600 unique combined rows")
    out = {}
    for metric in ("AP", "f1"):
        sm = wide_seed_mean(combined, metric)
        cells = {f"{b}_{a}": float(sm[(b, a)].mean()) for b in BUDGETS for a in ARMS}
        budget_gain = {a: float((sm[("5.9B", a)] - sm[("2B", a)]).mean()) for a in ARMS}
        comparisons = {}
        for arm in IMPROVED:
            inter = (sm[("5.9B", arm)] - sm[("5.9B", "bilinear")]) - (sm[("2B", arm)] - sm[("2B", "bilinear")])
            comparisons[f"{arm}_minus_bilinear"] = bootstrap(inter.to_numpy(), seed=8701, draws=draws)
        out["F1" if metric == "f1" else metric] = {"cells": cells, "budget_gain": budget_gain,
                                                   "comparisons": comparisons}
    return {"paths": {"bilinear": str(b_dir)},
            "hashes": {"per_sequence": sha(b_dir / "per_sequence.csv"),
                       "summary": sha(b_dir / "summary.json"),
                       "freeze": sha(b_dir / "freeze_manifest.json"),
                       "log": sha(b_dir / "training_log.csv")},
            "metrics": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--output", type=Path, default=ROOT / "data/p2_87_baseline.json")
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    report = {"protocol": "P2.87 independent bilinear baseline verification and baseline interactions",
              "draws": args.draws, "development_panel_only": True, "scales": {}}
    rows = []
    for scale in SCALES:
        entry = load_scale(args.results_root, scale, args.draws)
        report["scales"][scale] = entry
        for metric in ("AP", "F1"):
            r = entry["metrics"][metric]
            cells = r["cells"]
            for comparison, c in r["comparisons"].items():
                rows.append({"scale": scale, "metric": metric, "comparison": comparison,
                             **{f"cell_{k}": v for k, v in cells.items()},
                             **{f"budget_{a}": r["budget_gain"][a] for a in ARMS},
                             "interaction": c["mean"], "ci_low": c["ci95"][0], "ci_high": c["ci95"][1],
                             "n_sequences": c["n_sequences"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['scale']:>4} {row['metric']:<2} {row['comparison']:<20} "
              f"2B(bl/m/p/f)=({row['cell_2B_bilinear']:.4f},{row['cell_2B_mined']:.4f},{row['cell_2B_pool']:.4f},{row['cell_2B_fullpool']:.4f}) "
              f"5.9B=({row['cell_5.9B_bilinear']:.4f},{row['cell_5.9B_mined']:.4f},{row['cell_5.9B_pool']:.4f},{row['cell_5.9B_fullpool']:.4f}) "
              f"inter={row['interaction']:+.4f} [{row['ci_low']:+.4f},{row['ci_high']:+.4f}] n={row['n_sequences']}")


if __name__ == "__main__":
    main()
