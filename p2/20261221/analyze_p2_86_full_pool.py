#!/usr/bin/env python3
"""Independently verify P2.86 full-pool arm and compute cross-arm interactions."""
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
ARMS = ("mined", "pool", "fullpool")
SEEDS = (2701, 2702, 2703)
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scale_dir(root, scale):
    return root / ("P2_84_budget_readout" if scale == "100M" else f"P2_85_cross_scale/{scale}")


def wide_seed_mean(frame, metric):
    wide = frame.pivot_table(index=["index", "seed"], columns=["budget", "arm"], values=metric, aggfunc="first")
    wide = wide.dropna()
    seed_mean = wide.groupby(level="index").mean()
    return seed_mean


def bootstrap(values, seed=8601, draws=2000):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, (draws, len(values)), replace=True).mean(axis=1)
    return {"n_sequences": int(len(values)), "mean": float(values.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def load_scale(root, scale, draws):
    base = scale_dir(root, scale)
    frames = {}
    others = pd.read_csv(base / "per_sequence.csv")
    if len(others) != 1800:
        raise ValueError(f"{scale}: expected 1800 rows in base arms")
    frames["base"] = others
    full_dir = root / "P2_86_fullpool" / scale
    full = pd.read_csv(full_dir / "per_sequence.csv")
    if len(full) != 900 or full.duplicated(["budget", "arm", "seed", "index"]).any():
        raise ValueError(f"{scale}: expected 900 unique full-pool rows")
    if set(full.arm) != {"fullpool"} or set(full.budget) != set(BUDGETS) or set(full.seed) != set(SEEDS):
        raise ValueError(f"{scale}: unexpected full-pool factorial levels")
    if not full.AP.dropna().between(0, 1).all():
        raise ValueError(f"{scale}: full-pool AP outside [0,1]")
    full_summary = json.loads((full_dir / "summary.json").read_text())
    freeze = json.loads((full_dir / "freeze_manifest.json").read_text())
    if len(freeze.get("calibration", {})) != 6:
        raise ValueError(f"{scale}: expected 6 frozen full-pool calibrations")
    frames["full"] = full
    # Verify full-pool summary from per-sequence rows.
    for metric in ("AP", "f1"):
        sm = wide_seed_mean(full, metric)[("5.9B", "fullpool")] - wide_seed_mean(full, metric)[("2B", "fullpool")]
        if abs(float(sm.mean()) - full_summary[f'{"AP" if metric == "AP" else "F1"}_budget_contrast']["mean"]) > 1e-12:
            raise ValueError(f"{scale} {metric}: full-pool budget contrast mismatch")
        for budget in BUDGETS:
            absolute = float(wide_seed_mean(full, metric)[(budget, "fullpool")].mean())
            if abs(absolute - full_summary["absolute"][f"{budget}_fullpool"][metric]) > 1e-12:
                raise ValueError(f"{scale} {metric}: full-pool absolute mismatch for {budget}")
    combined = pd.concat([others, full], ignore_index=True)
    if len(combined) != 2700 or combined.duplicated(["budget", "arm", "seed", "index"]).any():
        raise ValueError(f"{scale}: expected 2,700 unique combined rows")
    out = {}
    for metric in ("AP", "f1"):
        sm = wide_seed_mean(combined, metric)
        cells = {f"{b}_{a}": float(sm[(b, a)].mean()) for b in BUDGETS for a in ARMS}
        budget_gain = {a: float((sm[("5.9B", a)] - sm[("2B", a)]).mean()) for a in ARMS}
        comparisons = {}
        for other in ("mined", "pool"):
            inter = (sm[("5.9B", "fullpool")] - sm[("5.9B", other)]) - (sm[("2B", "fullpool")] - sm[("2B", other)])
            comparisons[f"fullpool_minus_{other}"] = bootstrap(inter.to_numpy(), seed=8601, draws=draws)
        out["F1" if metric == "f1" else metric] = {"cells": cells, "budget_gain": budget_gain, "comparisons": comparisons}
    return {"paths": {"full": str(full_dir), "base": str(base)},
            "hashes": {"full_per_sequence": sha(full_dir / "per_sequence.csv"),
                       "full_summary": sha(full_dir / "summary.json"),
                       "full_freeze": sha(full_dir / "freeze_manifest.json"),
                       "full_log": sha(full_dir / "training_log.csv")},
            "metrics": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--output", type=Path, default=ROOT / "data/p2_86_full_pool.json")
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    report = {"protocol": "P2.86 independent full-pool arm verification and cross-arm interactions",
              "draws": args.draws, "development_panel_only": True, "scales": {}}
    rows = []
    for scale in SCALES:
        entry = load_scale(args.results_root, scale, args.draws)
        report["scales"][scale] = entry
        for metric in ("AP", "F1"):
            r = entry["metrics"][metric]
            for comparison, c in r["comparisons"].items():
                rows.append({"scale": scale, "metric": metric, "comparison": comparison,
                             **r["cells"], **{f"budget_{a}": r["budget_gain"][a] for a in ARMS},
                             "interaction": c["mean"], "ci_low": c["ci95"][0], "ci_high": c["ci95"][1],
                             "n_sequences": c["n_sequences"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['scale']:>4} {row['metric']:<2} {row['comparison']:<19} "
              f"2B=({row['2B_mined']:.4f},{row['2B_pool']:.4f},{row['2B_fullpool']:.4f}) "
              f"5.9B=({row['5.9B_mined']:.4f},{row['5.9B_pool']:.4f},{row['5.9B_fullpool']:.4f}) "
              f"inter={row['interaction']:+.4f} [{row['ci_low']:+.4f},{row['ci_high']:+.4f}] n={row['n_sequences']}")


if __name__ == "__main__":
    main()
