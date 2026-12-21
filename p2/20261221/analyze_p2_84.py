#!/usr/bin/env python3
"""Independently recompute P2.84 effects from per-sequence predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = ("2B", "5.9B")
ARMS = ("mined", "pool")
SEEDS = (2701, 2702, 2703)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def effect(frame, metric, expected_rna, draws=2000):
    wide = frame.pivot_table(index=["index", "seed"], columns=["budget", "arm"], values=metric, aggfunc="first")
    wide = wide.dropna()
    if len(wide) != expected_rna * 3:
        raise ValueError(f"{metric}: expected {expected_rna * 3} RNA-seed rows, got {len(wide)}")
    seed_mean = wide.groupby(level="index").mean()
    long_pool = seed_mean[("5.9B", "pool")] - seed_mean[("2B", "pool")]
    long_mined = seed_mean[("5.9B", "mined")] - seed_mean[("2B", "mined")]
    interaction = (seed_mean[("5.9B", "pool")] - seed_mean[("5.9B", "mined")]) - (seed_mean[("2B", "pool")] - seed_mean[("2B", "mined")])
    values = interaction.to_numpy()
    if len(values) != expected_rna:
        raise ValueError(f"{metric}: expected {expected_rna} RNA rows, got {len(values)}")
    rng = np.random.default_rng(8401)
    boot = rng.choice(values, (draws, len(values)), replace=True).mean(axis=1)
    absolute = {f"{b}_{a}": float(seed_mean[(b, a)].mean()) for b in BUDGETS for a in ARMS}
    return {"absolute": absolute, "interaction": {"mean": float(values.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(), "n_sequences": len(values)},
            "budget_pool": float(long_pool.mean()), "budget_mined": float(long_mined.mean()),
            "per_sequence": [{"index": int(i), "interaction": float(v),
                              "budget_pool": float(long_pool.loc[i]), "budget_mined": float(long_mined.loc[i])}
                             for i, v in interaction.items()]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/p2_84_summary.json")
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    root = args.results
    frame = pd.read_csv(root / "per_sequence.csv")
    if len(frame) != 1800 or frame.duplicated(["budget", "arm", "seed", "index"]).any():
        raise ValueError("expected 1,800 unique prediction rows")
    if set(frame.budget) != set(BUDGETS) or set(frame.arm) != set(ARMS) or set(frame.seed) != set(SEEDS):
        raise ValueError("unexpected factorial levels")
    if not frame.AP.dropna().between(0, 1).all():
        raise ValueError("AP outside [0,1]")
    summary = json.loads((root / "summary.json").read_text())
    freeze = json.loads((root / "freeze_manifest.json").read_text())
    if len(freeze.get("calibration", {})) != 12:
        raise ValueError("all 12 calibrations must be frozen before evaluation")
    recomputed = {metric: effect(frame, metric, summary[{"AP": "AP_interaction", "f1": "F1_interaction"}[metric]]["n_sequences"], args.draws)
                  for metric in ("AP", "f1")}
    for metric in recomputed:
        summary_key = {"AP": "AP_interaction", "f1": "F1_interaction"}[metric]
        np.testing.assert_allclose(recomputed[metric]["interaction"]["mean"], summary[summary_key]["mean"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(recomputed[metric]["interaction"]["ci95"], summary[summary_key]["ci95"], rtol=0, atol=1e-12)
        for key, value in recomputed[metric]["absolute"].items():
            np.testing.assert_allclose(value, summary["absolute"][key][metric], rtol=0, atol=1e-12)
    report = {"protocol": "P2.84 independent recomputation", "source_summary_sha256": sha(root / "summary.json"),
              "per_sequence_sha256": sha(root / "per_sequence.csv"), "freeze_sha256": sha(root / "freeze_manifest.json"),
              "draws": args.draws,
              "metrics": {"AP": recomputed["AP"], "F1": recomputed["f1"]},
              "limitations": summary["limitations"], "development_panel_only": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    rows = []
    for metric, result in recomputed.items():
        rows.append({"metric": "F1" if metric == "f1" else metric, **result["absolute"], "interaction": result["interaction"]["mean"],
                     "ci_low": result["interaction"]["ci95"][0], "ci_high": result["interaction"]["ci95"][1],
                     "budget_pool": result["budget_pool"], "budget_mined": result["budget_mined"]})
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"AP": recomputed["AP"]["interaction"], "F1": recomputed["f1"]["interaction"]}, indent=1))


if __name__ == "__main__":
    main()
