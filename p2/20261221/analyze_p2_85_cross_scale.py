#!/usr/bin/env python3
"""Independently recompute and aggregate P2.84 100M and P2.85 cross-scale results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

import analyze_p2_84 as analyzer

SCALES = ("30M", "100M", "300M", "650M")
BUDGETS = ("2B", "5.9B")
ARMS = ("mined", "pool")
SEEDS = (2701, 2702, 2703)
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_scale(scale, results_root, draws):
    directory = results_root / ("P2_84_budget_readout" if scale == "100M" else f"P2_85_cross_scale/{scale}")
    frame = pd.read_csv(directory / "per_sequence.csv")
    if len(frame) != 1800 or frame.duplicated(["budget", "arm", "seed", "index"]).any():
        raise ValueError(f"{scale}: expected 1,800 unique prediction rows")
    if set(frame.budget) != set(BUDGETS) or set(frame.arm) != set(ARMS) or set(frame.seed) != set(SEEDS):
        raise ValueError(f"{scale}: unexpected factorial levels")
    if not frame.AP.dropna().between(0, 1).all():
        raise ValueError(f"{scale}: AP outside [0,1]")
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("scale", "100M") != scale:
        raise ValueError(f"{scale}: summary scale mismatch")
    freeze = json.loads((directory / "freeze_manifest.json").read_text())
    if len(freeze.get("calibration", {})) != 12:
        raise ValueError(f"{scale}: all 12 calibrations must be frozen before evaluation")
    recomputed = {}
    for metric in ("AP", "f1"):
        summary_key = "AP_interaction" if metric == "AP" else "F1_interaction"
        result = analyzer.effect(frame, metric, summary[summary_key]["n_sequences"], draws)
        if abs(result["interaction"]["mean"] - summary[summary_key]["mean"]) > 1e-12:
            raise ValueError(f"{scale} {metric}: interaction mismatch")
        if max(abs(a - b) for a, b in zip(result["interaction"]["ci95"], summary[summary_key]["ci95"])) > 1e-12:
            raise ValueError(f"{scale} {metric}: interval mismatch")
        for key, value in result["absolute"].items():
            if abs(value - summary["absolute"][key][metric]) > 1e-12:
                raise ValueError(f"{scale} {metric}: absolute mismatch for {key}")
        recomputed["F1" if metric == "f1" else metric] = result
    return {
        "directory": str(directory),
        "per_sequence_sha256": sha(directory / "per_sequence.csv"),
        "summary_sha256": sha(directory / "summary.json"),
        "freeze_sha256": sha(directory / "freeze_manifest.json"),
        "metrics": recomputed,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--output", type=Path, default=ROOT / "data/p2_85_cross_scale.json")
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    report = {"protocol": "P2.84/P2.85 independent cross-scale recomputation",
              "draws": args.draws, "development_panel_only": True, "scales": {}}
    rows = []
    for scale in SCALES:
        entry = load_scale(scale, args.results_root, args.draws)
        report["scales"][scale] = entry
        for metric in ("AP", "F1"):
            r = entry["metrics"][metric]
            rows.append({
                "scale": scale, "metric": metric,
                "2B_mined": r["absolute"]["2B_mined"], "2B_pool": r["absolute"]["2B_pool"],
                "5.9B_mined": r["absolute"]["5.9B_mined"], "5.9B_pool": r["absolute"]["5.9B_pool"],
                "budget_mined": r["budget_mined"], "budget_pool": r["budget_pool"],
                "interaction": r["interaction"]["mean"],
                "ci_low": r["interaction"]["ci95"][0], "ci_high": r["interaction"]["ci95"][1],
                "n_sequences": r["interaction"]["n_sequences"],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['scale']:>5} {row['metric']:<2} AP/F1 cells=({row['2B_mined']:.4f},{row['2B_pool']:.4f},{row['5.9B_mined']:.4f},{row['5.9B_pool']:.4f}) "
              f"interaction={row['interaction']:+.4f} [{row['ci_low']:+.4f},{row['ci_high']:+.4f}] n={row['n_sequences']}")


if __name__ == "__main__":
    main()
