#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "results_reproduction_gate/giga_summary"
OUT = HERE / "results_protocol_audit/giga_paired_ci.json"
DATASETS = (
    "archiveii",
    "testsetb",
    "rfam_temporal",
    "bprna_ts0",
    "pdb_ts1",
    "pdb_ts2",
    "pdb_ts3",
    "pdb_ts_hard",
)
SEEDS = ("2701", "2702", "2703")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bootstrap_ci(values, draws=2000, seed=20261220):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def seedmean(per_seq):
    return np.mean([np.asarray(per_seq[s], dtype=float) for s in SEEDS], axis=0)


def main():
    per_ds = {}
    inputs = {}
    macro = {}
    for ds in DATASETS:
        path = DATA / f"{ds}.json"
        d = json.loads(path.read_text())
        inputs[str(path.relative_to(HERE.parents[2]))] = sha256(path)
        n = int(d["n_records"])
        k20 = seedmean(d["solvers"]["K20+GC"]["per_sequence_f1"])
        s2 = seedmean(d["probes"]["S2_bilinear_DP"]["per_sequence_f1"])
        naive = seedmean(d["probes"]["naive_pair_MLP"]["per_sequence_f1"])
        if len(k20) != n or len(s2) != n or len(naive) != n:
            raise RuntimeError(f"length mismatch: {ds}")
        per_ds[ds] = {"n": n, "K20+GC_minus_S2": {}, "K20+GC_minus_naive": {}}
        for name, ref in (("K20+GC_minus_S2", s2), ("K20+GC_minus_naive", naive)):
            delta = k20 - ref
            per_ds[ds][name] = {
                "mean": float(delta.mean()),
                "ci95": bootstrap_ci(delta),
                "n_sequences": int(len(delta)),
                "bootstrap_draws": 2000,
                "bootstrap_seed": 20261220,
            }
    for contrast in ("K20+GC_minus_S2", "K20+GC_minus_naive"):
        vals = np.asarray([per_ds[ds][contrast]["mean"] for ds in DATASETS])
        macro[contrast] = {
            "mean": float(vals.mean()),
            "ci95_dataset_bootstrap": bootstrap_ci(vals),
            "n_datasets": len(DATASETS),
            "wins": int((vals > 0).sum()),
        }
    report = {
        "inputs": inputs,
        "per_dataset": per_ds,
        "macro": macro,
        "all_per_dataset_ci_positive": all(per_ds[ds][c]["ci95"][0] > 0 for ds in DATASETS for c in ("K20+GC_minus_S2", "K20+GC_minus_naive")),
        "pass": all(macro[c]["ci95_dataset_bootstrap"][0] > 0 and macro[c]["wins"] == len(DATASETS) for c in macro),
        "scope": "Per-sequence F1 averaged across three seeds, then paired sequence bootstrap within each dataset; macro CI uses dataset bootstrap.",
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": report["pass"], "macro": macro}, indent=2))


if __name__ == "__main__":
    main()
