#!/usr/bin/env python3
"""Verify P2.88 composition-distance control summary from per-sequence rows."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = ROOT / "results/P2_88_composition_control"
    frame = pd.read_csv(root / "per_sequence.csv")
    if len(frame) != 900 or frame.duplicated(["arm", "seed", "index"]).any():
        raise ValueError("expected 900 unique control rows")
    summary = json.loads((root / "summary.json").read_text())
    metrics = {}
    for arm in ("mined", "fullpool"):
        sub = frame[frame.arm == arm]
        metrics[arm] = {m: float(np.nanmean([v for v in sub[m] if pd.notna(v)]))
                        for m in ("AP", "f1", "precision", "recall")}
        for m, v in metrics[arm].items():
            if abs(v - summary["absolute"][f"{arm}_composition"][m]) > 1e-12:
                raise ValueError(f"{arm} {m}: mismatch")
    report = {"protocol": "P2.88 independent composition-distance control verification",
              "metrics": metrics,
              "hashes": {f: sha(root / f) for f in ("summary.json", "per_sequence.csv",
                                                     "freeze_manifest.json", "training_log.csv")}}
    out = ROOT / "data/p2_88_composition.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", "AP", "f1", "precision", "recall"])
        writer.writeheader()
        for arm in ("mined", "fullpool"):
            writer.writerow({"arm": arm, **metrics[arm]})
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
