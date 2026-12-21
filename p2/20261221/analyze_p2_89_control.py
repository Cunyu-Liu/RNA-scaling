#!/usr/bin/env python3
"""Verify P2.89 random-encoder control summaries from per-sequence rows."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCALES = ("30M", "100M", "300M", "650M")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = ROOT / "results/P2_89_random_encoder"
    metrics, hashes = {}, {}
    for scale in SCALES:
        d = root / scale
        frame = pd.read_csv(d / "per_sequence.csv")
        if len(frame) != 900 or frame.duplicated(["arm", "seed", "index"]).any():
            raise ValueError(f"{scale}: expected 900 unique rows")
        summary = json.loads((d / "summary.json").read_text())
        metrics[scale] = {}
        for arm in ("mined", "pool"):
            sub = frame[frame.arm == f"random_{arm}"]
            vals = {m: float(np.nanmean([v for v in sub[m] if pd.notna(v)]))
                    for m in ("AP", "f1", "precision", "recall")}
            for m, v in vals.items():
                if abs(v - summary["absolute"][f"random_{arm}"][m]) > 1e-12:
                    raise ValueError(f"{scale} {arm} {m}: mismatch")
            metrics[scale][arm] = vals
        hashes[scale] = {f: sha(d / f) for f in ("summary.json", "per_sequence.csv",
                                                  "freeze_manifest.json", "training_log.csv")}
    report = {"protocol": "P2.89 independent random-encoder control verification",
              "metrics": metrics, "hashes": hashes,
              "script_sha256": sha(ROOT / "scripts/p2_89_random_encoder_control.py")}
    out = ROOT / "data/p2_89_random_encoder.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    with out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scale", "arm", "AP", "f1", "precision", "recall"])
        writer.writeheader()
        for scale in SCALES:
            for arm in ("mined", "pool"):
                writer.writerow({"scale": scale, "arm": arm, **metrics[scale][arm]})
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
