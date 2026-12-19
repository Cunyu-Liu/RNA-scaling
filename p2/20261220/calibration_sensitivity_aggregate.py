#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "results_protocol_audit/calibration_sensitivity"
OUT = DATA / "calibration_sensitivity_summary.json"
SEEDS = (2701, 2702, 2703)


def main():
    rows = {s: json.loads((DATA / f"calibration_sensitivity_seed{s}.json").read_text()) for s in SEEDS}
    aggregate = {}
    for arm in ("baseline_frozen_val25", "K10+GC_val25", "K20+GC_val25", "K20+GC_full_val"):
        vals = [rows[s]["test150"][arm]["f1"] for s in SEEDS]
        aggregate[arm] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "per_seed": vals,
        }
    paired = [rows[s]["paired_full_val_minus_val25_K20"] for s in SEEDS]
    delta_means = [x["mean"] for x in paired]
    report = {
        "seeds": rows,
        "aggregate": aggregate,
        "paired_full_val_minus_val25_K20": {
            "mean_of_seed_means": float(np.mean(delta_means)),
            "sd_of_seed_means": float(np.std(delta_means, ddof=1)),
            "per_seed": paired,
        },
        "pass": all(rows[s]["stored_calibration_val_sub"] == 25 for s in SEEDS),
        "scope": "RiNALMo-giga test150; stored val[:25] calibration versus full 100-sequence validation calibration for K20+GC.",
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"pass": report["pass"], "aggregate": aggregate, "paired": report["paired_full_val_minus_val25_K20"]}, indent=2))


if __name__ == "__main__":
    main()
