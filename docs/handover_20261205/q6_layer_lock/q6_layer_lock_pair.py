#!/usr/bin/env python3
"""Pair Q6 layer-lock arm outputs after all checkpoint probes finish."""
from __future__ import annotations

import argparse
import json
import os
from statistics import mean, stdev

import numpy as np


def macro_f1_from_preds(truth: list[int], pred: list[int], n_classes: int) -> float:
    yt = np.asarray(truth, dtype=np.int64)
    yp = np.asarray(pred, dtype=np.int64)
    tp = np.bincount(yt[yt == yp], minlength=n_classes)
    true_count = np.bincount(yt, minlength=n_classes)
    pred_count = np.bincount(yp, minlength=n_classes)
    denom = true_count + pred_count
    valid = denom > 0
    return float(np.mean(2 * tp[valid] / denom[valid]))


def bootstrap_paired_effect(
    truth: list[int],
    pred_2b: list[int],
    pred_59b: list[int],
    n_classes: int,
    seed: int,
    draws: int = 2000,
) -> list[float]:
    if not (len(truth) == len(pred_2b) == len(pred_59b)):
        raise ValueError("bootstrap inputs must have equal length")
    rng = np.random.default_rng(seed)
    n = len(truth)
    effects = np.empty(draws, dtype=float)
    for b in range(draws):
        idx = rng.integers(0, n, size=n)
        t = [truth[i] for i in idx]
        p2 = [pred_2b[i] for i in idx]
        p59 = [pred_59b[i] for i in idx]
        effects[b] = macro_f1_from_preds(t, p59, n_classes) - macro_f1_from_preds(t, p2, n_classes)
    return [float(np.quantile(effects, 0.025)), float(np.quantile(effects, 0.975))]


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("empty paired values")
    m = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.0
    return {
        "n_pairs": len(values),
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "sem": round(sd / len(values) ** 0.5, 6),
        "n_positive": sum(v > 0 for v in values),
        "positive_fraction": round(sum(v > 0 for v in values) / len(values), 6),
        "per_pair": [round(v, 6) for v in values],
    }


def load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-2b", nargs="+", required=True)
    ap.add_argument("--arm-59b", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap-draws", type=int, default=2000)
    args = ap.parse_args()
    if len(args.arm_2b) != len(args.arm_59b):
        raise ValueError("2B and 5.9B arm lists must have equal length")

    result: dict[str, object] = {"arms": {}, "source_files": []}
    for p2, p59 in zip(args.arm_2b, args.arm_59b):
        d2, d59 = load(p2), load(p59)
        if d2["n_classes"] != d59["n_classes"]:
            raise ValueError(f"class-count mismatch: {p2} {p59}")
        r2 = {(r["data_seed"], r["probe_seed"]): r for r in d2["records"]}
        r59 = {(r["data_seed"], r["probe_seed"]): r for r in d59["records"]}
        keys = sorted(set(r2) & set(r59))
        if len(keys) != 10:
            raise ValueError(f"expected 10 paired records, found {len(keys)}")
        tag = d2["tag"].replace("_2B", "")
        locked = []
        best_full = []
        locked_ci = []
        best_full_ci = []
        for key in keys:
            a, b = r2[key], r59[key]
            if a["indices_sha256"] != b["indices_sha256"]:
                raise ValueError(f"selection/locked index mismatch at {key}: {p2} {p59}")
            if a["locked_true"] != b["locked_true"] or a["full_true"] != b["full_true"]:
                raise ValueError(f"truth-order mismatch at {key}: {p2} {p59}")
            locked.append(b["locked_f1_at_selection_layer"] - a["locked_f1_at_selection_layer"])
            best_full.append(b["best_full_f1"] - a["best_full_f1"])
            locked_ci.append(
                bootstrap_paired_effect(
                    a["locked_true"],
                    a["locked_pred_at_selection_layer"],
                    b["locked_pred_at_selection_layer"],
                    d2["n_classes"],
                    17000 + key[0] * 100 + key[1],
                    args.bootstrap_draws,
                )
            )
            best_full_ci.append(
                bootstrap_paired_effect(
                    a["full_true"],
                    a["full_pred_at_best_full_layer"],
                    b["full_pred_at_best_full_layer"],
                    d2["n_classes"],
                    18000 + key[0] * 100 + key[1],
                    args.bootstrap_draws,
                )
            )
        locked_summary = summarize(locked)
        best_full_summary = summarize(best_full)
        locked_summary["ci95_sequence_bootstrap_per_pair"] = locked_ci
        best_full_summary["ci95_sequence_bootstrap_per_pair"] = best_full_ci
        result["arms"][tag] = {
            "locked_layer_effect": locked_summary,
            "best_full_effect": best_full_summary,
            "selection_layers_2B": [r2[k]["selection_layer"] for k in keys],
            "selection_layers_59B": [r59[k]["selection_layer"] for k in keys],
            "paired_keys": [list(k) for k in keys],
            "indices_sha256": [r2[k]["indices_sha256"] for k in keys],
        }
        result["source_files"].extend([p2, p59])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
