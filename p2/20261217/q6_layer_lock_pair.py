#!/usr/bin/env python3
"""Pair Q6 layer-lock arm outputs after all checkpoint probes finish."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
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


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-2b", nargs="+", required=True)
    ap.add_argument("--arm-59b", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap-draws", type=int, default=2000)
    args = ap.parse_args()
    if len(args.arm_2b) != len(args.arm_59b):
        raise ValueError("2B and 5.9B arm lists must have equal length")
    out_path = Path(args.out)
    if out_path.exists():
        raise RuntimeError(f"output exists; refusing rerun: {out_path}")

    result: dict[str, object] = {
        "protocol": {
            "primary_endpoint": "training-seed-paired 5.9B-minus-2B locked-half macro-F1",
            "bootstrap_draws": args.bootstrap_draws,
            "best_full_role": "sensitivity only",
        },
        "arms": {},
        "source_files": [],
        "source_sha256": {},
    }
    for p2, p59 in zip(args.arm_2b, args.arm_59b):
        d2, d59 = load(p2), load(p59)
        if d2["n_classes"] != d59["n_classes"]:
            raise ValueError(f"class-count mismatch: {p2} {p59}")
        if d2["tag"].replace("_2B", "") != d59["tag"].replace("_59", ""):
            raise ValueError(f"arm tag mismatch: {p2} {p59}")
        protocol_keys = (
            "n_val_pool", "n_test_pool", "n_val_subset", "n_test_subset",
            "state_collection_batch_nt", "data_seeds", "probe_seeds",
            "selection_seed", "recovered_split",
        )
        if any(d2.get(key) != d59.get(key) for key in protocol_keys):
            raise ValueError(f"protocol mismatch: {p2} {p59}")
        for path, arm in ((p2, d2), (p59, d59)):
            provenance = arm.get("provenance", {})
            if provenance.get("status") != "validated" or int(provenance.get("cpu_fallback_count") or 0) != 0:
                raise ValueError(f"invalid provenance: {path}")
            if provenance.get("split_sha256") != "bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658":
                raise ValueError(f"split provenance mismatch: {path}")
        if len(d2.get("records", [])) != 10 or len(d59.get("records", [])) != 10:
            raise ValueError(f"expected 10 records per arm, found {len(d2.get('records', []))} and {len(d59.get('records', []))}")
        r2 = {(r["data_seed"], r["probe_seed"]): r for r in d2["records"]}
        r59 = {(r["data_seed"], r["probe_seed"]): r for r in d59["records"]}
        expected = {(data_seed, probe_seed) for data_seed in d2["data_seeds"] for probe_seed in d2["probe_seeds"]}
        if len(r2) != 10 or len(r59) != 10 or set(r2) != expected or set(r59) != expected:
            raise ValueError(f"record keys must be exactly the 10 declared data/probe-seed combinations: {p2} {p59}")
        keys = sorted(expected)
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
        result["source_sha256"][p2] = sha256_file(p2)
        result["source_sha256"][p59] = sha256_file(p59)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(result, fh, indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
