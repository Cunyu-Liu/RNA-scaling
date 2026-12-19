#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REMOTE = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(REMOTE))
sys.path.insert(0, str(REMOTE / "p2_78_20261217"))

import p2_27_solver_v9_listwise_v2 as v9
import p2_25_solver_candidate_recall as p25
import p2_26_solver_v8_calibration as p26
import p2_42_run_solver as p42
import p2_58_focal_stack as p58
import p2_78_probe_solver as p78

BASE = p25.BASE
OUT = BASE / "results/calibration_sensitivity_20261220"
HEADS = BASE / "results/P2_65_generalize/external_fast/RiNALMo-giga"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metric_tuple(m):
    return {k: float(m[k]) for k in ("f1", "precision", "recall")}


def bootstrap_ci(values, draws=2000, seed=20261220):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    device = args.device
    seed = args.seed
    OUT.mkdir(parents=True, exist_ok=True)
    print("LOAD_BPRNA", seed, flush=True)
    records, hidden, layers, weight_sha = p78.load_bpRNA("RiNALMo-giga")
    if len(records["val"]) != 100 or len(records["test"]) != 150:
        raise RuntimeError("unexpected bpRNA split sizes")
    d = hidden["train"][0].shape[1]
    ck = torch.load(HEADS / f"heads_seed{seed}.pt", map_location=device)
    teacher = p25.JointMLP(d).to(device); teacher.load_state_dict(ck["teacher"]); teacher.eval()
    head10 = p25.JointMLP(d).to(device); head10.load_state_dict(ck["head10"]); head10.eval()
    head20 = p25.JointMLP(d).to(device); head20.load_state_dict(ck["head20"]); head20.eval()
    stored = json.loads((HEADS / f"calib_seed{seed}.json").read_text())
    if int(stored["val_sub"]) != 25:
        raise RuntimeError("stored calibration is not val[:25]")

    print("MAKE_POOLS", seed, flush=True)
    pools10 = {s: p42.make_pools_k(teacher, hidden[s], records[s], device, 10) for s in ("val", "test")}
    pools20 = {s: p42.make_pools_k(teacher, hidden[s], records[s], device, 20) for s in ("val", "test")}

    print("SCORE_VAL", seed, flush=True)
    rb_val, bb_val = v9.arm_scores(teacher, hidden["val"], records["val"], device)
    r10_val, b10_val = v9.arm_scores(head10, hidden["val"], records["val"], device)
    r20_val, b20_val = v9.arm_scores(head20, hidden["val"], records["val"], device)

    print("CALIBRATE_FULL_VAL_K20", seed, flush=True)
    params20_full, _, _, _ = v9.calibrate(r20_val, b20_val, records["val"], pools20["val"])
    w20_full, _ = p58.calibrate_w(r20_val, b20_val, records["val"], pools20["val"], params20_full)

    print("SCORE_TEST", seed, flush=True)
    rb_test, bb_test = v9.arm_scores(teacher, hidden["test"], records["test"], device)
    r10_test, b10_test = v9.arm_scores(head10, hidden["test"], records["test"], device)
    r20_test, b20_test = v9.arm_scores(head20, hidden["test"], records["test"], device)

    base = p26.evaluate(rb_test, bb_test, records["test"], pools10["test"], **stored["pb"])
    k10 = p58.evaluate_gc(r10_test, b10_test, records["test"], pools10["test"], stored["w10"], **stored["params10"])
    k20_val25 = p58.evaluate_gc(r20_test, b20_test, records["test"], pools20["test"], stored["w20"], **stored["params20"])
    k20_full = p58.evaluate_gc(r20_test, b20_test, records["test"], pools20["test"], w20_full, **params20_full)

    diff = np.asarray(k20_full["per_sequence"]["f1"]) - np.asarray(k20_val25["per_sequence"]["f1"])
    result = {
        "model": "RiNALMo-giga",
        "seed": seed,
        "layers": layers,
        "encoder_sha256": weight_sha,
        "device": device,
        "n_val": len(records["val"]),
        "n_test": len(records["test"]),
        "stored_calibration_val_sub": stored["val_sub"],
        "stored_calibration": stored,
        "full_val_calibration_K20": {"params20": params20_full, "w20": w20_full},
        "test150": {
            "baseline_frozen_val25": metric_tuple(base),
            "K10+GC_val25": metric_tuple(k10),
            "K20+GC_val25": metric_tuple(k20_val25),
            "K20+GC_full_val": metric_tuple(k20_full),
        },
        "paired_full_val_minus_val25_K20": {
            "mean": float(diff.mean()),
            "ci95": bootstrap_ci(diff),
            "n_sequences": int(len(diff)),
            "bootstrap_draws": 2000,
            "bootstrap_seed": 20261220,
        },
        "heads_sha256": sha256(HEADS / f"heads_seed{seed}.pt"),
        "stored_calibration_sha256": sha256(HEADS / f"calib_seed{seed}.json"),
    }
    path = OUT / f"calibration_sensitivity_seed{seed}.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("CALIB_SENS_DONE", seed, result["paired_full_val_minus_val25_K20"], flush=True)


if __name__ == "__main__":
    main()
