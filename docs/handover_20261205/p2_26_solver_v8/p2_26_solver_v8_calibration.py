from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from p2_25_solver_candidate_recall import (
    BASE,
    OUT as P25_OUT,
    V7_DIR,
    WEIGHTS,
    JointMLP,
    bootstrap_ci,
    candidate_pool,
    collect_hidden,
    load_records,
    nussinov,
    normalize_pairs,
    prf,
    score_all,
)


OUT = BASE / "results" / "P2_26_solver_v8"
LENGTH_EDGES = [80, 160]
DISTANCE_EDGES = [11, 31]
TEMPERATURES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
THRESHOLDS = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
MIN_LENGTH_BIN_SEQS = 20
MIN_DISTANCE_BIN_PAIRS = 200


def length_bin(n: int) -> int:
    return int(n >= LENGTH_EDGES[0]) + int(n >= LENGTH_EDGES[1])


def distance_bin(d: int) -> int:
    return int(d >= DISTANCE_EDGES[0]) + int(d >= DISTANCE_EDGES[1])


def bonus_matrix(ids: list[int]) -> np.ndarray:
    from p2_25_solver_candidate_recall import COMP

    n = len(ids)
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 4, n):
            if ids[j] in COMP.get(ids[i], set()):
                out[i, j] = 0.5
    return out


def decision_matrix(raw: np.ndarray, bonus: np.ndarray, ids: list[int], pool: set[tuple[int, int]] | None, temperature: float, length_thresholds: list[float], distance_offsets: list[float]) -> np.ndarray:
    n = len(ids)
    out = np.full((n, n), -1e9, dtype=np.float32)
    lb = length_bin(n)
    for i in range(n):
        for j in range(i + 4, n):
            if pool is not None and (i, j) not in pool:
                continue
            db = distance_bin(j - i)
            out[i, j] = raw[i, j] / temperature + bonus[i, j] - length_thresholds[lb] - distance_offsets[db]
    return out


def evaluate(scores: list[np.ndarray], bonuses: list[np.ndarray], records: list[dict], pools: list[set[tuple[int, int]] | None], temperature: float, length_thresholds: list[float], distance_offsets: list[float]) -> dict:
    f1s, precs, recs = [], [], []
    for raw, bonus, rec, pool in zip(scores, bonuses, records, pools):
        pred = normalize_pairs(nussinov(decision_matrix(raw, bonus, rec["ids"], pool, temperature, length_thresholds, distance_offsets)))
        f1, precision, recall = prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(precision); recs.append(recall)
    return {
        "f1": float(np.mean(f1s)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "per_sequence": {"f1": f1s, "precision": precs, "recall": recs},
    }


def key(metrics: dict) -> tuple[float, float]:
    return metrics["f1"], metrics["precision"]


def evaluate_v7(scores: list[np.ndarray], bonuses: list[np.ndarray], records: list[dict], threshold: float) -> dict:
    f1s, precs, recs = [], [], []
    for raw, bonus, rec in zip(scores, bonuses, records):
        masked = np.where(raw + bonus > threshold, raw + bonus, -1e9)
        pred = normalize_pairs(nussinov(masked))
        f1, precision, recall = prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(precision); recs.append(recall)
    return {
        "f1": float(np.mean(f1s)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "per_sequence": {"f1": f1s, "precision": precs, "recall": recs},
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, test = load_records()
    rng = random.Random(17)
    train_sample = rng.sample(train, min(1000, len(train)))
    rng.shuffle(train_sample)
    val = train_sample[-100:]
    test150 = test[:150]

    model, checkpoint = __import__("rna_sc.probe", fromlist=["load_encoder"]).load_encoder(str(WEIGHTS))
    model = model.to("cuda:0").half().eval()
    n_layers = int(checkpoint["cfg"]["arch"]["n_layers"])
    layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3, n_layers - 1]
    hidden_val = collect_hidden(model, val, layers, "cuda:0")
    hidden_test = collect_hidden(model, test150, layers, "cuda:0")
    hidden_dim = hidden_val[0].shape[1]
    del model
    torch.cuda.empty_cache()

    net = JointMLP(hidden_dim).to("cuda:0")
    net.load_state_dict(torch.load(V7_DIR / "jointmlp_best.pt", map_location="cuda:0"))
    net.eval()
    v7 = json.loads((V7_DIR / "solver_v7.json").read_text())

    raw_val, raw_test, bonus_val, bonus_test, pool_val, pool_test = [], [], [], [], [], []
    for hidden, records, raws, bonuses, pools in [
        (hidden_val, val, raw_val, bonus_val, pool_val),
        (hidden_test, test150, raw_test, bonus_test, pool_test),
    ]:
        for h, rec in zip(hidden, records):
            h_t = torch.tensor(h, device="cuda:0")
            raw = score_all(net, h_t, rec["ids"], 0.0)
            bonus = bonus_matrix(rec["ids"])
            pool = candidate_pool(raw + bonus, 10)
            raws.append(raw); bonuses.append(bonus); pools.append(pool)

    length_counts = [sum(length_bin(len(r["ids"])) == b for r in val) for b in range(3)]
    distance_counts = [0, 0, 0]
    for raw, bonus, rec, pool in zip(raw_val, bonus_val, val, pool_val):
        for i, j in pool:
            distance_counts[distance_bin(j - i)] += 1

    curve = []
    best = None
    for temperature in TEMPERATURES:
        for threshold in THRESHOLDS:
            params = {"temperature": temperature, "length_thresholds": [threshold] * 3, "distance_offsets": [0.0] * 3}
            metrics = evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": "global", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if best is None or key(metrics) > key(best["metrics"]):
                best = {"params": params, "metrics": metrics}

    for b in range(3):
        if length_counts[b] < MIN_LENGTH_BIN_SEQS:
            continue
        base = list(best["params"]["length_thresholds"])
        local_best = best
        for threshold in THRESHOLDS:
            candidate = list(base); candidate[b] = threshold
            params = {"temperature": best["params"]["temperature"], "length_thresholds": candidate, "distance_offsets": list(best["params"]["distance_offsets"])}
            metrics = evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": f"length_{b}", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if key(metrics) > key(local_best["metrics"]):
                local_best = {"params": params, "metrics": metrics}
        best = local_best

    for b in range(3):
        if distance_counts[b] < MIN_DISTANCE_BIN_PAIRS:
            continue
        base = list(best["params"]["distance_offsets"])
        local_best = best
        for offset in THRESHOLDS:
            candidate = list(base); candidate[b] = offset
            params = {"temperature": best["params"]["temperature"], "length_thresholds": list(best["params"]["length_thresholds"]), "distance_offsets": candidate}
            metrics = evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": f"distance_{b}", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if key(metrics) > key(local_best["metrics"]):
                local_best = {"params": params, "metrics": metrics}
        best = local_best

    params = best["params"]
    test_k10 = evaluate(raw_test, bonus_test, test150, pool_test, **params)
    test_all = evaluate(raw_test, bonus_test, test150, [None] * len(test150), **params)
    baseline_val = evaluate_v7(raw_val, bonus_val, val, float(v7["thrB"]))
    baseline_test = evaluate_v7(raw_test, bonus_test, test150, float(v7["thrB"]))

    def report(metrics: dict) -> dict:
        return {
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_ci95": bootstrap_ci(metrics["per_sequence"]["f1"], 2601, 2000),
            "precision_ci95": bootstrap_ci(metrics["per_sequence"]["precision"], 2602, 2000),
            "recall_ci95": bootstrap_ci(metrics["per_sequence"]["recall"], 2603, 2000),
        }

    output = {
        "protocol": "P2.26; same v7 validation/test split; top-10 primary, all-candidate sensitivity; calibration on validation only",
        "selected_params": params,
        "validation": {
            "length_bin_counts": length_counts,
            "distance_bin_pair_counts": distance_counts,
            "length_fallback_global": [count < MIN_LENGTH_BIN_SEQS for count in length_counts],
            "distance_fallback_global": [count < MIN_DISTANCE_BIN_PAIRS for count in distance_counts],
            "selected_metrics": report(best["metrics"]),
            "v7_armB_validation": report(baseline_val),
            "coordinate_descent": curve,
        },
        "test150": {
            "v8_k10": report(test_k10),
            "v8_all_candidates": report(test_all),
            "v7_armB_reproduced": report(baseline_test),
            "v7_reference_f1": v7["armB_joint_softcomp_test150"]["f1"],
            "delta_vs_v7_k10": test_k10["f1"] - baseline_test["f1"],
        },
        "created_unix": time.time(),
    }
    (OUT / "solver_v8_calibration.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
