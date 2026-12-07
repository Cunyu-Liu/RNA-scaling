from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from p2_24_solver_v7_joint_converged import (
    BASE,
    DEV,
    OUT as V7_OUT,
    JointMLP,
    GPUGuard,
    collect,
    load,
    pair_feats,
    score_all,
)
from p2_25_solver_candidate_recall import (
    bootstrap_ci,
    candidate_pool,
    normalize_pairs,
    nussinov,
    prf,
)
from p2_26_solver_v8_calibration import (
    DISTANCE_EDGES,
    LENGTH_EDGES,
    MIN_DISTANCE_BIN_PAIRS,
    MIN_LENGTH_BIN_SEQS,
    TEMPERATURES,
    THRESHOLDS,
    bonus_matrix,
    decision_matrix,
    distance_bin,
    evaluate,
    key,
    length_bin,
)
from rna_sc.probe import load_encoder


OUT = BASE / "results" / "P2_27_solver_v9"
CACHE = OUT / "hidden_cache"
K = 10
SEED = 2701
MAX_EPOCHS = 60
PATIENCE = 6


def record_signature(rec: dict) -> str:
    payload = json.dumps({"ids": rec["ids"], "pairs": rec["pairs"]}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def cache_manifest(layers: list[int], splits: dict[str, list[dict]]) -> dict:
    return {
        "layers": layers,
        "model": "RNA-Sc-650M_s17",
        "splits": {
            name: [record_signature(rec) for rec in records]
            for name, records in splits.items()
        },
    }


def load_or_extract_hidden(model, records: dict[str, list[dict]], layers: list[int]) -> dict[str, list[np.ndarray]]:
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest_path = CACHE / "manifest.json"
    expected = cache_manifest(layers, records)
    cache_valid = manifest_path.exists()
    if cache_valid:
        actual = json.loads(manifest_path.read_text())
        if actual != expected:
            raise RuntimeError("hidden cache manifest mismatch; refusing stale features")
    else:
        for stale in CACHE.glob("*.npy"):
            stale.unlink()
    result = {}
    for split, recs in records.items():
        arrays = []
        for idx, rec in enumerate(recs):
            path = CACHE / f"{split}_{idx:04d}.npy"
            if cache_valid and path.exists():
                arrays.append(np.load(path))
            else:
                arrays.append(collect(model, [rec], layers)[0])
                tmp = path.with_suffix(".npy.tmp")
                with tmp.open("wb") as handle:
                    np.save(handle, arrays[-1])
                tmp.replace(path)
        result[split] = arrays
    if not cache_valid:
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(expected, indent=1))
        tmp_manifest.replace(manifest_path)
    return result


def make_candidate_pools(net: JointMLP, hidden: dict[str, list[np.ndarray]], records: dict[str, list[dict]]) -> dict[str, list[set[tuple[int, int]]]]:
    pools = {}
    net.eval()
    with torch.no_grad():
        for split, recs in records.items():
            split_pools = []
            for h, rec in zip(hidden[split], recs):
                scores = score_all(net, torch.tensor(h, device=DEV), rec["ids"], 0.5)
                split_pools.append(candidate_pool(scores, K))
            pools[split] = split_pools
    return pools


def pool_recall(records: list[dict], pools: list[set[tuple[int, int]]]) -> float:
    total = hit = 0
    for rec, pool in zip(records, pools):
        true = set(rec["pairs"])
        total += len(true)
        hit += len(true & pool)
    return hit / total if total else 0.0


def sequence_loss(net: JointMLP, hidden: np.ndarray, rec: dict, pool: set[tuple[int, int]], objective: str) -> torch.Tensor | None:
    pairs = sorted(pool)
    if not pairs:
        return None
    true = set(rec["pairs"])
    labels = [1.0 if pair in true else 0.0 for pair in pairs]
    if not any(labels):
        return None
    h = torch.tensor(hidden, device=DEV)
    features = pair_feats(h, rec["ids"], pairs)
    logits = net(features).squeeze(-1)
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"non-finite logits for {objective}")
    if objective == "pointwise":
        target = torch.tensor(labels, device=DEV)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
    elif objective == "listwise":
        target = torch.tensor(labels, device=DEV)
        target = target / target.sum()
        loss = -(torch.log_softmax(logits, dim=0) * target).sum()
    else:
        raise ValueError(objective)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite loss for {objective}")
    return loss


def train_arm(
    hidden: list[np.ndarray],
    records: list[dict],
    pools: list[set[tuple[int, int]]],
    objective: str,
    hidden_dim: int,
    hidden_val: list[np.ndarray],
    records_val: list[dict],
    pools_val: list[set[tuple[int, int]]],
) -> tuple[JointMLP, dict]:
    torch.manual_seed(SEED)
    net = JointMLP(hidden_dim).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    rng = random.Random(SEED)
    curve = []
    best_loss = float("inf")
    best_epoch = -1
    best_state = None
    for epoch in range(MAX_EPOCHS):
        order = list(range(len(records)))
        rng.shuffle(order)
        total = 0.0
        count = 0
        net.train()
        for idx in order:
            loss = sequence_loss(net, hidden[idx], records[idx], pools[idx], objective)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for h, rec, pool in zip(hidden_val, records_val, pools_val):
                loss = sequence_loss(net, h, rec, pool, objective)
                if loss is None:
                    continue
                val_total += float(loss)
                val_count += 1
        val_loss = val_total / max(1, val_count)
        train_loss = total / max(1, count)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite epoch loss for {objective} at epoch {epoch}")
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"v9 {objective} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {name: value.detach().clone() for name, value in net.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no valid checkpoint for {objective}")
    net.load_state_dict(best_state)
    net.eval()
    return net, {"objective": objective, "best_epoch": best_epoch, "best_val_loss": best_loss, "curve": curve}


def calibrate(raw_val: list[np.ndarray], bonus_val: list[np.ndarray], val: list[dict], pool_val: list[set[tuple[int, int]]]) -> tuple[dict, dict, list[dict]]:
    length_counts = [sum(length_bin(len(rec["ids"])) == b for rec in val) for b in range(3)]
    distance_counts = [0, 0, 0]
    for rec, pool in zip(val, pool_val):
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
        local_best = best
        for threshold in THRESHOLDS:
            candidate = list(best["params"]["length_thresholds"])
            candidate[b] = threshold
            params = {"temperature": best["params"]["temperature"], "length_thresholds": candidate, "distance_offsets": list(best["params"]["distance_offsets"])}
            metrics = evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": f"length_{b}", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if key(metrics) > key(local_best["metrics"]):
                local_best = {"params": params, "metrics": metrics}
        best = local_best
    for b in range(3):
        if distance_counts[b] < MIN_DISTANCE_BIN_PAIRS:
            continue
        local_best = best
        for offset in THRESHOLDS:
            candidate = list(best["params"]["distance_offsets"])
            candidate[b] = offset
            params = {"temperature": best["params"]["temperature"], "length_thresholds": list(best["params"]["length_thresholds"]), "distance_offsets": candidate}
            metrics = evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": f"distance_{b}", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if key(metrics) > key(local_best["metrics"]):
                local_best = {"params": params, "metrics": metrics}
        best = local_best
    return best["params"], best["metrics"], curve


def report(metrics: dict) -> dict:
    return {
        "f1": metrics["f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_ci95": bootstrap_ci(metrics["per_sequence"]["f1"], 2701, 2000),
        "precision_ci95": bootstrap_ci(metrics["per_sequence"]["precision"], 2702, 2000),
        "recall_ci95": bootstrap_ci(metrics["per_sequence"]["recall"], 2703, 2000),
    }


def arm_scores(net: JointMLP, hidden: list[np.ndarray], records: list[dict]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    raw = []
    bonus = []
    net.eval()
    with torch.no_grad():
        for h, rec in zip(hidden, records):
            raw.append(score_all(net, torch.tensor(h, device=DEV), rec["ids"], 0.0))
            bonus.append(bonus_matrix(rec["ids"]))
    return raw, bonus


def write_predictions(path: Path, arm: str, raw: list[np.ndarray], bonus: list[np.ndarray], records: list[dict], pools: list[set[tuple[int, int]]], params: dict) -> None:
    with path.open("w") as handle:
        for idx, (scores, bonuses, rec, pool) in enumerate(zip(raw, bonus, records, pools)):
            pred = normalize_pairs(nussinov(decision_matrix(scores, bonuses, rec["ids"], pool, **params)))
            f1, precision, recall = prf(pred, set(rec["pairs"]))
            row = {
                "arm": arm,
                "index": idx,
                "n": len(rec["ids"]),
                "ids": rec["ids"],
                "true": sorted(rec["pairs"]),
                "pred": sorted(pred),
                "candidate": sorted(pool),
                "candidate_raw_scores": {f"{i},{j}": float(scores[i, j]) for i, j in sorted(pool)},
                "f1": f1,
                "precision": precision,
                "recall": recall,
            }
            handle.write(json.dumps(row) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    guard = GPUGuard(DEV)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")

    train, test = load()
    rng = random.Random(17)
    train_sample = rng.sample(train, min(1000, len(train)))
    rng.shuffle(train_sample)
    val = train_sample[-100:]
    train900 = train_sample[:-100]
    test150 = test[:150]
    records = {"train": train900, "val": val, "test": test150}

    model, checkpoint = load_encoder(str(BASE / "weights" / "RNA-Sc-650M_s17"))
    model = model.to(DEV).half().eval()
    n_layers = int(checkpoint["cfg"]["arch"]["n_layers"])
    layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3, n_layers - 1]
    hidden = load_or_extract_hidden(model, records, layers)
    hidden_dim = hidden["train"][0].shape[1]

    v7 = JointMLP(hidden_dim).to(DEV)
    v7.load_state_dict(torch.load(V7_OUT / "jointmlp_best.pt", map_location=DEV))
    pools = make_candidate_pools(v7, hidden, records)
    del v7
    del model
    torch.cuda.empty_cache()

    recalls = {name: pool_recall(recs, pools[name]) for name, recs in records.items()}
    output = {
        "protocol": "P2.27; same 900/100 split and test150 as v7/v8; frozen 650M; top-10 v7-armB candidate pools; pointwise-pool vs listwise-pool; validation-only early stop and calibration",
        "seed": SEED,
        "candidate_recall": recalls,
        "arms": {},
    }
    prediction_path = OUT / "predictions.jsonl"
    if prediction_path.exists():
        prediction_path.unlink()

    for objective, label in (("pointwise", "pointwise_pool"), ("listwise", "listwise_pool_v9")):
        net, training = train_arm(
            hidden["train"],
            train900,
            pools["train"],
            objective,
            hidden_dim,
            hidden["val"],
            val,
            pools["val"],
        )
        torch.save(net.state_dict(), OUT / f"jointmlp_{label}.pt")
        raw_val, bonus_val = arm_scores(net, hidden["val"], val)
        raw_test, bonus_test = arm_scores(net, hidden["test"], test150)
        params, val_metrics, curve = calibrate(raw_val, bonus_val, val, pools["val"])
        test_k10 = evaluate(raw_test, bonus_test, test150, pools["test"], **params)
        test_all = evaluate(raw_test, bonus_test, test150, [None] * len(test150), **params)
        write_predictions(prediction_path, label, raw_test, bonus_test, test150, pools["test"], params)
        output["arms"][label] = {
            "training": training,
            "selected_params": params,
            "validation": report(val_metrics),
            "test150_k10": report(test_k10),
            "test150_all_candidates": report(test_all),
            "coordinate_descent": curve,
        }
        del net
        torch.cuda.empty_cache()

    v8 = json.loads((BASE / "results" / "P2_26_solver_v8" / "solver_v8_calibration.json").read_text())
    v8_f1 = v8["test150"]["v8_k10"]["f1"]
    pointwise_f1 = output["arms"]["pointwise_pool"]["test150_k10"]["f1"]
    listwise_f1 = output["arms"]["listwise_pool_v9"]["test150_k10"]["f1"]
    output["v8_reference_k10_f1"] = v8_f1
    output["delta_listwise_vs_pointwise"] = listwise_f1 - pointwise_f1
    output["delta_listwise_vs_v8"] = listwise_f1 - v8_f1
    output["pass"] = bool(
        output["arms"]["listwise_pool_v9"]["validation"]["f1"] >= output["arms"]["pointwise_pool"]["validation"]["f1"]
        and listwise_f1 > pointwise_f1
        and listwise_f1 > v8_f1 + 0.01
    )
    output["created_unix"] = time.time()
    (OUT / "solver_v9_listwise.json").write_text(json.dumps(output, indent=1))
    print("P2_27_DONE", json.dumps({"pass": output["pass"], "pointwise": pointwise_f1, "listwise": listwise_f1, "v8": v8_f1}), flush=True)


if __name__ == "__main__":
    main()
