from __future__ import annotations

"""P2.27 v2 — solver v9 revised: cross-fitted candidate-pool listwise training.

Fixes the protocol-audit leak of v9 v1: the train900 top-10 pools were generated
by the full v7 scorer that had itself been trained on those same 900 sequences.
Here train pools come from 3-fold cross-fitting (each held-out fold is scored by
a v7-recipe JointMLP teacher trained on the other 600 sequences for a fixed
6 epochs); val/test pools keep the frozen full v7. Both arms skip sequences
whose pool contains no true pair (counts reported). Three paired init seeds
{2701, 2702, 2703}, validation-only early stop and v8-style calibration with an
extended temperature grid {0.25..8} and boundary-hit reporting. All 6 models
are frozen into freeze_manifest.json before a single test150 evaluation per
model. Pass requires the full gate set in the prereg, including two paired
sequence-bootstrap CI lower bounds > 0.

Reuses the P2.28 hidden_cache read-only; the encoder weight sha256 is recomputed
from the checkpoint file and checked against the cache manifest and P2.28
provenance (fail-closed). No encoder model is loaded, no GPU/remote run is
launched from staging. --smoke runs the identical pipeline on tiny synthetic
data (CPU, separate output dir) and self-checks the fail-closed gates.
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path("/home/cunyuliu/rna-sc-p2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code_git"))
LOCAL_MIRROR = HERE.parents[1] / "backup_mirror" / "code_git"
if not ROOT.exists() and LOCAL_MIRROR.exists():
    sys.path.insert(0, str(LOCAL_MIRROR))
    sys.path.insert(0, str(LOCAL_MIRROR / "p2" / "20261130"))

import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_24_solver_v7_joint_converged as p24  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
from rna_sc import census as census_mod  # noqa: E402


BASE = p25.BASE
OUT = BASE / "results" / "P2_27_solver_v9_v2"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
K_POOL = 10
N_FOLDS = 3
TEACHER_EPOCHS = 6
TEACHER_BASE_SEED = 2710
SEEDS = [2701, 2702, 2703]
MAX_EPOCHS = 60
PATIENCE = 6
IMPROVE_EPS = 1e-5
LR = 1e-3
WD = 0.01
TEMPERATURES_V2 = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
ARMS = ["pointwise_pool", "listwise_pool_v9"]
METRIC_OFFSETS = {"f1": 0, "precision": 1, "recall": 2}
PAIRED_CI_SEEDS = {"listwise_minus_pointwise": 2791, "listwise_minus_v8": 2792}
MARGIN = 0.01
PR_MARGIN = 0.02
V8_ARM = "v8_calibrated_frozen"


def load_p28_hidden(cache_dir: Path, records: dict[str, list[dict]], expected_layers: list[int], weight_sha: str, model_name: str) -> tuple[dict[str, list[np.ndarray]], dict]:
    """Read-only reuse of the P2.28 avg4 cache; fail-closed on any mismatch."""
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"P2.28 hidden cache manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("protocol") != "P2.28":
        raise RuntimeError("hidden cache manifest protocol mismatch; expected P2.28")
    if manifest.get("model") != model_name:
        raise RuntimeError("hidden cache manifest model mismatch")
    if manifest.get("encoder_weight_sha256") != weight_sha:
        raise RuntimeError("hidden cache manifest encoder hash mismatch; refusing stale features")
    if manifest.get("maxnt") != p25.MAXNT:
        raise RuntimeError("hidden cache manifest MAXNT mismatch")
    if manifest.get("layers", {}).get("avg4") != expected_layers:
        raise RuntimeError("hidden cache manifest avg4 layers mismatch")
    for split, recs in records.items():
        expected = [p28.record_signature(rec) for rec in recs]
        if manifest.get("splits", {}).get(split) != expected:
            raise RuntimeError(f"hidden cache manifest split signature mismatch for {split}")
    hidden: dict[str, list[np.ndarray]] = {}
    d = None
    for split, recs in records.items():
        arrays = []
        for idx, rec in enumerate(recs):
            path = cache_dir / f"avg4_{split}_{idx:04d}.npy"
            if not path.exists():
                raise RuntimeError(f"hidden cache file missing: {path}; re-extraction forbidden")
            arr = np.load(path)
            if arr.ndim != 2 or arr.shape[0] != len(rec["ids"]):
                raise RuntimeError(f"hidden cache shape mismatch: {path}")
            if not np.isfinite(arr).all():
                raise RuntimeError(f"non-finite hidden cache: {path}")
            if d is None:
                d = arr.shape[1]
            elif arr.shape[1] != d:
                raise RuntimeError(f"hidden cache dim mismatch: {path}")
            arrays.append(arr)
        hidden[split] = arrays
    return hidden, manifest


def make_pools(net: p25.JointMLP, hidden: list[np.ndarray], recs: list[dict], device: str) -> list[set[tuple[int, int]]]:
    pools = []
    net.eval()
    with torch.no_grad():
        for h, rec in zip(hidden, recs):
            scores = p25.score_all(net, torch.tensor(h, device=device), rec["ids"], 0.5)
            pools.append(p25.candidate_pool(scores, K_POOL))
    return pools


def pool_recall(recs: list[dict], pools: list[set[tuple[int, int]]]) -> float:
    total = hit = 0
    for rec, pool in zip(recs, pools):
        true = p25.normalize_pairs(rec["pairs"])
        total += len(true)
        hit += len(true & pool)
    return hit / total if total else 0.0


def no_true_counts(recs: list[dict], pools: list[set[tuple[int, int]]]) -> int:
    return sum(1 for rec, pool in zip(recs, pools) if not (p25.normalize_pairs(rec["pairs"]) & pool))


def train_teacher(hidden_tr: list[np.ndarray], recs_tr: list[dict], d: int, device: str, seed: int, tag: str) -> tuple[p25.JointMLP, dict]:
    """v7-recipe JointMLP teacher: hard-negative BCE, fixed 6 epochs, no val access."""
    torch.manual_seed(seed)
    net = p25.JointMLP(d).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    rng = random.Random(seed)
    curve = []
    for epoch in range(TEACHER_EPOCHS):
        order = list(range(len(recs_tr)))
        rng.shuffle(order)
        net.train()
        total = 0.0
        count = 0
        for si in order:
            rec = recs_tr[si]
            pos = rec["pairs"]
            if not pos:
                continue
            negs = p24.mine_negs(rec, rng, 3)
            h = torch.tensor(hidden_tr[si], device=device)
            feats = p25.pair_features(h, rec["ids"], pos + negs)
            labels = torch.cat([torch.ones(len(pos)), torch.zeros(len(negs))]).to(device)
            logits = net(feats).squeeze(-1)
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"non-finite teacher logits for {tag}")
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite teacher loss for {tag}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        train_loss = total / max(1, count)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"non-finite teacher epoch loss for {tag} at epoch {epoch}")
        curve.append({"epoch": epoch, "train_bce": train_loss, "n_sequences": count})
        print(f"v9v2 teacher {tag} ep{epoch} train={train_loss:.5f}", flush=True)
    net.eval()
    return net, {"seed": seed, "epochs": TEACHER_EPOCHS, "n_train": len(recs_tr), "curve": curve}


def sequence_loss(net: p25.JointMLP, hidden: np.ndarray, rec: dict, pool: set[tuple[int, int]], objective: str, device: str) -> torch.Tensor | None:
    pairs = sorted(pool)
    if not pairs:
        return None
    true = p25.normalize_pairs(rec["pairs"])
    labels = [1.0 if pair in true else 0.0 for pair in pairs]
    if not any(labels):
        return None
    h = torch.tensor(hidden, device=device)
    feats = p25.pair_features(h, rec["ids"], pairs)
    logits = net(feats).squeeze(-1)
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"non-finite logits for {objective}")
    target = torch.tensor(labels, device=device)
    if objective == "pointwise":
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
    elif objective == "listwise":
        loss = -(torch.log_softmax(logits, dim=0) * (target / target.sum())).sum()
    else:
        raise ValueError(objective)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite loss for {objective}")
    return loss


def train_arm(hidden_tr: list[np.ndarray], recs_tr: list[dict], pools_tr: list[set[tuple[int, int]]], hidden_val: list[np.ndarray], recs_val: list[dict], pools_val: list[set[tuple[int, int]]], objective: str, d: int, device: str, seed: int, tag: str) -> tuple[p25.JointMLP, dict]:
    torch.manual_seed(seed)
    net = p25.JointMLP(d).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    rng = random.Random(seed)
    curve = []
    best_loss = float("inf")
    best_epoch = -1
    best_state = None
    skipped_train = no_true_counts(recs_tr, pools_tr)
    skipped_val = no_true_counts(recs_val, pools_val)
    for epoch in range(MAX_EPOCHS):
        order = list(range(len(recs_tr)))
        rng.shuffle(order)
        net.train()
        total = 0.0
        count = 0
        for si in order:
            loss = sequence_loss(net, hidden_tr[si], recs_tr[si], pools_tr[si], objective, device)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        vtotal = 0.0
        vcount = 0
        with torch.no_grad():
            for h, rec, pool in zip(hidden_val, recs_val, pools_val):
                loss = sequence_loss(net, h, rec, pool, objective, device)
                if loss is None:
                    continue
                vtotal += float(loss)
                vcount += 1
        train_loss = total / max(1, count)
        val_loss = vtotal / max(1, vcount)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite epoch loss for {tag} at epoch {epoch}")
        if count != len(recs_tr) - skipped_train or vcount != len(recs_val) - skipped_val:
            raise RuntimeError(f"skip-count inconsistency for {tag} at epoch {epoch}")
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"v9v2 {tag} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - IMPROVE_EPS:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no valid checkpoint for {tag}")
    net.load_state_dict(best_state)
    net.eval()
    return net, {
        "objective": objective,
        "init_seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "skipped_no_true_in_pool": {"train": skipped_train, "val": skipped_val},
        "curve": curve,
    }


def arm_scores(net: p25.JointMLP, hidden: list[np.ndarray], recs: list[dict], device: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    raw, bonus = [], []
    net.eval()
    with torch.no_grad():
        for h, rec in zip(hidden, recs):
            raw.append(p25.score_all(net, torch.tensor(h, device=device), rec["ids"], 0.0))
            bonus.append(p26.bonus_matrix(rec["ids"]))
    return raw, bonus


def calibrate(raw_val: list[np.ndarray], bonus_val: list[np.ndarray], val: list[dict], pool_val: list[set[tuple[int, int]]]) -> tuple[dict, dict, list[dict], dict]:
    length_counts = [sum(p26.length_bin(len(rec["ids"])) == b for rec in val) for b in range(3)]
    distance_counts = [0, 0, 0]
    for rec, pool in zip(val, pool_val):
        for i, j in pool:
            distance_counts[p26.distance_bin(j - i)] += 1
    curve = []
    best = None
    for temperature in TEMPERATURES_V2:
        for threshold in p26.THRESHOLDS:
            params = {"temperature": temperature, "length_thresholds": [threshold] * 3, "distance_offsets": [0.0] * 3}
            metrics = p26.evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": "global", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if best is None or p26.key(metrics) > p26.key(best["metrics"]):
                best = {"params": params, "metrics": metrics}
    for b in range(3):
        if length_counts[b] < p26.MIN_LENGTH_BIN_SEQS:
            continue
        local_best = best
        for threshold in p26.THRESHOLDS:
            candidate = list(best["params"]["length_thresholds"])
            candidate[b] = threshold
            params = {"temperature": best["params"]["temperature"], "length_thresholds": candidate, "distance_offsets": list(best["params"]["distance_offsets"])}
            metrics = p26.evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": f"length_{b}", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if p26.key(metrics) > p26.key(local_best["metrics"]):
                local_best = {"params": params, "metrics": metrics}
        best = local_best
    for b in range(3):
        if distance_counts[b] < p26.MIN_DISTANCE_BIN_PAIRS:
            continue
        local_best = best
        for offset in p26.THRESHOLDS:
            candidate = list(best["params"]["distance_offsets"])
            candidate[b] = offset
            params = {"temperature": best["params"]["temperature"], "length_thresholds": list(best["params"]["length_thresholds"]), "distance_offsets": candidate}
            metrics = p26.evaluate(raw_val, bonus_val, val, pool_val, **params)
            curve.append({"stage": f"distance_{b}", "params": params, "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]})
            if p26.key(metrics) > p26.key(local_best["metrics"]):
                local_best = {"params": params, "metrics": metrics}
        best = local_best
    params = best["params"]
    thr_lo, thr_hi = min(p26.THRESHOLDS), max(p26.THRESHOLDS)
    temp_hit = params["temperature"] in (min(TEMPERATURES_V2), max(TEMPERATURES_V2))
    length_hits = [b for b in range(3) if length_counts[b] >= p26.MIN_LENGTH_BIN_SEQS and params["length_thresholds"][b] in (thr_lo, thr_hi)]
    distance_hits = [b for b in range(3) if distance_counts[b] >= p26.MIN_DISTANCE_BIN_PAIRS and params["distance_offsets"][b] in (thr_lo, thr_hi)]
    boundary = {
        "temperature_grid": TEMPERATURES_V2,
        "temperature_boundary_hit": temp_hit,
        "length_threshold_boundary_bins": length_hits,
        "distance_offset_boundary_bins": distance_hits,
        "any_boundary_hit": bool(temp_hit or length_hits or distance_hits),
        "length_bin_counts": length_counts,
        "distance_bin_pair_counts": distance_counts,
        "length_fallback_global": [c < p26.MIN_LENGTH_BIN_SEQS for c in length_counts],
        "distance_fallback_global": [c < p26.MIN_DISTANCE_BIN_PAIRS for c in distance_counts],
    }
    return params, best["metrics"], curve, boundary


def report(metrics: dict, boot_seed: int, draws: int) -> dict:
    out = {k: metrics[k] for k in METRIC_OFFSETS}
    for k, offset in METRIC_OFFSETS.items():
        out[k + "_ci95"] = p25.bootstrap_ci(metrics["per_sequence"][k], boot_seed + offset, draws)
    return out


def paired_bootstrap_ci(per_seq_delta: list[float], seed: int, draws: int) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(per_seq_delta, dtype=float)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    est = arr[idx].mean(axis=1)
    return [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def pool_signature(pools: list[set[tuple[int, int]]]) -> str:
    payload = json.dumps([sorted(pool) for pool in pools]).encode()
    return hashlib.sha256(payload).hexdigest()


def write_predictions(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def prediction_rows(split: str, seed: int, arm: str, raw: list[np.ndarray], recs: list[dict], pools: list[set[tuple[int, int]]], params: dict, metrics: dict) -> list[dict]:
    rows = []
    for idx, (scores, rec, pool) in enumerate(zip(raw, recs, pools)):
        bonus = p26.bonus_matrix(rec["ids"])
        pred = {(int(i), int(j)) for i, j in p25.normalize_pairs(p25.nussinov(p26.decision_matrix(scores, bonus, rec["ids"], pool, **params)))}
        true = {(int(i), int(j)) for i, j in p25.normalize_pairs(rec["pairs"])}
        rows.append({
            "split": split,
            "seed": seed,
            "arm": arm,
            "index": idx,
            "n": len(rec["ids"]),
            "ids": rec["ids"],
            "true": sorted(true),
            "pred": sorted(pred),
            "candidate": sorted(pool),
            "candidate_raw_scores": {f"{i},{j}": float(scores[i, j]) for i, j in sorted(pool)},
            "f1": metrics["per_sequence"]["f1"][idx],
            "precision": metrics["per_sequence"]["precision"][idx],
            "recall": metrics["per_sequence"]["recall"][idx],
        })
    return rows


def run_pipeline(ctx: dict) -> dict:
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "solver_v9_listwise_v2.json").exists():
        raise RuntimeError("solver_v9_listwise_v2.json already exists; test150 was evaluated once already. Use a fresh output directory.")
    records = ctx["records"]
    hidden = ctx["hidden"]
    device = ctx["device"]
    draws = ctx["draws"]
    guard = ctx.get("guard")
    smoke = ctx["smoke"]
    d = hidden["train"][0].shape[1]

    def alive() -> None:
        if guard is not None:
            guard.verify_cuda_alive()

    trn, val, te = records["train"], records["val"], records["test"]
    if len(trn) % N_FOLDS != 0:
        raise RuntimeError(f"train size {len(trn)} not divisible by {N_FOLDS}")
    fold_of = [i % N_FOLDS for i in range(len(trn))]

    alive()
    teachers = {}
    pools_train: list[set[tuple[int, int]] | None] = [None] * len(trn)
    fold_info = {}
    for k in range(N_FOLDS):
        fit_idx = [i for i in range(len(trn)) if fold_of[i] != k]
        held_idx = [i for i in range(len(trn)) if fold_of[i] == k]
        if set(fit_idx) & set(held_idx):
            raise RuntimeError("cross-fit fold overlap; leaking teacher")
        teacher, tinfo = train_teacher(
            [hidden["train"][i] for i in fit_idx], [trn[i] for i in fit_idx],
            d, device, TEACHER_BASE_SEED + k, f"fold{k}",
        )
        ckpt = out / f"teacher_fold{k}.pt"
        torch.save(teacher.state_dict(), ckpt)
        held_pools = make_pools(teacher, [hidden["train"][i] for i in held_idx], [trn[i] for i in held_idx], device)
        for i, pool in zip(held_idx, held_pools):
            pools_train[i] = pool
        tinfo.update({
            "checkpoint": ckpt.name,
            "checkpoint_sha256": p28.sha256_file(ckpt),
            "held_out_n": len(held_idx),
            "held_out_pool_recall": pool_recall([trn[i] for i in held_idx], held_pools),
            "held_out_no_true_in_pool": no_true_counts([trn[i] for i in held_idx], held_pools),
        })
        fold_info[f"fold{k}"] = tinfo
        teachers[k] = teacher
        del teacher
    if any(p is None for p in pools_train):
        raise RuntimeError("cross-fit pools incomplete")

    v7_net = ctx["v7_net"]
    pools_val = make_pools(v7_net, hidden["val"], val, device)
    pools_test = make_pools(v7_net, hidden["test"], te, device)
    pools = {"train": pools_train, "val": pools_val, "test": pools_test}
    recalls = {name: pool_recall(recs, pools[name]) for name, recs in records.items()}
    skips = {name: no_true_counts(recs, pools[name]) for name, recs in records.items()}
    pools_doc = {
        "K": K_POOL,
        "fold_of_train": fold_of,
        "pool_recall": recalls,
        "no_true_in_pool_counts": skips,
        "pools": {name: [sorted(p) for p in pools[name]] for name in records},
    }
    (out / "candidate_pools.json").write_text(json.dumps(pools_doc))

    models: dict[tuple[int, str], dict] = {}
    for seed in SEEDS:
        for arm in ARMS:
            alive()
            objective = "pointwise" if arm == "pointwise_pool" else "listwise"
            tag = f"{arm}_seed{seed}"
            net, training = train_arm(
                hidden["train"], trn, pools["train"], hidden["val"], val, pools["val"],
                objective, d, device, seed, tag,
            )
            ckpt = out / f"jointmlp_{'pointwise' if objective == 'pointwise' else 'listwise'}_seed{seed}.pt"
            torch.save(net.state_dict(), ckpt)
            raw_val, bonus_val = arm_scores(net, hidden["val"], val, device)
            params, val_metrics, curve, boundary = calibrate(raw_val, bonus_val, val, pools["val"])
            models[(seed, arm)] = {
                "net": net,
                "training": training,
                "checkpoint": ckpt.name,
                "checkpoint_sha256": p28.sha256_file(ckpt),
                "selected_params": params,
                "val_metrics": val_metrics,
                "coordinate_descent": curve,
                "boundary": boundary,
                "raw_val": raw_val,
            }
    for seed in SEEDS:
        a = models[(seed, "pointwise_pool")]["training"]["skipped_no_true_in_pool"]
        b = models[(seed, "listwise_pool_v9")]["training"]["skipped_no_true_in_pool"]
        if a != b:
            raise RuntimeError(f"arm skip sets differ for seed {seed}")

    freeze = {
        "protocol": "P2.27-v2",
        "seeds": SEEDS,
        "teacher": {"base_seed": TEACHER_BASE_SEED, "epochs": TEACHER_EPOCHS, "folds": N_FOLDS,
                    "checkpoints": {k: fold_info[k]["checkpoint_sha256"] for k in fold_info}},
        "temperature_grid": TEMPERATURES_V2,
        "threshold_grid": p26.THRESHOLDS,
        "splits": {name: p28.split_signature(recs) for name, recs in records.items()},
        "pool_signatures": {name: pool_signature(pools[name]) for name in records},
        "models": {
            f"{arm}_seed{seed}": {
                "best_epoch": models[(seed, arm)]["training"]["best_epoch"],
                "best_val_loss": models[(seed, arm)]["training"]["best_val_loss"],
                "selected_params": models[(seed, arm)]["selected_params"],
                "checkpoint_sha256": models[(seed, arm)]["checkpoint_sha256"],
            }
            for seed in SEEDS for arm in ARMS
        },
    }
    freeze_path = out / "freeze_manifest.json"
    if freeze_path.exists():
        if json.loads(freeze_path.read_text()) != freeze:
            raise RuntimeError("freeze manifest mismatch; refusing to evaluate test with a different frozen configuration")
    else:
        tmp = freeze_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(freeze, indent=1))
        tmp.replace(freeze_path)

    alive()
    v8_ref = ctx["v8_reference"]
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            m = models[(seed, arm)]
            net, params = m["net"], m["selected_params"]
            raw_test, bonus_test = arm_scores(net, hidden["test"], te, device)
            test_metrics = p26.evaluate(raw_test, bonus_test, te, pools["test"], **params)
            m["test_metrics"] = test_metrics
            rows.extend(prediction_rows("val", seed, arm, m["raw_val"], val, pools["val"], params, m["val_metrics"]))
            rows.extend(prediction_rows("test", seed, arm, raw_test, te, pools["test"], params, test_metrics))
    write_predictions(out / "predictions.jsonl", rows)

    per_seed = {}
    for si, seed in enumerate(SEEDS):
        per_seed[str(seed)] = {}
        for ai, arm in enumerate(ARMS):
            m = models[(seed, arm)]
            boot = seed + 10 * ai
            per_seed[str(seed)][arm] = {
                "training": m["training"],
                "checkpoint": m["checkpoint"],
                "selected_params": m["selected_params"],
                "boundary": m["boundary"],
                "coordinate_descent": m["coordinate_descent"],
                "validation": report(m["val_metrics"], boot, draws),
                "test150": report(m["test_metrics"], boot + 100, draws),
            }

    def mean_sd(split_key: str, arm: str, metric: str) -> dict:
        vals = [models[(seed, arm)][split_key]["per_sequence"][metric] for seed in SEEDS]
        means = [float(np.mean(v)) for v in vals]
        return {"mean": float(np.mean(means)), "sd": float(np.std(means, ddof=1)), "per_seed": means}

    aggregate = {}
    for split_key, split_name in (("val_metrics", "validation"), ("test_metrics", "test150")):
        aggregate[split_name] = {arm: {metric: mean_sd(split_key, arm, metric) for metric in METRIC_OFFSETS} for arm in ARMS}

    n_test = len(te)
    lp_delta = [
        float(np.mean([models[(seed, "listwise_pool_v9")]["test_metrics"]["per_sequence"]["f1"][i]
                       - models[(seed, "pointwise_pool")]["test_metrics"]["per_sequence"]["f1"][i] for seed in SEEDS]))
        for i in range(n_test)
    ]
    lv8_delta = [
        float(np.mean([models[(seed, "listwise_pool_v9")]["test_metrics"]["per_sequence"]["f1"][i] for seed in SEEDS]))
        - v8_ref["per_sequence"]["f1"][i]
        for i in range(n_test)
    ]
    paired = {
        "listwise_minus_pointwise": {
            "mean_delta": float(np.mean(lp_delta)),
            "ci95": paired_bootstrap_ci(lp_delta, PAIRED_CI_SEEDS["listwise_minus_pointwise"], draws),
        },
        "listwise_minus_v8": {
            "mean_delta": float(np.mean(lv8_delta)),
            "ci95": paired_bootstrap_ci(lv8_delta, PAIRED_CI_SEEDS["listwise_minus_v8"], draws),
        },
    }
    per_seed_paired = {}
    for seed in SEEDS:
        delta = [a - b for a, b in zip(models[(seed, "listwise_pool_v9")]["test_metrics"]["per_sequence"]["f1"],
                                       models[(seed, "pointwise_pool")]["test_metrics"]["per_sequence"]["f1"])]
        per_seed_paired[str(seed)] = {
            "mean_delta": float(np.mean(delta)),
            "ci95": paired_bootstrap_ci(delta, seed + 20, draws),
        }

    agg_val = aggregate["validation"]
    agg_test = aggregate["test150"]
    seed_wins = sum(
        1 for seed in SEEDS
        if models[(seed, "listwise_pool_v9")]["test_metrics"]["f1"] > models[(seed, "pointwise_pool")]["test_metrics"]["f1"]
    )
    gates = {
        "val_f1_listwise_ge_pointwise": agg_val["listwise_pool_v9"]["f1"]["mean"] >= agg_val["pointwise_pool"]["f1"]["mean"],
        "test_f1_listwise_ge_pointwise_plus_0.01": agg_test["listwise_pool_v9"]["f1"]["mean"] >= agg_test["pointwise_pool"]["f1"]["mean"] + MARGIN,
        "test_f1_listwise_ge_v8_plus_0.01": agg_test["listwise_pool_v9"]["f1"]["mean"] >= v8_ref["f1"] + MARGIN,
        "paired_ci_lp_lower_gt_0": paired["listwise_minus_pointwise"]["ci95"][0] > 0,
        "paired_ci_lv8_lower_gt_0": paired["listwise_minus_v8"]["ci95"][0] > 0,
        "precision_vs_pointwise": agg_test["listwise_pool_v9"]["precision"]["mean"] >= agg_test["pointwise_pool"]["precision"]["mean"] - PR_MARGIN,
        "precision_vs_v8": agg_test["listwise_pool_v9"]["precision"]["mean"] >= v8_ref["precision"] - PR_MARGIN,
        "recall_vs_pointwise": agg_test["listwise_pool_v9"]["recall"]["mean"] >= agg_test["pointwise_pool"]["recall"]["mean"] - PR_MARGIN,
        "recall_vs_v8": agg_test["listwise_pool_v9"]["recall"]["mean"] >= v8_ref["recall"] - PR_MARGIN,
        "seed_wins_ge_2of3": seed_wins >= 2,
    }
    passed = bool(all(gates.values()))

    summary = {
        "protocol": "P2.27-v2; cross-fitted train pools (3-fold, v7-recipe teachers, fixed 6 epochs); val/test pools from frozen full v7; P2.28 hidden_cache reuse with encoder-hash gate; paired seeds {2701,2702,2703}; validation-only early stop and calibration; extended temperature grid; all 6 models frozen before a single test150 evaluation per model",
        "smoke": smoke,
        "split": {"seed": p28.SPLIT_SEED, "n_train": len(trn), "n_val": len(val), "n_test": len(te)},
        "cross_fit": {"n_folds": N_FOLDS, "fold_rule": "fold(idx) = idx % 3 on the seed-17 train900 order", "teacher_epochs": TEACHER_EPOCHS, "teacher_base_seed": TEACHER_BASE_SEED, "folds": fold_info},
        "candidate_pools": {"K": K_POOL, "recall": recalls, "no_true_in_pool_counts": skips},
        "training_protocol": {"seeds": SEEDS, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "improve_eps": IMPROVE_EPS, "lr": LR, "weight_decay": WD, "temperature_grid": TEMPERATURES_V2, "threshold_grid": p26.THRESHOLDS},
        "v8_reference": {"source": v8_ref["source"], "f1": v8_ref["f1"], "precision": v8_ref["precision"], "recall": v8_ref["recall"], "p2_26_registered_f1": v8_ref.get("p2_26_registered_f1")},
        "per_seed": per_seed,
        "aggregate": aggregate,
        "paired_bootstrap_test150": {"seed_mean": paired, "per_seed_listwise_minus_pointwise": per_seed_paired, "draws": draws, "seeds": PAIRED_CI_SEEDS},
        "seed_wins_listwise_over_pointwise": seed_wins,
        "gates": gates,
        "pass": passed,
        "freeze_manifest_sha256": p28.sha256_file(freeze_path),
        "created_unix": time.time(),
    }
    (out / "solver_v9_listwise_v2.json").write_text(json.dumps(summary, indent=1))

    provenance = dict(ctx["prov_inputs"])
    provenance.update({
        "protocol": "P2.27-v2",
        "smoke": smoke,
        "split": {"seed": p28.SPLIT_SEED, "signatures": {name: {"n": len(recs), "sha256": p28.split_signature(recs)} for name, recs in records.items()}},
        "cross_fit": {"n_folds": N_FOLDS, "teacher_epochs": TEACHER_EPOCHS, "teacher_base_seed": TEACHER_BASE_SEED,
                      "teacher_checkpoints": {k: {"path": fold_info[k]["checkpoint"], "sha256": fold_info[k]["checkpoint_sha256"]} for k in fold_info}},
        "pool_signatures": {name: pool_signature(pools[name]) for name in records},
        "models": {f"{arm}_seed{seed}": {"checkpoint": models[(seed, arm)]["checkpoint"], "sha256": models[(seed, arm)]["checkpoint_sha256"],
                                          "best_epoch": models[(seed, arm)]["training"]["best_epoch"], "selected_params": models[(seed, arm)]["selected_params"]}
                   for seed in SEEDS for arm in ARMS},
        "freeze_manifest_sha256": p28.sha256_file(freeze_path),
        "created_unix": time.time(),
    })
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1))
    print("P2_27_V2_DONE", json.dumps({"pass": passed, "seed_wins": seed_wins,
                                       "listwise_test_f1": agg_test["listwise_pool_v9"]["f1"]["mean"],
                                       "pointwise_test_f1": agg_test["pointwise_pool"]["f1"]["mean"],
                                       "v8_f1": v8_ref["f1"]}), flush=True)
    return summary


def code_hashes() -> dict:
    modules = [sys.modules[__name__], p25, p26, p24, p28, census_mod]
    return {str(Path(mod.__file__).resolve()): p28.sha256_file(Path(mod.__file__).resolve()) for mod in modules}


def load_v8_reference(test_records: list[dict]) -> dict:
    summary = json.loads((P28_OUT / "summary.json").read_text())
    block = summary["arms"][V8_ARM]["test150"]
    rows = [json.loads(line) for line in (P28_OUT / "predictions.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["arm"] == V8_ARM]
    if len(rows) != len(test_records):
        raise RuntimeError("P2.28 v8 prediction count mismatch")
    per = {k: [] for k in METRIC_OFFSETS}
    for idx, (row, rec) in enumerate(zip(rows, test_records)):
        if row["index"] != idx or row["ids"] != rec["ids"]:
            raise RuntimeError(f"P2.28 v8 prediction ids mismatch at index {idx}")
        for k in METRIC_OFFSETS:
            per[k].append(float(row[k]))
    for k in METRIC_OFFSETS:
        if abs(float(np.mean(per[k])) - float(block[k])) > 1e-9:
            raise RuntimeError(f"P2.28 v8 per-sequence mean mismatch for {k}")
    v8_json = json.loads((p26.OUT / "solver_v8_calibration.json").read_text())
    registered = float(v8_json["test150"]["v8_k10"]["f1"])
    if abs(registered - float(block["f1"])) > 0.01:
        raise RuntimeError("P2.26 vs P2.28 v8 reference divergence > 0.01")
    return {"source": "P2_28_solver_benchmark/predictions.jsonl (v8_calibrated_frozen)",
            "f1": float(block["f1"]), "precision": float(block["precision"]), "recall": float(block["recall"]),
            "per_sequence": per, "p2_26_registered_f1": registered}


def run_real(args: argparse.Namespace) -> None:
    out = args.out or OUT
    if args.device != "cuda:0":
        raise RuntimeError("P2.27 v2 requires cuda:0; other devices are forbidden")
    guard = census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    required = [
        p25.BPRNA, p25.V7_DIR / "jointmlp_best.pt", p25.V7_DIR / "solver_v7.json",
        p26.OUT / "solver_v8_calibration.json",
        P28_OUT / "summary.json", P28_OUT / "provenance.json", P28_OUT / "predictions.jsonl",
        P28_OUT / "freeze_manifest.json", P28_OUT / "hidden_cache" / "manifest.json",
    ]
    for path in required:
        if not path.exists():
            raise RuntimeError(f"required input missing: {path}")

    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"unexpected split sizes: {len(trn)}/{len(val)}/{len(te)}")
    records = {"train": trn, "val": val, "test": te}
    for split, recs in records.items():
        for idx, rec in enumerate(recs):
            pairs = [tuple(pair) for pair in rec["pairs"]]
            if any(i >= j for i, j in pairs) or len(pairs) != len(set(pairs)):
                raise RuntimeError(f"unordered or duplicate true pair in {split} index {idx}")

    ckpt_path = p28.encoder_ckpt_path(p25.WEIGHTS)
    weight_sha = p28.sha256_file(ckpt_path)
    p28_prov = json.loads((P28_OUT / "provenance.json").read_text())
    p28_freeze = json.loads((P28_OUT / "freeze_manifest.json").read_text())
    if p28_prov["encoder"]["sha256"] != weight_sha:
        raise RuntimeError("encoder hash mismatch vs P2.28 provenance; refusing stale features")
    expected_layers = p28_prov["representation"]["layers"]["avg4"]
    for name, recs in records.items():
        sig = p28.split_signature(recs)
        if p28_prov["split"]["signatures"][name]["sha256"] != sig or p28_freeze["splits"][name] != sig:
            raise RuntimeError(f"split signature mismatch vs P2.28 provenance/freeze for {name}")
    hidden, cache_manifest = load_p28_hidden(P28_OUT / "hidden_cache", records, expected_layers, weight_sha, "RNA-Sc-650M_s17")
    d = hidden["train"][0].shape[1]

    v7_net = p25.JointMLP(d).to(args.device)
    v7_net.load_state_dict(torch.load(p25.V7_DIR / "jointmlp_best.pt", map_location=args.device))
    v7_net.eval()
    v8_ref = load_v8_reference(te)

    prov_inputs = {
        "data": {"path": str(p25.BPRNA), "sha256": p28.sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "checkpoint_path": str(ckpt_path), "sha256": weight_sha, "note": "hash recomputed from file; encoder model never loaded (P2.28 cache reuse)"},
        "hidden_cache": {"dir": str(P28_OUT / "hidden_cache"), "manifest_sha256": p28.sha256_file(P28_OUT / "hidden_cache" / "manifest.json"), "layers_avg4": expected_layers, "read_only": True},
        "frozen_inputs": {
            "v7_checkpoint": {"path": str(p25.V7_DIR / "jointmlp_best.pt"), "sha256": p28.sha256_file(p25.V7_DIR / "jointmlp_best.pt")},
            "v7_json": {"path": str(p25.V7_DIR / "solver_v7.json"), "sha256": p28.sha256_file(p25.V7_DIR / "solver_v7.json")},
            "v8_json": {"path": str(p26.OUT / "solver_v8_calibration.json"), "sha256": p28.sha256_file(p26.OUT / "solver_v8_calibration.json")},
            "p28_summary": {"path": str(P28_OUT / "summary.json"), "sha256": p28.sha256_file(P28_OUT / "summary.json")},
            "p28_provenance": {"path": str(P28_OUT / "provenance.json"), "sha256": p28.sha256_file(P28_OUT / "provenance.json")},
            "p28_predictions": {"path": str(P28_OUT / "predictions.jsonl"), "sha256": p28.sha256_file(P28_OUT / "predictions.jsonl")},
            "p28_freeze_manifest": {"path": str(P28_OUT / "freeze_manifest.json"), "sha256": p28.sha256_file(P28_OUT / "freeze_manifest.json")},
        },
        "code": code_hashes(),
        "device": args.device,
        "torch_version": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(args.device),
    }
    ctx = {
        "out": out, "records": records, "hidden": hidden, "device": args.device,
        "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
        "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs,
    }
    run_pipeline(ctx)


def run_smoke(args: argparse.Namespace) -> None:
    out = args.out or Path.cwd() / "p2_27_v2_smoke_out"
    if out.resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    device = "cpu"
    d = 16
    rng = random.Random(p28.SPLIT_SEED)
    np_rng = np.random.default_rng(p28.SPLIT_SEED)
    train_pool, hmap_tr = p28.make_synthetic(40, d, rng, np_rng)
    test_pool, hmap_te = p28.make_synthetic(8, d, rng, np_rng)
    hmap = {**hmap_tr, **hmap_te}
    trn, val, te = p28.build_split(train_pool, test_pool, n_total=30, n_val=6, n_test=6)
    if len(trn) != 24 or len(val) != 6 or len(te) != 6:
        raise RuntimeError("smoke split sizes unexpected")
    records = {"train": trn, "val": val, "test": te}
    expected_layers = [2, 4, 6, 7]
    weight_sha = "synthetic-smoke"
    model_name = "synthetic-smoke-encoder"

    cache = out / "p28_synthetic_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "P2.28",
        "model": model_name,
        "encoder_weight_sha256": weight_sha,
        "maxnt": p25.MAXNT,
        "layers": {"avg4": expected_layers, "l15": [7]},
        "splits": {name: [p28.record_signature(rec) for rec in recs] for name, recs in records.items()},
    }
    for name, recs in records.items():
        for idx, rec in enumerate(recs):
            path = cache / f"avg4_{name}_{idx:04d}.npy"
            if not path.exists():
                np.save(path, hmap[p28.record_signature(rec)])
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
    hidden, _ = load_p28_hidden(cache, records, expected_layers, weight_sha, model_name)

    torch.manual_seed(p28.INIT_SEED)
    v7_net = p25.JointMLP(d).to(device)
    v7_net.eval()
    v8_params = {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}
    raw_te, bonus_te = [], []
    pools_te = make_pools(v7_net, hidden["test"], te, device)
    with torch.no_grad():
        for h, rec in zip(hidden["test"], te):
            raw_te.append(p25.score_all(v7_net, torch.tensor(h, device=device), rec["ids"], 0.0))
            bonus_te.append(p26.bonus_matrix(rec["ids"]))
    v8_metrics = p26.evaluate(raw_te, bonus_te, te, pools_te, **v8_params)
    v8_ref = {"source": "synthetic-smoke frozen v8", "f1": v8_metrics["f1"], "precision": v8_metrics["precision"],
              "recall": v8_metrics["recall"], "per_sequence": v8_metrics["per_sequence"], "p2_26_registered_f1": None}
    prov_inputs = {
        "data": {"source": "synthetic-smoke", "seed": p28.SPLIT_SEED},
        "encoder": {"name": model_name, "sha256": weight_sha},
        "hidden_cache": {"dir": str(cache), "read_only": True},
        "frozen_inputs": {"v7_checkpoint": "synthetic-untrained-JointMLP", "v8_params": "synthetic-fixed"},
        "code": code_hashes(),
        "device": device,
        "torch_version": torch.__version__,
    }
    ctx = {
        "out": out, "records": records, "hidden": hidden, "device": device,
        "draws": min(args.bootstrap_draws, 200), "guard": None, "smoke": True,
        "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs,
    }
    summary = run_pipeline(ctx)

    if len(summary["cross_fit"]["folds"]) != N_FOLDS:
        raise RuntimeError("smoke cross-fit fold count unexpected")
    for k, info in summary["cross_fit"]["folds"].items():
        if info["held_out_n"] != len(trn) // N_FOLDS or info["epochs"] != TEACHER_EPOCHS:
            raise RuntimeError(f"smoke cross-fit fold config unexpected for {k}")
    print("SMOKE_CHECK cross_fit_teachers PASS", flush=True)

    for rec in te:
        if not rec["pairs"]:
            continue
        n = len(rec["ids"])
        eff = np.full((n, n), -1e9)
        for i in range(n):
            for j in range(i + 4, n):
                eff[i, j] = 0.0
        for i, j in rec["pairs"]:
            eff[i, j] = 2.0
        pred = p25.normalize_pairs(p25.nussinov(np.where(eff > 0.5, eff, -1e9)))
        if p25.prf(pred, p25.normalize_pairs(rec["pairs"]))[0] != 1.0:
            raise RuntimeError("smoke DP readout sanity failed")
    print("SMOKE_CHECK dp_readout_recovers_true_matching PASS", flush=True)

    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    if len(rows) != len(SEEDS) * len(ARMS) * (len(val) + len(te)):
        raise RuntimeError("smoke prediction row count unexpected")
    pools_by_key = {}
    for row in rows:
        pred = {tuple(p) for p in row["pred"]}
        true = {tuple(p) for p in row["true"]}
        f1, precision, recall = p25.prf(pred, true)
        if abs(f1 - row["f1"]) > 1e-12 or abs(precision - row["precision"]) > 1e-12 or abs(recall - row["recall"]) > 1e-12:
            raise RuntimeError("smoke prediction/metric inconsistency")
        key = (row["split"], row["index"])
        pool = json.dumps(row["candidate"])
        if key in pools_by_key and pools_by_key[key] != pool:
            raise RuntimeError("smoke candidate pools differ across seeds/arms")
        pools_by_key[key] = pool
    print("SMOKE_CHECK predictions_consistent_shared_pools PASS", flush=True)

    try:
        run_pipeline(ctx)
    except RuntimeError as exc:
        assert "already exists" in str(exc)
        print("SMOKE_GATE test_once_refusal PASS", flush=True)
    else:
        raise RuntimeError("smoke gate failed: re-evaluation was not refused")

    manifest_path = cache / "manifest.json"
    original = manifest_path.read_text()
    tampered = json.loads(original)
    tampered["encoder_weight_sha256"] = "tampered"
    manifest_path.write_text(json.dumps(tampered))
    try:
        load_p28_hidden(cache, records, expected_layers, weight_sha, model_name)
    except RuntimeError as exc:
        assert "encoder hash mismatch" in str(exc)
        print("SMOKE_GATE cache_encoder_hash_mismatch PASS", flush=True)
    else:
        raise RuntimeError("smoke gate failed: tampered encoder hash was not refused")
    finally:
        manifest_path.write_text(original)

    tampered = json.loads(original)
    tampered["splits"]["train"][0] = "tampered"
    manifest_path.write_text(json.dumps(tampered))
    try:
        load_p28_hidden(cache, records, expected_layers, weight_sha, model_name)
    except RuntimeError as exc:
        assert "split signature mismatch" in str(exc)
        print("SMOKE_GATE cache_split_signature_mismatch PASS", flush=True)
    else:
        raise RuntimeError("smoke gate failed: tampered split signature was not refused")
    finally:
        manifest_path.write_text(original)

    summary_path = out / "solver_v9_listwise_v2.json"
    summary_backup = summary_path.read_text()
    summary_path.unlink()
    freeze_path = out / "freeze_manifest.json"
    freeze_original = freeze_path.read_text()
    tampered_freeze = json.loads(freeze_original)
    key0 = next(iter(tampered_freeze["models"]))
    tampered_freeze["models"][key0]["selected_params"]["temperature"] = 99.0
    freeze_path.write_text(json.dumps(tampered_freeze))
    try:
        run_pipeline(ctx)
    except RuntimeError as exc:
        assert "freeze manifest mismatch" in str(exc)
        print("SMOKE_GATE freeze_manifest_mismatch PASS", flush=True)
    else:
        raise RuntimeError("smoke gate failed: mismatched freeze was not refused")
    finally:
        freeze_path.write_text(freeze_original)
        summary_path.write_text(summary_backup)

    print("P2_27_V2_SMOKE_OK", json.dumps({"out": str(out), "pass": summary["pass"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="run the full pipeline on tiny synthetic data (CPU, separate output dir); never runs by default")
    parser.add_argument("--device", default=DEV)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args()
    if args.smoke:
        run_smoke(args)
    else:
        run_real(args)


if __name__ == "__main__":
    main()