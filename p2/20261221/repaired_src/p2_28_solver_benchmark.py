from __future__ import annotations

"""P2.28 unified solver benchmark.

Re-measures every historical solver arm (S0/S1/S2, v2, v3 + ablations, frozen
v7 armB, frozen v8 calibration) under one frozen protocol: identical 900/100
split (seed 17), identical init seed and 3-epoch budget for all newly trained
arms, validation-BCE epoch selection, validation-only threshold selection, and
a single test150 evaluation after every arm is frozen. Solver implementations
are imported from p2_15/p2_19/p2_20/p2_25/p2_26, never re-implemented here.

Fail-closed: GPU required for the real run, hidden-cache manifest must match
(including encoder weight sha256), freeze manifest must match on resume, and an
existing summary.json blocks any re-evaluation of test. --smoke runs the same
pipeline on tiny synthetic data (CPU, separate output dir) and self-checks the
fail-closed gates; it is never run by default.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(ROOT / "code_git"))

import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_15_solver_comparison as p15  # noqa: E402
import p2_19_solver_v2_fast as p19  # noqa: E402
import p2_20_solver_v3 as p20  # noqa: E402
from rna_sc import census as census_mod  # noqa: E402
from rna_sc import probe as probe_mod  # noqa: E402


BASE = p25.BASE
OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SPLIT_SEED = 17
INIT_SEED = 2801
VAL_NEG_SEED = INIT_SEED + 1000
EPOCHS = 3
LR = 1e-3
WD = 0.01
THR_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
N_TOTAL, N_VAL, N_TEST = 1000, 100, 150
K_POOL = 10
SOFT_BONUS_V3 = 1.0
SOFT_BONUS_V7 = 0.5
BOOTSTRAP_BASE = 2801
V8_JSON = p26.OUT / "solver_v8_calibration.json"

ARM_ORDER = [
    "S0_linear_position_probe",
    "S1_bilinear_greedy",
    "S2_bilinear_DP",
    "v2_xattn_hardcomp_DP",
    "v3_full",
    "v3_minus_softcomp",
    "v3_minus_multilayer_L15",
    "v3_minus_distance",
    "v3_minus_threshold0",
    "v7_jointmlp_armB_frozen",
    "v8_calibrated_frozen",
]
METRIC_OFFSETS = {"f1": 0, "precision": 1, "recall": 2, "paired_position_f1": 3, "pos_f1_macro": 4}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_signature(rec: dict) -> str:
    payload = json.dumps({"ids": rec["ids"], "pairs": rec["pairs"]}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def split_signature(records: list[dict]) -> str:
    payload = json.dumps([record_signature(rec) for rec in records]).encode()
    return hashlib.sha256(payload).hexdigest()


def build_split(train: list[dict], test: list[dict], n_total: int = N_TOTAL, n_val: int = N_VAL, n_test: int = N_TEST) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(SPLIT_SEED)
    sample = rng.sample(train, min(n_total, len(train)))
    rng.shuffle(sample)
    val = sample[-n_val:]
    trn = sample[:-n_val]
    te = test[:n_test]
    return trn, val, te


def encoder_ckpt_path(weights_dir: Path) -> Path:
    cks = sorted(
        [f for f in os.listdir(weights_dir) if f.startswith("ckpt_")],
        key=lambda f: int(f.split("_nt")[1].split("_")[0]),
    )
    if not cks:
        raise RuntimeError(f"no ckpt_* checkpoint under {weights_dir}")
    return weights_dir / cks[-1]


def load_or_extract_hidden(out: Path, records: dict[str, list[dict]], reps: dict[str, list[int]], weight_sha: str, model_name: str, extract_fn) -> dict[str, dict[str, list[np.ndarray]]]:
    cache = out / "hidden_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    expected = {
        "protocol": "P2.28",
        "model": model_name,
        "encoder_weight_sha256": weight_sha,
        "maxnt": p25.MAXNT,
        "layers": reps,
        "splits": {name: [record_signature(rec) for rec in recs] for name, recs in records.items()},
    }
    cache_valid = manifest_path.exists()
    if cache_valid:
        if json.loads(manifest_path.read_text()) != expected:
            raise RuntimeError("hidden cache manifest mismatch; refusing stale features")
    else:
        for stale in cache.glob("*.npy"):
            stale.unlink()
    result: dict[str, dict[str, list[np.ndarray]]] = {}
    for rep in reps:
        result[rep] = {}
        for split, recs in records.items():
            arrays = []
            for idx, rec in enumerate(recs):
                path = cache / f"{rep}_{split}_{idx:04d}.npy"
                if cache_valid and path.exists():
                    arrays.append(np.load(path))
                else:
                    arrays.append(extract_fn(rep, rec))
                    tmp = path.with_suffix(".npy.tmp")
                    with tmp.open("wb") as handle:
                        np.save(handle, arrays[-1])
                    tmp.replace(path)
            result[rep][split] = arrays
    if not cache_valid:
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(expected, indent=1))
        tmp_manifest.replace(manifest_path)
    return result


class BilinearNoDist(nn.Module):
    """v3-minus-distance ablation: p2_20.Bilinear without the distance embedding.

    W is created and initialized first, exactly as in p2_20.Bilinear, so the
    same torch seed yields the same W.
    """

    def __init__(self, d: int):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(d, d))
        nn.init.normal_(self.W, std=0.02)

    def score(self, H: torch.Tensor) -> torch.Tensor:
        return H @ self.W @ H.t()


def sample_negs(rec: dict, rng: random.Random, mult: int, mask: np.ndarray | None = None) -> list[tuple[int, int]]:
    n = len(rec["ids"])
    pos = rec["pairs"]
    pset = set(pos) | {(j, i) for i, j in pos}
    target = len(pos) * mult
    negs: list[tuple[int, int]] = []
    if mask is None:
        tries = 0
        while len(negs) < target:
            i = rng.randrange(n)
            j = rng.randrange(n)
            tries += 1
            if tries > target * 1000 + 1000:
                raise RuntimeError("negative sampling exhausted; fail-closed")
            if i != j and (i, j) not in pset and abs(i - j) > 3:
                negs.append((i, j))
    else:
        tries = 0
        while len(negs) < target and tries < len(pos) * 30:
            i = rng.randrange(n)
            j = rng.randrange(n)
            tries += 1
            if j > i + 3 and mask[i, j] == 0 and (i, j) not in pset:
                negs.append((i, j))
    return negs


def seq_pair_loss(net: nn.Module, h: np.ndarray, rec: dict, negs: list[tuple[int, int]], device: str) -> torch.Tensor:
    H = torch.tensor(h, device=device)
    S = net.score(H)
    pos = rec["pairs"]
    pi = torch.tensor([p[0] for p in pos], device=device)
    pj = torch.tensor([p[1] for p in pos], device=device)
    sp = S[pi, pj]
    if negs:
        ni = torch.tensor([p[0] for p in negs], device=device)
        nj = torch.tensor([p[1] for p in negs], device=device)
        logits = torch.cat([sp, S[ni, nj]])
        labels = torch.cat([torch.ones_like(sp), torch.zeros(len(negs), device=device)])
    else:
        logits = sp
        labels = torch.ones_like(sp)
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite pair logits")
    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite pair BCE loss")
    return loss


def train_pair_scorer(net: nn.Module, hidden_tr: list[np.ndarray], recs_tr: list[dict], hidden_val: list[np.ndarray], recs_val: list[dict], device: str, mult: int, tag: str, masks_tr: list[np.ndarray] | None = None, masks_val: list[np.ndarray] | None = None) -> tuple[nn.Module, dict]:
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    rng = random.Random(INIT_SEED)
    curve = []
    best_val = float("inf")
    best_ep = -1
    best_state = None
    for epoch in range(EPOCHS):
        order = list(range(len(recs_tr)))
        rng.shuffle(order)
        net.train()
        total = 0.0
        count = 0
        for si in order:
            rec = recs_tr[si]
            if not rec["pairs"]:
                continue
            mask = masks_tr[si] if masks_tr is not None else None
            negs = sample_negs(rec, rng, mult, mask)
            loss = seq_pair_loss(net, hidden_tr[si], rec, negs, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        vrng = random.Random(VAL_NEG_SEED)
        vtotal = 0.0
        vcount = 0
        with torch.no_grad():
            for si, rec in enumerate(recs_val):
                if not rec["pairs"]:
                    continue
                mask = masks_val[si] if masks_val is not None else None
                negs = sample_negs(rec, vrng, mult, mask)
                vtotal += float(seq_pair_loss(net, hidden_val[si], rec, negs, device))
                vcount += 1
        train_loss = total / max(1, count)
        val_loss = vtotal / max(1, vcount)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite epoch loss for {tag} at epoch {epoch}")
        curve.append({"epoch": epoch, "train_bce": train_loss, "val_bce": val_loss})
        print(f"P2.28 {tag} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_ep = epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if best_state is None:
        raise RuntimeError(f"no valid checkpoint for {tag}")
    net.load_state_dict(best_state)
    net.eval()
    return net, {"best_epoch": best_ep, "best_val_bce": best_val, "curve": curve, "epochs": EPOCHS, "init_seed": INIT_SEED, "val_neg_seed": VAL_NEG_SEED}


def position_labels(recs: list[dict]) -> np.ndarray:
    ys = []
    for rec in recs:
        pset = set()
        for a, b in rec["pairs"]:
            pset.add(a)
            pset.add(b)
        ys.append(np.array([1 if i in pset else 0 for i in range(len(rec["ids"]))], dtype=np.int64))
    return np.concatenate(ys)


def train_linear_probe(hidden_tr: list[np.ndarray], recs_tr: list[dict], hidden_val: list[np.ndarray], recs_val: list[dict], device: str) -> tuple[nn.Module, dict]:
    torch.manual_seed(INIT_SEED)
    d = hidden_tr[0].shape[1]
    lin = nn.Linear(d, 2).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=LR, weight_decay=WD)
    X = torch.tensor(np.concatenate(hidden_tr), device=device)
    y = torch.tensor(position_labels(recs_tr), device=device)
    Xv = torch.tensor(np.concatenate(hidden_val), device=device)
    yv = torch.tensor(position_labels(recs_val), device=device)
    gen = torch.Generator(device=device).manual_seed(INIT_SEED)
    curve = []
    best_val = float("inf")
    best_ep = -1
    best_state = None
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(X), device=device, generator=gen)
        total = 0.0
        count = 0
        for start in range(0, len(X), 4096):
            idx = perm[start : start + 4096]
            loss = nn.functional.cross_entropy(lin(X[idx]), y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite S0 loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        with torch.no_grad():
            val_loss = float(nn.functional.cross_entropy(lin(Xv), yv))
        train_loss = total / max(1, count)
        curve.append({"epoch": epoch, "train_ce": train_loss, "val_ce": val_loss})
        print(f"P2.28 S0 ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_ep = epoch
            best_state = {k: v.detach().clone() for k, v in lin.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no valid checkpoint for S0")
    lin.load_state_dict(best_state)
    lin.eval()
    return lin, {"best_epoch": best_ep, "best_val_ce": best_val, "curve": curve, "epochs": EPOCHS, "init_seed": INIT_SEED, "loss_note": "position-level two-class CE (Bernoulli-equivalent of BCE)"}


def paired_position_f1(pred: set[tuple[int, int]], n: int, true: set[tuple[int, int]]) -> float:
    pp = np.zeros(n, dtype=bool)
    tt = np.zeros(n, dtype=bool)
    for i, j in pred:
        pp[i] = True
        pp[j] = True
    for i, j in true:
        tt[i] = True
        tt[j] = True
    tp = int((pp & tt).sum())
    fp = int((pp & ~tt).sum())
    fn = int((~pp & tt).sum())
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def evaluate_preds(preds: list[set[tuple[int, int]]], recs: list[dict]) -> dict:
    per = {key: [] for key in METRIC_OFFSETS}
    for pred, rec in zip(preds, recs):
        true = p25.normalize_pairs(rec["pairs"])
        f1, precision, recall = p25.prf(pred, true)
        n = len(rec["ids"])
        per["f1"].append(f1)
        per["precision"].append(precision)
        per["recall"].append(recall)
        per["paired_position_f1"].append(paired_position_f1(pred, n, true))
        per["pos_f1_macro"].append(p15.pos_f1(pred, n, true))
    metrics = {key: float(np.mean(values)) for key, values in per.items()}
    metrics["per_sequence"] = per
    return metrics


def report(metrics: dict, arm_index: int, draws: int) -> dict:
    out = {key: metrics[key] for key in METRIC_OFFSETS}
    for key, offset in METRIC_OFFSETS.items():
        out[key + "_ci95"] = p25.bootstrap_ci(metrics["per_sequence"][key], BOOTSTRAP_BASE + 10 * arm_index + offset, draws)
    return out


def decode_eff(eff: np.ndarray, threshold: float, decoder: str) -> set[tuple[int, int]]:
    if decoder == "greedy":
        idx = np.arange(eff.shape[0])
        legal = (idx[None, :] - idx[:, None]) >= 4
        pred = p25.normalize_pairs(p15.mutual_best(np.where(legal, eff, -1e9), threshold))
    elif decoder == "dp":
        pred = p25.normalize_pairs(p25.nussinov(np.where(eff > threshold, eff, -1e9)))
    elif decoder == "dp_nomask":
        pred = p25.normalize_pairs(p25.nussinov(eff))
    else:
        raise ValueError(decoder)
    return {(int(i), int(j)) for i, j in pred}


def select_threshold(eff_mats: list[np.ndarray], recs: list[dict], decoder: str) -> tuple[float, dict]:
    sweep = {}
    best_thr = None
    best_key = None
    for thr in THR_GRID:
        preds = [decode_eff(eff, thr, decoder) for eff in eff_mats]
        metrics = evaluate_preds(preds, recs)
        sweep[str(thr)] = {"val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"]}
        candidate_key = p26.key(metrics)
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            best_thr = thr
    return float(best_thr), sweep


def decorate(mat: np.ndarray, rec: dict, decoration: str | None) -> np.ndarray:
    if decoration == "softcomp_v3":
        return mat + p20.comp_bonus(rec["ids"], SOFT_BONUS_V3)
    if decoration == "hardcomp":
        return mat + p19.comp_mask(rec["ids"])
    if decoration == "softcomp_v7":
        return mat + p26.bonus_matrix(rec["ids"])
    return mat


def s0_preds(lin: nn.Module, hidden: list[np.ndarray], recs: list[dict], device: str) -> list[set[tuple[int, int]]]:
    preds = []
    with torch.no_grad():
        for h, rec in zip(hidden, recs):
            p = lin(torch.tensor(h, device=device)).argmax(-1).cpu().numpy()
            n = len(p)
            preds.append(p25.normalize_pairs([(i, j) for i in range(n) for j in range(i + 4, n) if p[i] == 1 and p[j] == 1]))
    return preds


def v8_eff(raw: np.ndarray, rec: dict, params: dict) -> tuple[np.ndarray, set[tuple[int, int]]]:
    bonus = p26.bonus_matrix(rec["ids"])
    pool = p25.candidate_pool(raw + bonus, K_POOL)
    return p26.decision_matrix(raw, bonus, rec["ids"], pool, **params), pool


def run_benchmark(ctx: dict) -> dict:
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json already exists; test150 was evaluated once already. Use a fresh output directory.")
    records = ctx["records"]
    hidden = ctx["hidden"]
    device = ctx["device"]
    draws = ctx["draws"]
    guard = ctx.get("guard")
    smoke = ctx["smoke"]
    d = hidden["avg4"]["train"][0].shape[1]

    def alive() -> None:
        if guard is not None:
            guard.verify_cuda_alive()

    scorers: dict[str, nn.Module] = {}
    training: dict[str, dict] = {}
    checkpoints = {
        "bilinear_avg4": out / "bilinear_avg4.pt",
        "bilinear_l15": out / "bilinear_l15.pt",
        "bilinear_nodist": out / "bilinear_nodist.pt",
        "xattn": out / "xattn.pt",
        "linear_probe": out / "linear_probe.pt",
    }

    alive()
    torch.manual_seed(INIT_SEED)
    net = p20.Bilinear(d).to(device)
    net, info = train_pair_scorer(net, hidden["avg4"]["train"], records["train"], hidden["avg4"]["val"], records["val"], device, 4, "bilinear_avg4")
    scorers["bilinear_avg4"] = net
    training["bilinear_avg4"] = info
    torch.save(net.state_dict(), checkpoints["bilinear_avg4"])

    alive()
    torch.manual_seed(INIT_SEED)
    net = p20.Bilinear(d).to(device)
    net, info = train_pair_scorer(net, hidden["l15"]["train"], records["train"], hidden["l15"]["val"], records["val"], device, 4, "bilinear_l15")
    scorers["bilinear_l15"] = net
    training["bilinear_l15"] = info
    torch.save(net.state_dict(), checkpoints["bilinear_l15"])

    alive()
    torch.manual_seed(INIT_SEED)
    net = BilinearNoDist(d).to(device)
    net, info = train_pair_scorer(net, hidden["avg4"]["train"], records["train"], hidden["avg4"]["val"], records["val"], device, 4, "bilinear_nodist")
    scorers["bilinear_nodist"] = net
    training["bilinear_nodist"] = info
    torch.save(net.state_dict(), checkpoints["bilinear_nodist"])

    alive()
    masks_tr = [p19.comp_mask(rec["ids"]) for rec in records["train"]]
    masks_val = [p19.comp_mask(rec["ids"]) for rec in records["val"]]
    torch.manual_seed(INIT_SEED)
    net = p19.XAttn(d).to(device)
    net, info = train_pair_scorer(net, hidden["avg4"]["train"], records["train"], hidden["avg4"]["val"], records["val"], device, 3, "xattn", masks_tr, masks_val)
    scorers["xattn"] = net
    training["xattn"] = info
    torch.save(net.state_dict(), checkpoints["xattn"])

    alive()
    lin, probe_info = train_linear_probe(hidden["avg4"]["train"], records["train"], hidden["avg4"]["val"], records["val"], device)
    training["linear_probe"] = probe_info
    torch.save(lin.state_dict(), checkpoints["linear_probe"])

    def raw_matrices(scorer_key: str, rep: str, split: str) -> list[np.ndarray]:
        net = ctx["v7_net"] if scorer_key == "v7" else scorers[scorer_key]
        matrices = []
        with torch.no_grad():
            for h, rec in zip(hidden[rep][split], records[split]):
                H = torch.tensor(h, device=device)
                if scorer_key == "v7":
                    mat = p25.score_all(net, H, rec["ids"], 0.0)
                else:
                    mat = net.score(H).float().cpu().numpy()
                scored = mat[mat > -1e8]
                if not np.isfinite(scored).all():
                    raise RuntimeError(f"non-finite scores from {scorer_key} on {split}")
                matrices.append(mat)
        return matrices

    val_raw = {
        ("bilinear_avg4", "avg4"): raw_matrices("bilinear_avg4", "avg4", "val"),
        ("bilinear_l15", "l15"): raw_matrices("bilinear_l15", "l15", "val"),
        ("bilinear_nodist", "avg4"): raw_matrices("bilinear_nodist", "avg4", "val"),
        ("xattn", "avg4"): raw_matrices("xattn", "avg4", "val"),
        ("v7", "avg4"): raw_matrices("v7", "avg4", "val"),
    }

    def eff_val(scorer_key: str, rep: str, decoration: str | None) -> list[np.ndarray]:
        return [decorate(mat, rec, decoration) for mat, rec in zip(val_raw[(scorer_key, rep)], records["val"])]

    arms: dict[str, dict] = {}

    def register(name: str, category: str, description: str, scorer_key: str | None, rep: str, decoration: str | None, decoder: str, training_info: dict | None, threshold: float | None = None, sweep: dict | None = None, params: dict | None = None, selection: str = "validation") -> None:
        arms[name] = {
            "category": category,
            "deployable": category == "deployable",
            "description": description,
            "scorer_key": scorer_key,
            "rep": rep,
            "decoration": decoration,
            "decoder": decoder,
            "training": training_info,
            "threshold": threshold,
            "threshold_sweep_val": sweep,
            "params": params,
            "selection": selection,
        }

    s0_val_preds = s0_preds(lin, hidden["avg4"]["val"], records["val"], device)
    register("S0_linear_position_probe", "constructive_lower_bound", "linear position probe; enumerate all legal pairs between predicted paired positions (crossings allowed); constructive lower bound, not a deployable structure predictor", None, "avg4", None, "s0", training["linear_probe"])

    bil_val = eff_val("bilinear_avg4", "avg4", None)
    thr, sweep = select_threshold(bil_val, records["val"], "greedy")
    register("S1_bilinear_greedy", "deployable", "bilinear + distance prior + mutual-best greedy", "bilinear_avg4", "avg4", None, "greedy", training["bilinear_avg4"], thr, sweep)
    thr_s2, sweep_s2 = select_threshold(bil_val, records["val"], "dp")
    register("S2_bilinear_DP", "deployable", "bilinear + distance prior + Nussinov DP", "bilinear_avg4", "avg4", None, "dp", training["bilinear_avg4"], thr_s2, sweep_s2)

    v2_val = eff_val("xattn", "avg4", "hardcomp")
    thr, sweep = select_threshold(v2_val, records["val"], "dp")
    register("v2_xattn_hardcomp_DP", "deployable", "cross-attention + hard complementarity mask + DP", "xattn", "avg4", "hardcomp", "dp", training["xattn"], thr, sweep)

    v3_val = eff_val("bilinear_avg4", "avg4", "softcomp_v3")
    thr, sweep = select_threshold(v3_val, records["val"], "dp")
    register("v3_full", "deployable", "bilinear + soft complementarity (1.0) + four-layer average + distance prior + val-threshold DP", "bilinear_avg4", "avg4", "softcomp_v3", "dp", training["bilinear_avg4"], thr, sweep)
    register("v3_minus_softcomp", "deployable", "v3 without soft complementarity; identical to S2_bilinear_DP by construction under the unified protocol", "bilinear_avg4", "avg4", None, "dp", training["bilinear_avg4"], thr_s2, sweep_s2)

    l15_val = eff_val("bilinear_l15", "l15", "softcomp_v3")
    thr, sweep = select_threshold(l15_val, records["val"], "dp")
    register("v3_minus_multilayer_L15", "deployable", "v3 on L15 single layer instead of four-layer average", "bilinear_l15", "l15", "softcomp_v3", "dp", training["bilinear_l15"], thr, sweep)

    nodist_val = eff_val("bilinear_nodist", "avg4", "softcomp_v3")
    thr, sweep = select_threshold(nodist_val, records["val"], "dp")
    register("v3_minus_distance", "deployable", "v3 without distance embedding", "bilinear_nodist", "avg4", "softcomp_v3", "dp", training["bilinear_nodist"], thr, sweep)

    register("v3_minus_threshold0", "deployable", "v3 with DP threshold fixed at 0 (no selection)", "bilinear_avg4", "avg4", "softcomp_v3", "dp", training["bilinear_avg4"], 0.0, None, selection="fixed_by_definition")

    thrB = float(ctx["thrB"])
    register("v7_jointmlp_armB_frozen", "deployable", "frozen P2.24 JointMLP armB: raw + 0.5 soft bonus, mask(>thrB) + DP", "v7", "avg4", "softcomp_v7", "dp", {"frozen_from": "P2_24_solver_v7/jointmlp_best.pt"}, thrB, None, selection="frozen(P2.24 validation)")

    v8_params = ctx["v8_params"]
    register("v8_calibrated_frozen", "deployable", "frozen P2.26 calibration (temperature/length/distance) on top-10 v7-armB candidate pool + DP", "v7", "avg4", None, "dp_nomask", {"frozen_from": "P2_26_solver_v8/solver_v8_calibration.json"}, None, None, params=v8_params, selection="frozen(P2.26 validation)")

    val_metrics = {}
    for name, spec in arms.items():
        if spec["decoder"] == "s0":
            preds = s0_val_preds
        elif spec["decoder"] == "dp_nomask":
            preds = []
            for mat, rec in zip(val_raw[("v7", "avg4")], records["val"]):
                eff, _ = v8_eff(mat, rec, spec["params"])
                preds.append(decode_eff(eff, 0.0, "dp_nomask"))
        else:
            effs = eff_val(spec["scorer_key"], spec["rep"], spec["decoration"])
            preds = [decode_eff(eff, spec["threshold"], spec["decoder"]) for eff in effs]
        val_metrics[name] = evaluate_preds(preds, records["val"])

    freeze = {
        "protocol": "P2.28",
        "split_seed": SPLIT_SEED,
        "init_seed": INIT_SEED,
        "epochs": EPOCHS,
        "thr_grid": THR_GRID,
        "splits": {split: split_signature(recs) for split, recs in records.items()},
        "arms": {
            name: {
                "best_epoch": spec["training"].get("best_epoch") if spec["training"] else None,
                "decoder": spec["decoder"],
                "threshold": spec["threshold"],
                "params": spec["params"],
            }
            for name, spec in arms.items()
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
    test_raw = {
        ("bilinear_avg4", "avg4"): raw_matrices("bilinear_avg4", "avg4", "test"),
        ("bilinear_l15", "l15"): raw_matrices("bilinear_l15", "l15", "test"),
        ("bilinear_nodist", "avg4"): raw_matrices("bilinear_nodist", "avg4", "test"),
        ("xattn", "avg4"): raw_matrices("xattn", "avg4", "test"),
        ("v7", "avg4"): raw_matrices("v7", "avg4", "test"),
    }
    test_metrics = {}
    test_preds = {}
    test_pools = {}
    for name, spec in arms.items():
        if spec["decoder"] == "s0":
            preds = s0_preds(lin, hidden["avg4"]["test"], records["test"], device)
        elif spec["decoder"] == "dp_nomask":
            preds = []
            pools = []
            for mat, rec in zip(test_raw[("v7", "avg4")], records["test"]):
                eff, pool = v8_eff(mat, rec, spec["params"])
                preds.append(decode_eff(eff, 0.0, "dp_nomask"))
                pools.append(pool)
            test_pools[name] = pools
        else:
            effs = [decorate(mat, rec, spec["decoration"]) for mat, rec in zip(test_raw[(spec["scorer_key"], spec["rep"])], records["test"])]
            preds = [decode_eff(eff, spec["threshold"], spec["decoder"]) for eff in effs]
        test_preds[name] = preds
        test_metrics[name] = evaluate_preds(preds, records["test"])

    prediction_path = out / "predictions.jsonl"
    with prediction_path.open("w") as handle:
        for name in ARM_ORDER:
            spec = arms[name]
            per = test_metrics[name]["per_sequence"]
            for idx, rec in enumerate(records["test"]):
                row = {
                    "arm": name,
                    "category": spec["category"],
                    "index": idx,
                    "n": len(rec["ids"]),
                    "ids": rec["ids"],
                    "true": sorted(p25.normalize_pairs(rec["pairs"])),
                    "pred": sorted(test_preds[name][idx]),
                    "f1": per["f1"][idx],
                    "precision": per["precision"][idx],
                    "recall": per["recall"][idx],
                    "paired_position_f1": per["paired_position_f1"][idx],
                    "pos_f1_macro": per["pos_f1_macro"][idx],
                }
                if name in test_pools:
                    row["candidate"] = sorted(test_pools[name][idx])
                handle.write(json.dumps(row) + "\n")

    v7_reproduction = None
    if not smoke and ctx.get("v7_reference") is not None:
        stored = float(ctx["v7_reference"]["f1"])
        reproduced = test_metrics["v7_jointmlp_armB_frozen"]["f1"]
        v7_reproduction = {"stored_f1": stored, "reproduced_f1": reproduced, "delta": reproduced - stored}
        if abs(reproduced - stored) > 0.01:
            raise RuntimeError(f"v7 armB reproduction gate failed: stored={stored} reproduced={reproduced}")

    summary_arms = {}
    for name in ARM_ORDER:
        spec = arms[name]
        arm_index = ARM_ORDER.index(name)
        summary_arms[name] = {
            "category": spec["category"],
            "deployable": spec["deployable"],
            "description": spec["description"],
            "training": spec["training"],
            "decision": {
                "decoder": spec["decoder"],
                "threshold": spec["threshold"],
                "params": spec["params"],
                "threshold_sweep_val": spec["threshold_sweep_val"],
                "selected_on": spec["selection"],
            },
            "validation": report(val_metrics[name], arm_index, draws),
            "test150": report(test_metrics[name], arm_index, draws),
        }
    ranking = sorted(
        [name for name in ARM_ORDER if arms[name]["deployable"]],
        key=lambda name: (test_metrics[name]["f1"], test_metrics[name]["precision"]),
        reverse=True,
    )
    summary = {
        "protocol": "P2.28 unified solver benchmark; seed-17 900/100 split, test[:150]; frozen 650M s17 four-layer average (+L15 ablation); all new arms share init seed 2801 and 3 epochs; validation-BCE epoch selection; validation-only threshold selection; all arms frozen before a single test150 evaluation",
        "smoke": smoke,
        "split": {"seed": SPLIT_SEED, "n_train": len(records["train"]), "n_val": len(records["val"]), "n_test": len(records["test"])},
        "representation": {"model": ctx["model_name"], "layers": ctx["reps"], "encoder_weight_sha256": ctx["weight_sha"]},
        "training_protocol": {"init_seed": INIT_SEED, "val_neg_seed": VAL_NEG_SEED, "epochs": EPOCHS, "lr": LR, "weight_decay": WD, "thr_grid": THR_GRID, "tie_break": "(val pair-F1, val precision), then smaller threshold"},
        "arms": summary_arms,
        "oracle_by_construction": {"pair_f1": 1.0, "precision": 1.0, "recall": 1.0, "note": "pred=true by construction; not a deployable method; excluded from ranking"},
        "deployable_ranking": ranking,
        "equivalence_notes": [
            "S2_bilinear_DP and v3_minus_softcomp share scorer, threshold and readout under the unified protocol; identical by construction",
            "S0_linear_position_probe is a constructive lower bound (crossing pairs allowed), excluded from the deployable ranking",
        ],
        "v7_reproduction": v7_reproduction,
        "gates": {"gpu_required": not smoke, "validation_only_selection": True, "freeze_before_test": True, "test_evaluated_once": True, "smoke": smoke},
        "created_unix": time.time(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    provenance = dict(ctx["prov_inputs"])
    provenance.update({
        "protocol": "P2.28",
        "smoke": smoke,
        "split": {
            "seed": SPLIT_SEED,
            "signatures": {split: {"n": len(recs), "sha256": split_signature(recs)} for split, recs in records.items()},
        },
        "representation": {"model": ctx["model_name"], "layers": ctx["reps"], "encoder_weight_sha256": ctx["weight_sha"], "maxnt": p25.MAXNT},
        "training": {"init_seed": INIT_SEED, "val_neg_seed": VAL_NEG_SEED, "epochs": EPOCHS, "lr": LR, "weight_decay": WD},
        "arms": {
            name: {
                "best_epoch": arms[name]["training"].get("best_epoch") if arms[name]["training"] else None,
                "threshold": arms[name]["threshold"],
                "params": arms[name]["params"],
                "checkpoint_sha256": (
                    sha256_file(checkpoints["linear_probe" if arms[name]["decoder"] == "s0" else arms[name]["scorer_key"]])
                    if (arms[name]["decoder"] == "s0" or arms[name]["scorer_key"] in checkpoints)
                    else None
                ),
            }
            for name in ARM_ORDER
        },
        "freeze_manifest_sha256": sha256_file(freeze_path),
        "created_unix": time.time(),
    })
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1))
    print("P2_28_DONE", json.dumps({"ranking": ranking, "top_f1": test_metrics[ranking[0]]["f1"]}), flush=True)
    return summary


def code_hashes() -> dict:
    modules = [sys.modules[__name__], p25, p26, p15, p19, p20, probe_mod, census_mod]
    return {str(Path(mod.__file__).resolve()): sha256_file(Path(mod.__file__).resolve()) for mod in modules}


def run_real(args: argparse.Namespace) -> None:
    out = args.out or OUT
    guard = census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    required = [p25.BPRNA, p25.WEIGHTS, p25.V7_DIR / "jointmlp_best.pt", p25.V7_DIR / "solver_v7.json", V8_JSON]
    for path in required:
        if not path.exists():
            raise RuntimeError(f"required input missing: {path}")

    train_pool, test_pool = p25.load_records()
    trn, val, te = build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"unexpected split sizes: {len(trn)}/{len(val)}/{len(te)}")
    records = {"train": trn, "val": val, "test": te}

    ckpt_path = encoder_ckpt_path(p25.WEIGHTS)
    weight_sha = sha256_file(ckpt_path)
    model, checkpoint = probe_mod.load_encoder(str(p25.WEIGHTS))
    model = model.to(args.device).half().eval()
    n_layers = int(checkpoint["cfg"]["arch"]["n_layers"])
    reps = {"avg4": [n_layers // 3, n_layers // 2, (2 * n_layers) // 3, n_layers - 1], "l15": [15]}
    hidden = load_or_extract_hidden(
        out, records, reps, weight_sha, "RNA-Sc-650M_s17",
        lambda rep, rec: p25.collect_hidden(model, [rec], reps[rep], args.device)[0],
    )
    d = hidden["avg4"]["train"][0].shape[1]
    del model
    torch.cuda.empty_cache()

    v7_net = p25.JointMLP(d).to(args.device)
    v7_net.load_state_dict(torch.load(p25.V7_DIR / "jointmlp_best.pt", map_location=args.device))
    v7_net.eval()
    v7_json = json.loads((p25.V7_DIR / "solver_v7.json").read_text())
    v8_json = json.loads(V8_JSON.read_text())
    if "thrB" not in v7_json or "selected_params" not in v8_json:
        raise RuntimeError("frozen v7/v8 artifacts missing thrB/selected_params")

    prov_inputs = {
        "data": {"path": str(p25.BPRNA), "sha256": sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "checkpoint_path": str(ckpt_path), "sha256": weight_sha},
        "frozen_inputs": {
            "v7_checkpoint": {"path": str(p25.V7_DIR / "jointmlp_best.pt"), "sha256": sha256_file(p25.V7_DIR / "jointmlp_best.pt")},
            "v7_json": {"path": str(p25.V7_DIR / "solver_v7.json"), "sha256": sha256_file(p25.V7_DIR / "solver_v7.json")},
            "v8_json": {"path": str(V8_JSON), "sha256": sha256_file(V8_JSON)},
        },
        "code": code_hashes(),
        "device": args.device,
        "torch_version": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0),
    }
    ctx = {
        "out": out, "records": records, "hidden": hidden, "device": args.device,
        "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
        "v7_net": v7_net, "thrB": float(v7_json["thrB"]), "v8_params": v8_json["selected_params"],
        "v7_reference": v7_json["armB_joint_softcomp_test150"],
        "model_name": "RNA-Sc-650M_s17", "reps": reps, "weight_sha": weight_sha,
        "prov_inputs": prov_inputs,
    }
    run_benchmark(ctx)


def make_synthetic(n_seqs: int, d: int, rng: random.Random, np_rng: np.random.Generator) -> tuple[list[dict], dict[str, np.ndarray]]:
    recs = []
    hmap = {}
    for _ in range(n_seqs):
        n = rng.randint(16, 48)
        H = np_rng.standard_normal((n, d)).astype(np.float32)
        W0 = np_rng.standard_normal((d, d)) * 0.3
        S = H @ W0 @ H.T
        cands = sorted(((float(S[i, j]), i, j) for i in range(n) for j in range(i + 4, n)), reverse=True)
        pairs: list[tuple[int, int]] = []
        if rng.random() >= 0.05:
            used: set[int] = set()
            for value, i, j in cands:
                if len(pairs) >= max(1, n // 5):
                    break
                if value <= 0 or i in used or j in used:
                    continue
                if all(not (a < i < b < j or i < a < j < b) for a, b in pairs):
                    pairs.append((i, j))
                    used.update((i, j))
        rec = {"ids": [rng.randrange(4) for _ in range(n)], "pairs": pairs}
        recs.append(rec)
        hmap[record_signature(rec)] = H
    return recs, hmap


def run_smoke(args: argparse.Namespace) -> None:
    out = args.out or Path.cwd() / "p2_28_smoke_out"
    if out.resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real benchmark output directory")
    device = "cpu"
    d = 16
    rng = random.Random(SPLIT_SEED)
    np_rng = np.random.default_rng(SPLIT_SEED)
    train_pool, hmap_tr = make_synthetic(40, d, rng, np_rng)
    test_pool, hmap_te = make_synthetic(8, d, rng, np_rng)
    hmap = {**hmap_tr, **hmap_te}
    trn, val, te = build_split(train_pool, test_pool, n_total=30, n_val=6, n_test=6)
    if len(trn) != 24 or len(val) != 6 or len(te) != 6:
        raise RuntimeError("smoke split sizes unexpected")
    records = {"train": trn, "val": val, "test": te}
    reps = {"avg4": [2, 4, 6, 7], "l15": [7]}
    weight_sha = "synthetic-smoke"

    def extract(rep: str, rec: dict) -> np.ndarray:
        H = hmap[record_signature(rec)]
        return H.copy() if rep == "avg4" else np.ascontiguousarray(H[:, ::-1])

    hidden = load_or_extract_hidden(out, records, reps, weight_sha, "synthetic-smoke-encoder", extract)
    torch.manual_seed(INIT_SEED)
    v7_net = p25.JointMLP(d).to(device)
    v7_net.eval()
    v8_params = {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}
    prov_inputs = {
        "data": {"source": "synthetic-smoke", "seed": SPLIT_SEED},
        "encoder": {"name": "synthetic-smoke-encoder", "sha256": weight_sha},
        "frozen_inputs": {"v7_checkpoint": "synthetic-untrained-JointMLP", "v8_params": "synthetic-fixed"},
        "code": code_hashes(),
        "device": device,
        "torch_version": torch.__version__,
    }
    ctx = {
        "out": out, "records": records, "hidden": hidden, "device": device,
        "draws": min(args.bootstrap_draws, 200), "guard": None, "smoke": True,
        "v7_net": v7_net, "thrB": 0.5, "v8_params": v8_params,
        "v7_reference": None,
        "model_name": "synthetic-smoke-encoder", "reps": reps, "weight_sha": weight_sha,
        "prov_inputs": prov_inputs,
    }
    run_benchmark(ctx)

    for rec in records["test"]:
        if not rec["pairs"]:
            continue
        n = len(rec["ids"])
        eff = np.full((n, n), -1e9)
        for i in range(n):
            for j in range(i + 4, n):
                eff[i, j] = 0.0
        for i, j in rec["pairs"]:
            eff[i, j] = 2.0
        pred = decode_eff(eff, 0.5, "dp")
        f1 = p25.prf(pred, p25.normalize_pairs(rec["pairs"]))[0]
        if f1 != 1.0:
            raise RuntimeError(f"smoke DP readout sanity failed: F1={f1}")
    print("SMOKE_CHECK dp_readout_recovers_true_matching PASS", flush=True)

    try:
        run_benchmark(ctx)
    except RuntimeError as exc:
        assert "summary.json already exists" in str(exc)
        print("SMOKE_GATE test_once_refusal PASS", flush=True)
    else:
        raise RuntimeError("smoke gate failed: re-evaluation was not refused")

    manifest_path = out / "hidden_cache" / "manifest.json"
    original = manifest_path.read_text()
    tampered = json.loads(original)
    tampered["encoder_weight_sha256"] = "tampered"
    manifest_path.write_text(json.dumps(tampered))
    try:
        load_or_extract_hidden(out, records, reps, weight_sha, "synthetic-smoke-encoder", extract)
    except RuntimeError as exc:
        assert "manifest mismatch" in str(exc)
        print("SMOKE_GATE cache_manifest_mismatch PASS", flush=True)
    else:
        raise RuntimeError("smoke gate failed: stale cache was not refused")
    finally:
        manifest_path.write_text(original)

    summary_path = out / "summary.json"
    summary_backup = summary_path.read_text()
    summary_path.unlink()
    freeze_path = out / "freeze_manifest.json"
    freeze_original = freeze_path.read_text()
    tampered_freeze = json.loads(freeze_original)
    tampered_freeze["arms"]["v3_full"]["threshold"] = 99.0
    freeze_path.write_text(json.dumps(tampered_freeze))
    try:
        run_benchmark(ctx)
    except RuntimeError as exc:
        assert "freeze manifest mismatch" in str(exc)
        print("SMOKE_GATE freeze_manifest_mismatch PASS", flush=True)
    else:
        raise RuntimeError("smoke gate failed: mismatched freeze was not refused")
    finally:
        freeze_path.write_text(freeze_original)
        summary_path.write_text(summary_backup)

    print("P2_28_SMOKE_OK", json.dumps({"out": str(out)}), flush=True)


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