from __future__ import annotations

"""P2.25 candidate-pool ceiling for the converged P2.24 scorer.

This script intentionally does not train a new scorer. It reuses the frozen
RNA-Sc-650M_s17 representation and the saved P2.24 JointMLP checkpoint, then
measures how the top-K candidate pool changes candidate recall, the oracle
ceiling, and the frozen v7 Nussinov readout. Run on a GPU after the active
650M training jobs release the device.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "code_git"))
from rna_sc.probe import load_encoder  # noqa: E402


BASE = Path(__file__).resolve().parent.parent / "workspace"
BPRNA = BASE / "data" / "bpRNA_parsed.parquet"
WEIGHTS = BASE / "weights" / "RNA-Sc-650M_s17"
V7_DIR = BASE / "results" / "P2_24_solver_v7"
OUT = BASE / "results" / "P2_25_candidate_recall"
ALPHABET = "ACGU"
COMP = {0: {3}, 1: {2}, 2: {1, 3}, 3: {0, 2}}  # ACGU, AU/CG/GU in both directions
MAXNT = 256


def encode(seq: str) -> list[int]:
    return [ALPHABET.index(b) for b in seq.upper().replace("T", "U") if b in ALPHABET][:MAXNT]


def load_records() -> tuple[list[dict], list[dict]]:
    table = pq.read_table(BPRNA).to_pydict()
    train, test = [], []
    for i, split in enumerate(table["split"]):
        ids = encode(table["seq"][i])
        if len(ids) < 8:
            continue
        pairs = [(a - 1, b - 1) for a, b in table["pairs"][i] if a <= len(ids) and b <= len(ids)]
        rec = {"ids": ids, "pairs": pairs}
        (train if split == "train" else test).append(rec)
    return train, test


@torch.no_grad()
def collect_hidden(model, records: list[dict], layers: list[int], device: str) -> list[np.ndarray]:
    hidden = []
    for rec in records:
        x = torch.tensor([rec["ids"]], device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            output = model(x, return_all_hiddens=True)
        hidden.append(torch.stack([output[2][layer][0] for layer in layers]).mean(0).float().cpu().numpy())
    return hidden


class JointMLP(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1 + 8, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def pair_features(hidden: torch.Tensor, ids: list[int], pairs: list[tuple[int, int]]) -> torch.Tensor:
    n = hidden.shape[0]
    ii = torch.tensor([pair[0] for pair in pairs], device=hidden.device)
    jj = torch.tensor([pair[1] for pair in pairs], device=hidden.device)
    distance = (jj - ii).float().abs() / max(1, n)
    token_ids = torch.tensor(ids, device=hidden.device)
    left = torch.nn.functional.one_hot(token_ids[ii], 4).float()
    right = torch.nn.functional.one_hot(token_ids[jj], 4).float()
    return torch.cat([hidden[ii], hidden[jj], distance.unsqueeze(1), left, right], dim=1)


def soft_complementarity(ids: list[int], pairs: list[tuple[int, int]], weight: float = 0.5) -> np.ndarray:
    bonus = np.zeros(len(pairs), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        if ids[j] in COMP.get(ids[i], set()):
            bonus[k] = weight
    return bonus


@torch.no_grad()
def score_all(net: JointMLP, hidden: torch.Tensor, ids: list[int], bonus: float, batch_size: int = 8192) -> np.ndarray:
    n = hidden.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 4, n)]
    scores = np.full((n, n), -1e9, dtype=np.float32)
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        features = pair_features(hidden, ids, chunk)
        values = net(features).squeeze(-1).float().cpu().numpy()
        if bonus:
            values = values + soft_complementarity(ids, chunk, bonus)
        for (i, j), value in zip(chunk, values):
            scores[i, j] = value
    return scores


def nussinov(scores: np.ndarray, min_loop: int = 3) -> list[tuple[int, int]]:
    n = scores.shape[0]
    dp = np.zeros((n, n), dtype=np.float32)
    trace = np.zeros((n, n), dtype=np.int32)
    for length in range(min_loop + 2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            best = dp[i, j - 1]
            choice = 0
            value = dp[i + 1, j]
            if value > best:
                best, choice = value, 1
            value = dp[i + 1, j - 1] + scores[i, j]
            if value > best:
                best, choice = value, 2
            if j - i >= 2:
                split_values = dp[i, i + 1 : j] + dp[i + 2 : j + 1, j]
                split = int(np.argmax(split_values))
                value = split_values[split]
                if value > best:
                    best, choice = value, 3 + i + 1 + split
            dp[i, j] = best
            trace[i, j] = choice
    pairs = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        choice = trace[i, j]
        if choice == 0:
            stack.append((i, j - 1))
        elif choice == 1:
            stack.append((i + 1, j))
        elif choice == 2:
            pairs.append((i, j))
            stack.append((i + 1, j - 1))
        else:
            split = choice - 3
            stack.append((i, split))
            stack.append((split + 1, j))
    return pairs


def normalize_pairs(pairs: list[tuple[int, int]]) -> set[tuple[int, int]]:
    return {tuple(sorted((i, j))) for i, j in pairs if i != j}


def prf(pred: set[tuple[int, int]], true: set[tuple[int, int]]) -> tuple[float, float, float]:
    tp = len(pred & true)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * tp / (len(pred) + len(true)) if pred or true else 0.0
    return f1, precision, recall


def candidate_pool(scores: np.ndarray, k: int | None) -> set[tuple[int, int]]:
    n = scores.shape[0]
    per_position: list[list[tuple[float, int, int]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 4, n):
            value = float(scores[i, j])
            per_position[i].append((value, i, j))
            per_position[j].append((value, i, j))
    pool: set[tuple[int, int]] = set()
    for entries in per_position:
        entries.sort(key=lambda item: item[0], reverse=True)
        selected = entries if k is None else entries[:k]
        pool.update((i, j) for _, i, j in selected)
    return pool


def bootstrap_ci(values: list[float], seed: int, draws: int = 2000) -> list[float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(array), size=(draws, len(array)))
    estimates = array[indices].mean(axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--test-n", type=int, default=150)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    train, test = load_records()
    test = test[: args.test_n]
    model, checkpoint = load_encoder(str(WEIGHTS))
    model = model.to(args.device).half().eval()
    n_layers = int(checkpoint["cfg"]["arch"]["n_layers"])
    layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3, n_layers - 1]
    hidden = collect_hidden(model, test, layers, args.device)
    hidden_dim = hidden[0].shape[1]
    del model
    torch.cuda.empty_cache()

    net = JointMLP(hidden_dim).to(args.device)
    state = torch.load(V7_DIR / "jointmlp_best.pt", map_location=args.device)
    net.load_state_dict(state)
    net.eval()
    with open(V7_DIR / "solver_v7.json") as handle:
        v7 = json.load(handle)
    threshold = float(v7["thrB"])
    bonus = 0.5

    scores = []
    true_pairs = []
    for h, rec in zip(hidden, test):
        scores.append(score_all(net, torch.tensor(h, device=args.device), rec["ids"], bonus))
        true_pairs.append(normalize_pairs(rec["pairs"]))

    ks: list[tuple[str, int | None]] = [("1", 1), ("5", 5), ("10", 10), ("20", 20), ("50", 50), ("all", None)]
    rows = []
    for label, k in ks:
        candidate_recalls = []
        candidate_recalls_all = []
        oracle_f1s = []
        oracle_f1s_all = []
        actual_f1s = []
        actual_precs = []
        actual_recs = []
        pool_sizes = []
        eligible_counts = []
        ineligible_counts = []
        for score, rec, truth in zip(scores, test, true_pairs):
            eligible = {pair for pair in truth if pair[1] - pair[0] >= 4}
            ineligible = truth - eligible
            pool = candidate_pool(score, k)
            candidate_recalls.append(len(pool & eligible) / len(eligible) if eligible else 0.0)
            candidate_recalls_all.append(len(pool & truth) / len(truth) if truth else 0.0)
            oracle_f1s.append(prf(pool & eligible, eligible)[0])
            oracle_f1s_all.append(prf(pool & truth, truth)[0])
            masked = np.full_like(score, -1e9)
            for i, j in pool:
                masked[i, j] = score[i, j]
            predicted = normalize_pairs(nussinov(np.where(masked > threshold, masked, -1e9)))
            f1, precision, recall = prf(predicted, truth)
            actual_f1s.append(f1)
            actual_precs.append(precision)
            actual_recs.append(recall)
            pool_sizes.append(len(pool))
            eligible_counts.append(len(eligible))
            ineligible_counts.append(len(ineligible))
        rows.append({
            "K": label,
            "n_sequences": len(test),
            "mean_pool_size": float(np.mean(pool_sizes)),
            "mean_eligible_true_pairs": float(np.mean(eligible_counts)),
            "mean_ineligible_short_pairs": float(np.mean(ineligible_counts)),
            "candidate_recall_eligible": float(np.mean(candidate_recalls)),
            "candidate_recall_eligible_ci95": bootstrap_ci(candidate_recalls, 1701, args.bootstrap_draws),
            "candidate_recall_all": float(np.mean(candidate_recalls_all)),
            "candidate_set_oracle_f1_eligible": float(np.mean(oracle_f1s)),
            "candidate_set_oracle_f1_eligible_ci95": bootstrap_ci(oracle_f1s, 1702, args.bootstrap_draws),
            "candidate_set_oracle_f1_all": float(np.mean(oracle_f1s_all)),
            "actual_v7_armB_f1": float(np.mean(actual_f1s)),
            "actual_v7_armB_f1_ci95": bootstrap_ci(actual_f1s, 1703, args.bootstrap_draws),
            "actual_v7_armB_precision": float(np.mean(actual_precs)),
            "actual_v7_armB_recall": float(np.mean(actual_recs)),
        })
    output = {
        "protocol": "P2.25; bpRNA test[:150], same four-layer hidden-state average and P2.24 JointMLP checkpoint",
        "candidate_pool": "top-K per position, unordered union of both endpoints, legal distance >=4",
        "threshold": threshold,
        "soft_complementarity_bonus": bonus,
        "v7_reference": {"armB_f1": v7["armB_joint_softcomp_test150"]["f1"], "armB_precision": v7["armB_joint_softcomp_test150"]["prec"], "armB_recall": v7["armB_joint_softcomp_test150"]["rec"]},
        "results": rows,
        "created_unix": time.time(),
    }
    with open(OUT / "candidate_recall.json", "w") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
