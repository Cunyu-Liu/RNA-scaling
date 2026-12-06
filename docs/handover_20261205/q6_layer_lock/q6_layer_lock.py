#!/usr/bin/env python3
"""Q6 layer-lock reanalysis for the recovered family split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import rna_sc.probe as P
from rna_sc.census import GPUGuard
from rna_sc.probe import LinearProbe, load_encoder


RECOVERED = (
    "/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/"
    "data/release22_split_8080_recovered.parquet"
)


def macro_f1(pred: torch.Tensor, truth: torch.Tensor, n_classes: int) -> float:
    return float(P._macro_f1(pred, truth, n_classes))


def stratified_halves(labels: np.ndarray, seed: int) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(seed)
    selection: list[int] = []
    locked: list[int] = []
    singletons: list[int] = []
    for cls in sorted(np.unique(labels).tolist()):
        idx = np.flatnonzero(labels == cls).astype(int)
        rng.shuffle(idx)
        if len(idx) == 1:
            selection.append(int(idx[0]))
            singletons.append(int(cls))
            continue
        cut = len(idx) // 2
        selection.extend(idx[:cut].tolist())
        locked.extend(idx[cut:].tolist())
    selection.sort()
    locked.sort()
    return selection, locked, singletons


def indices_digest(test_idx: list[int], selection: list[int], locked: list[int]) -> str:
    payload = json.dumps(
        {"test": test_idx, "selection": selection, "locked": locked},
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def fit_and_score(
    x_train: torch.Tensor,
    y_train: list[int],
    x_selection: torch.Tensor,
    y_selection: list[int],
    x_locked: torch.Tensor,
    y_locked: list[int],
    n_classes: int,
    device: str,
    epochs: int,
    layer_seed: int,
) -> dict[str, Any]:
    torch.manual_seed(layer_seed)
    probe = LinearProbe(x_train.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
    xtr = x_train.to(device).float()
    xsel = x_selection.to(device).float()
    xlock = x_locked.to(device).float()
    ytr = torch.tensor(y_train, device=device)
    ysel = torch.tensor(y_selection, device=device)
    ylock = torch.tensor(y_locked, device=device)

    for _ in range(epochs):
        perm = torch.randperm(len(xtr), device=device)
        for start in range(0, len(xtr), 256):
            idx = perm[start : start + 256]
            loss = F.cross_entropy(probe(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    with torch.no_grad():
        psel = probe(xsel).argmax(-1)
        plock = probe(xlock).argmax(-1)
    yfull = torch.cat([ysel, ylock])
    pfull = torch.cat([psel, plock])
    return {
        "f1_selection": macro_f1(psel, ysel, n_classes),
        "f1_locked": macro_f1(plock, ylock, n_classes),
        "f1_full": macro_f1(pfull, yfull, n_classes),
        "pred_selection": psel.detach().cpu().tolist(),
        "pred_locked": plock.detach().cpu().tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--n-val-pool", type=int, default=30000)
    ap.add_argument("--n-test-pool", type=int, default=6000)
    ap.add_argument("--n-val-subset", type=int, default=20000)
    ap.add_argument("--n-test-subset", type=int, default=4000)
    ap.add_argument("--batch-nt", type=int, default=2048)
    ap.add_argument("--selection-seed", type=int, default=61206)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = f"cuda:{args.device}"
    GPUGuard(dev).check()
    P.SPLIT_8080 = RECOVERED
    import rna_sc.config as C

    C.SPLIT_8080 = RECOVERED

    model, ck = load_encoder(args.run_dir)
    model = model.to(dev)
    n_layers = ck["cfg"]["arch"]["n_layers"]
    x_val, y_val_raw = P.collect_states(
        model, dev, "family_validation", args.n_val_pool, n_layers, batch_nt=args.batch_nt
    )
    x_test, y_test_raw = P.collect_states(
        model, dev, "family_test", args.n_test_pool, n_layers, batch_nt=args.batch_nt
    )
    classes = sorted(set(y_val_raw) | set(y_test_raw))
    class_to_id = {c: i for i, c in enumerate(classes)}
    y_val = np.asarray([class_to_id[c] for c in y_val_raw], dtype=np.int64)
    y_test = np.asarray([class_to_id[c] for c in y_test_raw], dtype=np.int64)
    n_classes = len(classes)

    rows: list[dict[str, Any]] = []
    for data_seed in (17, 29):
        val_rng = random.Random(data_seed)
        test_rng = random.Random(data_seed + 1000)
        val_idx = val_rng.sample(range(len(y_val)), args.n_val_subset)
        test_idx = test_rng.sample(range(len(y_test)), args.n_test_subset)
        y_val_s = y_val[val_idx].tolist()
        y_test_s = y_test[test_idx]
        selection, locked, singleton_classes = stratified_halves(y_test_s, args.selection_seed + data_seed)
        digest = indices_digest(test_idx, selection, locked)
        y_selection = y_test_s[selection].tolist()
        y_locked = y_test_s[locked].tolist()
        y_full = y_selection + y_locked
        test_idx_selection = [test_idx[i] for i in selection]
        test_idx_locked = [test_idx[i] for i in locked]

        for probe_seed in (17, 29, 43, 61, 79):
            layer_rows: list[dict[str, Any]] = []
            for layer in range(n_layers):
                result = fit_and_score(
                    x_val[layer][val_idx],
                    y_val_s,
                    x_test[layer][test_idx_selection],
                    y_selection,
                    x_test[layer][test_idx_locked],
                    y_locked,
                    n_classes,
                    dev,
                    epochs=8,
                    layer_seed=probe_seed + layer,
                )
                layer_rows.append({"layer": layer, **result})
            chosen = max(layer_rows, key=lambda r: r["f1_selection"])
            best_full = max(layer_rows, key=lambda r: r["f1_full"])
            rows.append(
                {
                    "data_seed": data_seed,
                    "probe_seed": probe_seed,
                    "indices_sha256": digest,
                    "test_indices": test_idx,
                    "selection_indices": selection,
                    "locked_indices": locked,
                    "singleton_classes_assigned_to_selection": singleton_classes,
                    "selection_layer": chosen["layer"],
                    "selection_f1": round(chosen["f1_selection"], 6),
                    "locked_f1_at_selection_layer": round(chosen["f1_locked"], 6),
                    "full_f1_at_selection_layer": round(chosen["f1_full"], 6),
                    "best_full_layer": best_full["layer"],
                    "best_full_f1": round(best_full["f1_full"], 6),
                    "locked_f1_at_best_full_layer": round(best_full["f1_locked"], 6),
                    "selection_true": y_selection,
                    "selection_pred_at_selection_layer": chosen["pred_selection"],
                    "locked_true": y_locked,
                    "locked_pred_at_selection_layer": chosen["pred_locked"],
                    "full_true": y_full,
                    "full_pred_at_selection_layer": chosen["pred_selection"] + chosen["pred_locked"],
                    "full_pred_at_best_full_layer": best_full["pred_selection"] + best_full["pred_locked"],
                }
            )
            print(
                f"[{args.tag}] data{data_seed} probe{probe_seed} "
                f"select=L{chosen['layer']} locked={chosen['f1_locked']:.4f} "
                f"best-full=L{best_full['layer']} full={best_full['f1_full']:.4f}",
                flush=True,
            )

    out = {
        "tag": args.tag,
        "run_dir": args.run_dir,
        "n_classes": n_classes,
        "n_layers": n_layers,
        "n_val_pool": args.n_val_pool,
        "n_test_pool": args.n_test_pool,
        "n_val_subset": args.n_val_subset,
        "n_test_subset": args.n_test_subset,
        "state_collection_batch_nt": args.batch_nt,
        "data_seeds": [17, 29],
        "probe_seeds": [17, 29, 43, 61, 79],
        "selection_seed": args.selection_seed,
        "recovered_split": RECOVERED,
        "records": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
