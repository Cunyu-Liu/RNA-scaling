#!/usr/bin/env python3
"""P2.88 control: composition and distance-only readout on frozen candidate pools.

Replaces pretrained hidden states with zero hidden dimension, leaving only
pair distance and the one-hot identities of the two bases (9 features).
Uses the same frozen teacher pools, splits, mined and full-pool training
manifests, architecture depth, optimizer, calibration and evaluation as P2.84-P2.86.
Because these inputs carry no model/budget information, each trained control
head is evaluated once and is identical across scales and pretraining budgets.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

import p2_84_budget_readout as p284
import p2_86_full_pool_readout as p286
import p2_84_accel

SEEDS = (2701, 2702, 2703)
ARMS = ("mined", "fullpool")
sha = p286.sha
dump = p286.dump


def pair_features_comp(rec, pairs):
    n = len(rec["ids"])
    ii = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    jj = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    distance = (jj - ii).float().abs() / max(1, n)
    tokens = torch.tensor(rec["ids"], dtype=torch.long)
    left = torch.nn.functional.one_hot(tokens[ii], 4).float()
    right = torch.nn.functional.one_hot(tokens[jj], 4).float()
    return torch.cat([distance.unsqueeze(1), left, right], dim=1)


def score_all_comp(net, rec, device):
    n = len(rec["ids"])
    pairs = [(i, j) for i in range(n) for j in range(i + 4, n)]
    out = np.full((n, n), -1e9, dtype=np.float32)
    if not pairs:
        return out
    x = pair_features_comp(rec, pairs).to(device)
    with torch.no_grad():
        values = net(x).squeeze(-1).float().cpu().numpy()
    for (i, j), value in zip(pairs, values):
        out[i, j] = value
    return out


def build_split_from_manifests(records_split, manifests_split):
    feats, labels = [], []
    for rec, manifest in zip(records_split, manifests_split):
        pairs = manifest["positive"] + manifest["negative"]
        if pairs:
            x = pair_features_comp(rec, pairs)
            y = torch.tensor([1.0] * len(manifest["positive"]) + [0.0] * len(manifest["negative"]))
        else:
            x = torch.empty(0, 9)
            y = torch.empty(0)
        feats.append(x)
        labels.append(y)
    return feats, labels


def build_manifests(records, pools, arm, seed, p25, p24):
    if arm == "mined":
        raw = p284.make_manifests(records, pools, seed, p25, p24)
        return {split: [{"positive": row["positive"], "negative": row["mined"]} for row in rows]
                for split, rows in raw.items()}
    out = {split: [] for split in records}
    for split, recs in records.items():
        for rec, pool in zip(recs, pools[split]):
            truth = p284.normalized(rec, p25)
            man = p286.make_full_manifest(rec, pool, truth)
            out[split].append({"positive": man["positive"], "negative": man["fullpool"]})
    return out


def train_comp(arm, split_feats, split_labels, seed, device, out, args, p25):
    path = out / f"head_{arm}_composition_seed{seed}.pt"
    info_path = out / f"head_{arm}_composition_seed{seed}.json"
    if path.exists() and info_path.exists():
        net = p25.JointMLP(0).to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        info = json.loads(info_path.read_text())
        if info.get("arm") != arm or info.get("seed") != seed:
            raise RuntimeError("checkpoint identity mismatch")
        if info["checkpoint_sha256"] != sha(path):
            raise RuntimeError("checkpoint hash mismatch")
        return net.eval(), info
    torch.manual_seed(seed)
    net = p25.JointMLP(0).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    shuffle = random.Random(seed)
    train_idx = [i for i, y in enumerate(split_labels["train"]) if len(y) > 0]
    val_idx = [i for i, y in enumerate(split_labels["val"]) if len(y) > 0]
    best_loss, best_epoch, best_state = float("inf"), -1, None
    curve = []
    for epoch in range(args.max_epochs):
        order = list(train_idx)
        shuffle.shuffle(order)
        net.train()
        total, count = 0.0, 0
        for i in order:
            x = split_feats["train"][i].to(device)
            y = split_labels["train"][i].to(device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(-1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        vt, vc = 0.0, 0
        with torch.no_grad():
            for i in val_idx:
                x = split_feats["val"][i].to(device)
                y = split_labels["val"][i].to(device)
                vt += float(torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(-1), y))
                vc += 1
        row = {"epoch": epoch, "train": total / count, "val": vt / vc,
               "train_sequences": count, "val_sequences": vc}
        curve.append(row)
        print(f"P288 {arm} composition seed={seed} epoch={epoch} train={row['train']:.6f} val={row['val']:.6f}", flush=True)
        if row["val"] < best_loss - args.improve_eps:
            best_loss, best_epoch = row["val"], epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("no valid composition head")
    net.load_state_dict(best_state)
    net.eval()
    torch.save(net.state_dict(), path)
    info = {"arm": arm, "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_loss,
            "epochs": len(curve), "optimizer_steps": sum(r["train_sequences"] for r in curve),
            "curve": curve, "checkpoint_sha256": sha(path)}
    dump(info_path, info)
    return net, info


def run(args):
    p284_, p25, p26, v9, p28, p31 = p286.load_modules(args.src)
    p2_84_accel.patch(p25, p26)
    p284_.p25 = p25
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary exists; test already evaluated")
    base = Path(args.base)
    data = base / "data/bpRNA_parsed.parquet"
    if sha(data) != p286.DATA_SHA:
        raise RuntimeError("bpRNA parquet hash mismatch")
    legacy, fixed = p284_.records_from_parquet(data, p25)
    records, legacy_records = p284_.prepare_split(legacy, fixed, p28)
    for split in records:
        if p28.split_signature(legacy_records[split]) != json.loads((base / "results/P2_28_solver_benchmark/provenance.json").read_text())["split"]["signatures"][split]["sha256"]:
            raise RuntimeError("historical split signature mismatch")
    pool_doc = json.loads((base / "results/P2_84_budget_readout/candidate_pools.json").read_text())
    pools = {split: [{tuple(p) for p in pool} for pool in pool_doc[split]] for split in records}
    if [len(pools[k]) for k in records] != [len(records[k]) for k in records]:
        raise RuntimeError("candidate pool count mismatch")
    models = {}
    for arm in ARMS:
        for seed in SEEDS:
            manifests = build_manifests(records, pools, arm, seed, p25, v9.p24)
            split_feats, split_labels = {}, {}
            for split in ("train", "val", "test"):
                f, y = build_split_from_manifests(records[split], manifests[split])
                split_feats[split], split_labels[split] = f, y
            net, info = train_comp(arm, split_feats, split_labels, seed, args.device, out, args, p25)
            models[(arm, seed)] = (net, info)
    implementation_hash = sha(Path(__file__))
    with (out / "training_log.csv").open("w", newline="") as handle:
        fields = ["arm", "seed", "best_epoch", "epochs", "optimizer_steps", "best_val_loss",
                  "checkpoint_sha256", "implementation_sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (arm, seed), (_, info) in models.items():
            writer.writerow({"arm": arm, "seed": seed, **{k: info[k] for k in fields[2:-1]},
                             "implementation_sha256": implementation_hash})
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in records["val"]]
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in records["test"]]
    calibrations = {}
    for (arm, seed), (net, _) in models.items():
        cal_path = out / f"calibration_{arm}_composition_{seed}.json"
        if cal_path.exists():
            calibrations[(arm, seed)] = json.loads(cal_path.read_text())
        else:
            raw_val = [score_all_comp(net, rec, args.device) for rec in records["val"]]
            params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, records["val"], pools["val"], v9.TEMPERATURES_V2)
            calibrations[(arm, seed)] = {"params": params, "val_metrics": val_metrics, "boundary": boundary}
            dump(cal_path, calibrations[(arm, seed)])
    freeze = {"models": {f"{a}_composition_{s}": info["checkpoint_sha256"] for (a, s), (_, info) in models.items()},
              "pool_signatures": {k: v9.pool_signature(v) for k, v in pools.items()},
              "calibration": {f"{a}_composition_{s}": c["params"] for (a, s), c in calibrations.items()},
              "protocol": "P2.88-composition-distance-control"}
    dump(out / "freeze_manifest.json", freeze)
    rows = []
    for (arm, seed), (net, info) in models.items():
        params = calibrations[(arm, seed)]["params"]
        raw_test = [score_all_comp(net, rec, args.device) for rec in records["test"]]
        metrics = p26.evaluate(raw_test, bonus_test, records["test"], pools["test"], **params)
        for i, (rec, scores) in enumerate(zip(records["test"], raw_test)):
            truth = p284_.normalized(rec, p25)
            rows.append({"arm": arm, "seed": seed, "index": i,
                         "AP": p284_.average_precision(truth, pools["test"][i], scores),
                         "f1": float(metrics["per_sequence"]["f1"][i]),
                         "precision": float(metrics["per_sequence"]["precision"][i]),
                         "recall": float(metrics["per_sequence"]["recall"][i])})
        print(f"P288 evaluated {arm} composition {seed} F1={metrics['f1']:.6f}", flush=True)
    absolute = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        absolute[f"{arm}_composition"] = {metric: float(np.nanmean([r[metric] for r in subset
                                                                      if r[metric] is not None and np.isfinite(r[metric])]))
                                          for metric in ("AP", "f1", "precision", "recall")}
    summary = {"protocol": "P2.88 composition and distance only control (zero hidden features); frozen P2.84 pools, splits and manifests; historical VL0 development panel",
               "arms": list(ARMS), "absolute": absolute,
               "note": "inputs carry no model or budget information; values are identical across all scales and budgets by construction",
               "limitations": ["single control model per seed", "historical development panel", "no family cluster manifest",
                               "mined arm uses the same per-seed frozen manifests as arm A; fullpool uses all pool negatives"]}
    dump(out / "summary.json", summary)
    with (out / "per_sequence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("P288_DONE " + json.dumps({"absolute": absolute}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--improve-eps", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
