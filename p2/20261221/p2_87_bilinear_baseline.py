#!/usr/bin/env python3
"""P2.87 development baseline: bilinear probe readout (基础读出) on fixed mined manifests.

Uses the P2.20/P2.28 bilinear architecture (full d x d bilinear matrix plus a
distance embedding) trained for the P2.28 baseline budget of 3 epochs on the
same frozen mined pair manifests as arm A (same seeds 2701-2703), then applies
the identical validation calibration, freeze and development-test evaluation
protocol as P2.84-P2.86.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_84_budget_readout as p284
import p2_86_full_pool_readout as p286
import p2_84_accel

SEEDS = (2701, 2702, 2703)
BUDGETS = dict(zip(("2B", "5.9B"), p286.SCALE_RUNS["100M"]))
DATA_SHA = p286.DATA_SHA
sha = p286.sha
dump = p286.dump


class Bilinear(torch.nn.Module):
    def __init__(self, d, db=32):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(d, d))
        torch.nn.init.normal_(self.W, std=0.02)
        self.dist = torch.nn.Embedding(db, 1)
        self.db = db

    def score(self, H):
        S = H @ self.W @ H.t()
        n = H.shape[0]
        idx = torch.arange(n, device=H.device)
        dd = (idx[:, None] - idx[None, :]).abs().clamp(max=self.db - 1)
        return S + self.dist(dd).squeeze(-1)


def score_pairs(net, h, pairs, device):
    H = torch.tensor(np.asarray(h), device=device)
    S = net.score(H)
    pi = torch.tensor([p[0] for p in pairs], device=device)
    pj = torch.tensor([p[1] for p in pairs], device=device)
    return S[pi, pj]


def sequence_loss(net, h, manifest, device):
    pos = manifest["positive"]
    neg = manifest["mined"]
    pairs = pos + neg
    if not pairs:
        return None
    logits = score_pairs(net, h, pairs, device)
    labels = torch.tensor([1.0] * len(pos) + [0.0] * len(neg), device=device)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite bilinear loss")
    return loss


def train_head(budget, hidden_split, manifests, seed, device, out, args, p25):
    path = out / f"head_{budget}_bilinear_seed{seed}.pt"
    info_path = out / f"head_{budget}_bilinear_seed{seed}.json"
    if path.exists() and info_path.exists():
        net = Bilinear(hidden_split["train"][0].shape[1]).to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        info = json.loads(info_path.read_text())
        if info.get("budget") != budget or info.get("arm") != "bilinear":
            raise RuntimeError("readout checkpoint identity mismatch")
        if info["checkpoint_sha256"] != sha(path):
            raise RuntimeError("readout checkpoint hash mismatch")
        return net.eval(), info
    if path.exists() or info_path.exists():
        raise RuntimeError("incomplete readout checkpoint; use a fresh attempt")
    torch.manual_seed(seed)
    net = Bilinear(hidden_split["train"][0].shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    shuffle = random.Random(seed)
    best_loss, best_epoch, best_state = float("inf"), -1, None
    curve = []
    train_idx = [i for i, m in enumerate(manifests["train"]) if m["positive"] or m["mined"]]
    val_idx = [i for i, m in enumerate(manifests["val"]) if m["positive"] or m["mined"]]
    if not train_idx or not val_idx:
        raise RuntimeError("empty bilinear training or validation set")
    for epoch in range(args.epochs):
        order = list(train_idx)
        shuffle.shuffle(order)
        net.train()
        total, count = 0.0, 0
        for i in order:
            loss = sequence_loss(net, hidden_split["train"][i], manifests["train"][i], device)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        val_total, val_count = 0.0, 0
        with torch.no_grad():
            for i in val_idx:
                loss = sequence_loss(net, hidden_split["val"][i], manifests["val"][i], device)
                if loss is None:
                    continue
                val_total += float(loss)
                val_count += 1
        row = {"epoch": epoch, "train": total / count, "val": val_total / val_count,
               "train_sequences": count, "val_sequences": val_count}
        curve.append(row)
        print(f"P287 bilinear budget={budget} seed={seed} epoch={epoch} train={row['train']:.6f} val={row['val']:.6f}", flush=True)
        if row["val"] < best_loss - args.improve_eps:
            best_loss, best_epoch = row["val"], epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no valid bilinear head")
    net.load_state_dict(best_state)
    net.eval()
    torch.save(net.state_dict(), path)
    info = {"budget": budget, "arm": "bilinear", "seed": seed, "best_epoch": best_epoch,
            "best_val_loss": best_loss, "epochs": len(curve),
            "optimizer_steps": sum(r["train_sequences"] for r in curve), "curve": curve,
            "checkpoint_sha256": sha(path), "manifest_sha256": p284.manifest_signature(manifests)}
    dump(info_path, info)
    return net, info


def raw_scores(net, hidden_list, device):
    raw = []
    net.eval()
    with torch.no_grad():
        for h in hidden_list:
            H = torch.tensor(np.asarray(h), device=device)
            raw.append(net.score(H).float().cpu().numpy())
    return raw


def run(args):
    global BUDGETS
    BUDGETS = dict(zip(("2B", "5.9B"), p286.SCALE_RUNS[args.scale]))
    p286.BUDGETS = BUDGETS
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    p284, p25, p26, v9, p28, p31 = p286.load_modules(args.src)
    p2_84_accel.patch(p25, p26)
    p284.p25 = p25
    print("P287_ACCEL patched", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary exists; test already evaluated")
    base = Path(args.base)
    data = base / "data/bpRNA_parsed.parquet"
    if sha(data) != DATA_SHA:
        raise RuntimeError("bpRNA parquet hash mismatch")
    legacy, fixed = p284.records_from_parquet(data, p25)
    records, legacy_records = p284.prepare_split(legacy, fixed, p28)
    for split in records:
        if p28.split_signature(legacy_records[split]) != json.loads((base / "results/P2_28_solver_benchmark/provenance.json").read_text())["split"]["signatures"][split]["sha256"]:
            raise RuntimeError("historical split signature mismatch")
    pool_doc = json.loads((p286.scale_dirs(base, args.scale) / "candidate_pools.json").read_text())
    pools = {split: [{tuple(p) for p in pool} for pool in pool_doc[split]] for split in records}
    if [len(pools[k]) for k in records] != [len(records[k]) for k in records]:
        raise RuntimeError("candidate pool count mismatch")
    hidden = p286.load_hidden(base, args.scale, records, p284, p28)
    models = {}
    manifests_cache = {}
    for seed in SEEDS:
        manifests = p284.make_manifests(records, pools, seed, p25, v9.p24)
        manifests_cache[seed] = manifests
        arm_a = p286.scale_dirs(base, args.scale) / f"head_2B_mined_seed{seed}.json"
        if arm_a.exists():
            recorded = json.loads(arm_a.read_text())["manifest_sha256"]
            if recorded != p284.manifest_signature(manifests):
                raise RuntimeError(f"seed {seed}: bilinear manifests differ from arm A freeze")
    for budget in BUDGETS:
        for seed in SEEDS:
            net, info = train_head(budget, hidden[budget], manifests_cache[seed], seed, args.device, out, args, p25)
            models[(budget, seed)] = (net, info)
    implementation_hash = sha(Path(__file__))
    with (out / "training_log.csv").open("w", newline="") as handle:
        fields = ["budget", "arm", "seed", "best_epoch", "epochs", "optimizer_steps", "best_val_loss",
                  "checkpoint_sha256", "manifest_sha256", "implementation_sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (budget, seed), (_, info) in models.items():
            writer.writerow({"budget": budget, **{k: info[k] for k in fields[1:-1]},
                             "implementation_sha256": implementation_hash})
    calibrations = {}
    prior_freeze = json.loads((out / "freeze_manifest.json").read_text()) if (out / "freeze_manifest.json").exists() else None
    if prior_freeze is not None:
        for split, rows in pools.items():
            if v9.pool_signature(rows) != prior_freeze["pool_signatures"][split]:
                raise RuntimeError("resumed candidate pools differ from freeze manifest")
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in records["val"]]
    for (budget, seed), (net, _) in models.items():
        cal_path = out / f"calibration_{budget}_bilinear_{seed}.json"
        if cal_path.exists():
            calibrations[(budget, seed)] = json.loads(cal_path.read_text())
            continue
        raw_val = raw_scores(net, hidden[budget]["val"], args.device)
        params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, records["val"], pools["val"], v9.TEMPERATURES_V2)
        calibrations[(budget, seed)] = {"params": params, "val_metrics": val_metrics, "boundary": boundary}
        dump(cal_path, calibrations[(budget, seed)])
    freeze = {"models": {f"{b}_bilinear_{s}": info["checkpoint_sha256"] for (b, s), (_, info) in models.items()},
              "pool_signatures": {k: v9.pool_signature(v) for k, v in pools.items()},
              "calibration": {f"{b}_bilinear_{s}": c["params"] for (b, s), c in calibrations.items()},
              "protocol": "P2.87-bilinear-baseline-development", "scale": args.scale}
    dump(out / "freeze_manifest.json", freeze)
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in records["test"]]
    all_rows = []
    for (budget, seed), (net, info) in models.items():
        params = calibrations[(budget, seed)]["params"]
        raw_test = raw_scores(net, hidden[budget]["test"], args.device)
        metrics = p26.evaluate(raw_test, bonus_test, records["test"], pools["test"], **params)
        for i, (rec, scores) in enumerate(zip(records["test"], raw_test)):
            truth = p284.normalized(rec, p25)
            all_rows.append({"budget": budget, "arm": "bilinear", "seed": seed, "index": i,
                             "AP": p284.average_precision(truth, pools["test"][i], scores),
                             "f1": float(metrics["per_sequence"]["f1"][i]),
                             "precision": float(metrics["per_sequence"]["precision"][i]),
                             "recall": float(metrics["per_sequence"]["recall"][i])})
        print(f"P287 evaluated {budget} bilinear {seed} F1={metrics['f1']:.6f}", flush=True)
    absolute = {}
    for budget in BUDGETS:
        subset = [r for r in all_rows if r["budget"] == budget]
        absolute[f"{budget}_bilinear"] = {metric: float(np.nanmean([r[metric] for r in subset
                                                                     if r[metric] is not None and np.isfinite(r[metric])]))
                                          for metric in ("AP", "f1", "precision", "recall")}
    if any(r["AP"] is not None and not 0 <= r["AP"] <= 1 for r in all_rows):
        raise RuntimeError("AP outside [0,1]")
    summary = {"protocol": "P2.87 bilinear baseline readout; frozen P2.84/P2.85 pools, splits and mined manifests; historical VL0 development panel",
               "scale": args.scale, "arm": "bilinear", "epochs_fixed": args.epochs, "absolute": absolute,
               "limitations": ["one encoder seed per budget", "historical development panel, not blind confirmation",
                               "no family cluster manifest", "bilinear baseline trained for 3 epochs on arm A mined manifests"]}
    # Reuse P2.86-style paired budget contrast with arm label.
    summary["AP_budget_contrast"] = paired_budget_contrast_arm(all_rows, "AP")
    summary["F1_budget_contrast"] = paired_budget_contrast_arm(all_rows, "f1")
    dump(out / "summary.json", summary)
    with (out / "per_sequence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print("P287_DONE " + json.dumps({"scale": args.scale, "absolute": absolute,
                                      "AP_budget": summary["AP_budget_contrast"]["mean"],
                                      "F1_budget": summary["F1_budget_contrast"]["mean"]}), flush=True)


def paired_budget_contrast_arm(rows, value):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["index"], {})[(row["budget"], row["seed"])] = row[value]
    per_seq = []
    for index, cell in grouped.items():
        means, complete = {}, True
        for budget in BUDGETS:
            vals = [v for (b, s), v in cell.items() if b == budget and v is not None and np.isfinite(v)]
            if len(vals) != 3:
                complete = False
                break
            means[budget] = float(np.mean(vals))
        if not complete:
            continue
        per_seq.append({"index": index, "budget_pool_minus_2B": means["5.9B"] - means["2B"]})
    values = [r["budget_pool_minus_2B"] for r in per_seq]
    rng = np.random.default_rng(8701)
    boot = rng.choice(values, (2000, len(values)), replace=True).mean(axis=1)
    return {"n_sequences": len(values), "mean": float(np.mean(values)),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(), "per_sequence": per_seq}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scale", choices=sorted(p286.SCALE_RUNS), default="100M")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--improve-eps", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
