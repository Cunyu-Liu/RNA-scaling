#!/usr/bin/env python3
"""P2.86 development extension: full candidate-pool readout arm (C).

Trains one readout head per budget and head seed on all candidate pairs in the
frozen teacher pool (positive = reference pairs in pool; negative = pool minus
reference pairs). Uses the same frozen teacher, candidate pools, data splits,
readout architecture, optimizer, patience and calibration protocol as P2.84/P2.85.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

SEEDS = (2701, 2702, 2703)
SCALE_RUNS = {
    "30M": ("RNA-Sc-30M_s17", "RNA-Sc-30M_s17_b59"),
    "100M": ("RNA-Sc-100M_s17", "RNA-Sc-100M_s17_b59"),
    "300M": ("RNA-Sc-300M_s17", "RNA-Sc-300M_s17_b59"),
    "650M": ("RNA-Sc-650M_s17", "RNA-Sc-650M_s17_b59"),
}
BUDGETS = dict(zip(("2B", "5.9B"), SCALE_RUNS["100M"]))
ARMS = ("fullpool",)
DATA_SHA = "20d4ed56fa4f1d6e485cb48fe7b0b4d11bfe0fda2049904622dcc35874d15c51"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def load_modules(src):
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import p2_84_budget_readout as p284
    p25, p26, v9, p28, p31 = p284.load_modules(src)
    return p284, p25, p26, v9, p28, p31


def scale_dirs(base, scale):
    results = base / "results"
    if scale == "100M":
        return results / "P2_84_budget_readout"
    return results / "P2_85_cross_scale" / scale


def load_hidden(base, scale, records, p284, p28):
    out = {}
    for budget, run in BUDGETS.items():
        cache_dir = scale_dirs(base, scale)
        cache = cache_dir / f"hidden_{budget}.npz"
        run_dir = base / "weights" / run
        ck = sorted(run_dir.glob("ckpt_*.pt"), key=lambda p: int(p.name.split("_nt")[1].split("_")[0]))[-1]
        meta = {"checkpoint": ck.name, "sha256": sha(ck),
                "split_sha256": {k: p28.split_signature(v) for k, v in records.items()},
                "layers": "avg4", "coordinate_remap": True}
        if scale != "100M":
            meta["run"] = run
        out[budget] = p284.read_hidden(cache, records, meta)
    return out


def make_full_manifest(rec, pool, truth):
    positive = sorted(truth & pool)
    negative = sorted(pool - truth)
    return {"positive": positive, "fullpool": negative,
            "n_positive": len(positive), "n_negative": len(negative)}


def manifest_signature(manifests):
    return hashlib.sha256(json.dumps(manifests, sort_keys=True).encode()).hexdigest()


def build_features(hidden_split, records_split, pools_split, p284):
    """Precompute CPU float32 pair features once per budget."""
    start = time.time()
    feats, labels, manifests = [], [], []
    for i, (h, rec, pool) in enumerate(zip(hidden_split, records_split, pools_split)):
        truth = p284.normalized(rec, p284.p25)
        manifest = make_full_manifest(rec, pool, truth)
        pairs = manifest["positive"] + manifest["fullpool"]
        if pairs:
            x = p284.p25.pair_features(torch.from_numpy(np.asarray(h)), rec["ids"], pairs)
            y = torch.tensor([1.0] * len(manifest["positive"]) + [0.0] * len(manifest["fullpool"]),
                             dtype=torch.float32)
        else:
            x = torch.empty(0)
            y = torch.empty(0)
        feats.append(x)
        labels.append(y)
        manifests.append(manifest)
        if (i + 1) % 100 == 0:
            print(f"P286 features {i + 1}/{len(records_split)} elapsed={time.time() - start:.1f}s", flush=True)
    return feats, labels, manifests


def train_head(budget, feats, labels, seed, device, out, args, p25):
    path = out / f"head_{budget}_fullpool_seed{seed}.pt"
    info_path = out / f"head_{budget}_fullpool_seed{seed}.json"
    if path.exists() and info_path.exists():
        hid_dim = (feats["train"][0].shape[1] - 9) // 2
        net = p25.JointMLP(hid_dim).to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        info = json.loads(info_path.read_text())
        if info.get("budget") != budget or info.get("arm") != "fullpool":
            raise RuntimeError("readout checkpoint identity mismatch")
        if info["checkpoint_sha256"] != sha(path):
            raise RuntimeError("readout checkpoint hash mismatch")
        return net.eval(), info
    if path.exists() or info_path.exists():
        raise RuntimeError("incomplete readout checkpoint; use a fresh attempt")
    torch.manual_seed(seed)
    hid_dim = (feats["train"][0].shape[1] - 9) // 2
    net = p25.JointMLP(hid_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    shuffle = random.Random(seed)
    best_loss, best_epoch, best_state = float("inf"), -1, None
    curve = []
    train_idx = [i for i, y in enumerate(labels["train"]) if len(y) > 0]
    val_idx = [i for i, y in enumerate(labels["val"]) if len(y) > 0]
    if not train_idx or not val_idx:
        raise RuntimeError("empty full-pool training or validation set")
    for epoch in range(args.max_epochs):
        order = list(train_idx)
        shuffle.shuffle(order)
        net.train()
        total, count = 0.0, 0
        for i in order:
            x = feats["train"][i].to(device)
            y = labels["train"][i].to(device)
            logits = net(x).squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite readout loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        val_total, val_count = 0.0, 0
        with torch.no_grad():
            for i in val_idx:
                x = feats["val"][i].to(device)
                y = labels["val"][i].to(device)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(-1), y)
                val_total += float(loss)
                val_count += 1
        row = {"epoch": epoch, "train": total / count, "val": val_total / val_count,
               "train_sequences": count, "val_sequences": val_count}
        curve.append(row)
        print(f"P286 fullpool budget={budget} seed={seed} epoch={epoch} train={row['train']:.6f} val={row['val']:.6f}", flush=True)
        if row["val"] < best_loss - args.improve_eps:
            best_loss, best_epoch = row["val"], epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("no valid head")
    net.load_state_dict(best_state)
    net.eval()
    torch.save(net.state_dict(), path)
    info = {"budget": budget, "arm": "fullpool", "seed": seed, "best_epoch": best_epoch,
            "best_val_loss": best_loss, "epochs": len(curve),
            "optimizer_steps": sum(r["train_sequences"] for r in curve), "curve": curve,
            "checkpoint_sha256": sha(path)}
    dump(info_path, info)
    return net, info


def paired_budget_contrast(rows, value):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["index"], {})[(row["budget"], row["seed"])] = row[value]
    per_seq = []
    for index, cell in grouped.items():
        means = {}
        complete = True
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
    rng = np.random.default_rng(8601)
    boot = rng.choice(values, (2000, len(values)), replace=True).mean(axis=1)
    return {"n_sequences": len(values), "mean": float(np.mean(values)),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(), "per_sequence": per_seq}


def run(args):
    global BUDGETS
    BUDGETS = dict(zip(("2B", "5.9B"), SCALE_RUNS[args.scale]))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    p284, p25, p26, v9, p28, p31 = load_modules(args.src)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p2_84_accel
    p2_84_accel.patch(p25, p26)
    print("P286_ACCEL patched", flush=True)
    p284.p25 = p25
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
    pool_doc = json.loads((scale_dirs(base, args.scale) / "candidate_pools.json").read_text())
    pools = {split: [{tuple(p) for p in pool} for pool in pool_doc[split]] for split in records}
    if [len(pools[k]) for k in records] != [len(records[k]) for k in records]:
        raise RuntimeError("candidate pool count mismatch")
    hidden = load_hidden(base, args.scale, records, p284, p28)
    all_rows = []
    models = {}
    manifests_out = {}
    implementation_hash = sha(Path(__file__))
    for budget in BUDGETS:
        print(f"P286 building features scale={args.scale} budget={budget}", flush=True)
        split_feats, split_labels, split_manifests = {}, {}, {}
        for split in ("train", "val", "test"):
            f, y, m = build_features(hidden[budget][split], records[split], pools[split], p284)
            split_feats[split], split_labels[split], split_manifests[split] = f, y, m
        manifests_out[budget] = {"manifest_sha256": manifest_signature(split_manifests),
                                 "train_positive": int(sum(x["n_positive"] for x in split_manifests["train"])),
                                 "train_negative": int(sum(x["n_negative"] for x in split_manifests["train"])),
                                 "train_used": sum(bool(len(y)) for y in split_labels["train"]),
                                 "val_used": sum(bool(len(y)) for y in split_labels["val"]),
                                 "train_with_both_classes": sum(bool(r["positive"] and r["fullpool"]) for r in split_manifests["train"]),
                                 "val_with_both_classes": sum(bool(r["positive"] and r["fullpool"]) for r in split_manifests["val"]),
                                 "test_positive": int(sum(x["n_positive"] for x in split_manifests["test"])),
                                 "test_negative": int(sum(x["n_negative"] for x in split_manifests["test"]))}
        dump(out / f"manifest_fullpool_{budget}.json", manifests_out[budget])
        for seed in SEEDS:
            net, info = train_head(budget, split_feats, split_labels, seed, args.device, out, args, p25)
            models[(budget, seed)] = (net, info)
    with (out / "training_log.csv").open("w", newline="") as handle:
        fields = ["budget", "arm", "seed", "best_epoch", "epochs", "optimizer_steps", "best_val_loss",
                  "checkpoint_sha256", "implementation_sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (budget, seed), (_, info) in models.items():
            writer.writerow({"budget": budget, "arm": "fullpool", "seed": seed,
                             **{k: info[k] for k in fields[3:-1]},
                             "implementation_sha256": implementation_hash})
    calibrations = {}
    prior_freeze = json.loads((out / "freeze_manifest.json").read_text()) if (out / "freeze_manifest.json").exists() else None
    if prior_freeze is not None:
        for split, rows in pools.items():
            if v9.pool_signature(rows) != prior_freeze["pool_signatures"][split]:
                raise RuntimeError("resumed candidate pools differ from freeze manifest")
    for (budget, seed), (net, _) in models.items():
        cal_path = out / f"calibration_{budget}_fullpool_{seed}.json"
        if cal_path.exists():
            calibrations[(budget, seed)] = json.loads(cal_path.read_text())
            continue
        raw, bonus = v9.arm_scores(net, hidden[budget]["val"], records["val"], args.device)
        params, val_metrics, curve, boundary = p31.calibrate_grid(raw, bonus, records["val"], pools["val"], v9.TEMPERATURES_V2)
        calibrations[(budget, seed)] = {"params": params, "val_metrics": val_metrics, "boundary": boundary}
        dump(cal_path, calibrations[(budget, seed)])
    freeze = {"models": {f"{b}_fullpool_{s}": info["checkpoint_sha256"] for (b, s), (_, info) in models.items()},
              "pool_signatures": {k: v9.pool_signature(v) for k, v in pools.items()},
              "calibration": {f"{b}_fullpool_{s}": c["params"] for (b, s), c in calibrations.items()},
              "protocol": "P2.86-fullpool-armC-development", "scale": args.scale}
    dump(out / "freeze_manifest.json", freeze)
    for (budget, seed), (net, info) in models.items():
        params = calibrations[(budget, seed)]["params"]
        raw_test, bonus_test = v9.arm_scores(net, hidden[budget]["test"], records["test"], args.device)
        metrics = p26.evaluate(raw_test, bonus_test, records["test"], pools["test"], **params)
        for i, (rec, scores) in enumerate(zip(records["test"], raw_test)):
            truth = p284.normalized(rec, p25)
            all_rows.append({"budget": budget, "arm": "fullpool", "seed": seed, "index": i,
                             "AP": p284.average_precision(truth, pools["test"][i], scores),
                             "f1": float(metrics["per_sequence"]["f1"][i]),
                             "precision": float(metrics["per_sequence"]["precision"][i]),
                             "recall": float(metrics["per_sequence"]["recall"][i])})
        print(f"P286 evaluated {budget} fullpool {seed} F1={metrics['f1']:.6f}", flush=True)
    absolute = {}
    for budget in BUDGETS:
        subset = [r for r in all_rows if r["budget"] == budget]
        absolute[f"{budget}_fullpool"] = {metric: float(np.nanmean([r[metric] for r in subset
                                                                     if r[metric] is not None and np.isfinite(r[metric])]))
                                          for metric in ("AP", "f1", "precision", "recall")}
    if any(r["AP"] is not None and not 0 <= r["AP"] <= 1 for r in all_rows):
        raise RuntimeError("AP outside [0,1]")
    summary = {"protocol": "P2.86 full candidate-pool readout arm C; frozen P2.84/P2.85 teacher, pools and splits; historical VL0 development panel",
               "scale": args.scale, "arm": "fullpool", "absolute": absolute,
               "feature_manifests": manifests_out,
               "AP_budget_contrast": paired_budget_contrast(all_rows, "AP"),
               "F1_budget_contrast": paired_budget_contrast(all_rows, "f1"),
               "limitations": ["one encoder seed per budget", "historical development panel, not blind confirmation",
                               "no family cluster manifest", "full-pool arm uses all pool negatives (more examples than mined/matched-pool arms)"]}
    dump(out / "summary.json", summary)
    with (out / "per_sequence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print("P286_DONE " + json.dumps({"scale": args.scale, "absolute": absolute,
                                      "AP_budget": summary["AP_budget_contrast"]["mean"],
                                      "F1_budget": summary["F1_budget_contrast"]["mean"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scale", choices=sorted(SCALE_RUNS), default="100M")
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--improve-eps", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
