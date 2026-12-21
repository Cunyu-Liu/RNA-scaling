#!/usr/bin/env python3
"""P2.89 control: randomly initialized encoder features with frozen readouts.

For each model scale, instantiate RNAMLMEncoder with the exact architecture
configuration of that scale and random weights (torch seed 17, no checkpoint
loaded), extract avg4 hidden states on the same 900/100/150 split, and train
the mined (arm A) and equal-count pool (arm B) readouts with the same frozen
manifests, architecture, optimizer and calibration/decoder as P2.84/P2.85.
Random features are identical across pretraining budgets by construction, so
their budget contrast is exactly zero.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

import p2_84_budget_readout as p284
import p2_86_full_pool_readout as p286
import p2_84_accel

SEEDS = (2701, 2702, 2703)
SCALE_RUNS = p286.SCALE_RUNS
sha = p286.sha
dump = p286.dump


def extract_random_hidden(base, scale, records, p25, device, out):
    from rna_sc.model import RNAMLMEncoder
    cache = out / "hidden_random.npz"
    meta_path = out / "hidden_random.json"
    manifest = json.loads((base / "weights" / SCALE_RUNS[scale][0] / "manifest.json").read_text())
    arch = manifest["config"]["arch"]
    ref_dir = p286.scale_dirs(base, scale)
    ref_meta = json.loads((ref_dir / "hidden_2B.json").read_text())
    meta = {"scale": scale, "arch": arch, "init_seed": 17, "layers": "avg4",
            "split_sha256": ref_meta["split_sha256"]}
    if cache.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) != meta:
            raise RuntimeError("random hidden cache metadata mismatch")
        with np.load(cache) as data:
            return {split: [data[f"{split}_{i}"] for i in range(len(recs))]
                    for split, recs in records.items()}, meta
    torch.manual_seed(17)
    model = RNAMLMEncoder(d_model=arch["d_model"], n_layers=arch["n_layers"],
                          n_heads=arch["n_heads"], d_ff=arch["d_ff"]).to(device).half().eval()
    layers = [arch["n_layers"] // 3, arch["n_layers"] // 2,
              (2 * arch["n_layers"]) // 3, arch["n_layers"] - 1]
    hidden = {}
    for split, recs in records.items():
        print(f"P289 extracting random hidden scale={scale} split={split} n={len(recs)}", flush=True)
        hidden[split] = p25.collect_hidden(model, recs, layers, device)
    del model
    torch.cuda.empty_cache()
    tmp = cache.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **{f"{split}_{i}": h for split, rows in hidden.items() for i, h in enumerate(rows)})
    tmp.replace(cache)
    dump(meta_path, meta)
    return hidden, meta


def train_head(arm, hidden, manifests, seed, device, out, args, p25, records):
    path = out / f"head_random_{arm}_seed{seed}.pt"
    info_path = out / f"head_random_{arm}_seed{seed}.json"
    if path.exists() and info_path.exists():
        dim = int(json.loads(info_path.read_text())["dim"])
        net = p25.JointMLP(dim).to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        info = json.loads(info_path.read_text())
        if info.get("arm") != arm or info.get("seed") != seed:
            raise RuntimeError("checkpoint identity mismatch")
        if info["checkpoint_sha256"] != sha(path):
            raise RuntimeError("checkpoint hash mismatch")
        return net.eval(), info
    dim = hidden["train"][0].shape[1]
    torch.manual_seed(seed)
    net = p25.JointMLP(dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    shuffle = random.Random(seed)
    best_loss, best_epoch, best_state = float("inf"), -1, None
    curve = []
    for epoch in range(args.max_epochs):
        order = list(range(len(records["train"])))
        shuffle.shuffle(order)
        net.train()
        total, count = 0.0, 0
        for i in order:
            rec, manifest = records["train"][i], manifests["train"][i]
            pairs = manifest["positive"] + manifest[arm]
            if not pairs:
                continue
            h = torch.tensor(np.asarray(hidden["train"][i]), device=device)
            features = p25.pair_features(h, rec["ids"], pairs)
            logits = net(features).squeeze(-1)
            labels = torch.tensor([1.0] * len(manifest["positive"]) + [0.0] * len(manifest[arm]), device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        vt, vc = 0.0, 0
        with torch.no_grad():
            for i, (rec, manifest) in enumerate(zip(records["val"], manifests["val"])):
                pairs = manifest["positive"] + manifest[arm]
                if not pairs:
                    continue
                h = torch.tensor(np.asarray(hidden["val"][i]), device=device)
                logits = net(p25.pair_features(h, rec["ids"], pairs)).squeeze(-1)
                labels = torch.tensor([1.0] * len(manifest["positive"]) + [0.0] * len(manifest[arm]), device=device)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
                vt += float(loss)
                vc += 1
        row = {"epoch": epoch, "train": total / count, "val": vt / vc,
               "train_sequences": count, "val_sequences": vc}
        curve.append(row)
        print(f"P289 random {arm} seed={seed} epoch={epoch} train={row['train']:.6f} val={row['val']:.6f}", flush=True)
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
    info = {"arm": f"random_{arm}", "seed": seed, "dim": dim, "best_epoch": best_epoch,
            "best_val_loss": best_loss, "epochs": len(curve),
            "optimizer_steps": sum(r["train_sequences"] for r in curve), "curve": curve,
            "checkpoint_sha256": sha(path), "manifest_sha256": p284.manifest_signature(manifests)}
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
    hidden, hidden_meta = extract_random_hidden(base, args.scale, records, p25, args.device, out)
    models = {}
    for arm in ("mined", "pool"):
        for seed in SEEDS:
            manifests = p284_.make_manifests(records, pools, seed, p25, v9.p24)
            net, info = train_head(arm, hidden, manifests, seed, args.device, out, args, p25, records)
            models[(arm, seed)] = (net, info)
    implementation_hash = sha(Path(__file__))
    with (out / "training_log.csv").open("w", newline="") as handle:
        fields = ["arm", "seed", "best_epoch", "epochs", "optimizer_steps", "best_val_loss",
                  "checkpoint_sha256", "implementation_sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (arm, seed), (_, info) in models.items():
            row = {"arm": f"random_{arm}", "seed": seed}
            row.update({k: info[k] for k in fields[2:-1]})
            row["implementation_sha256"] = implementation_hash
            writer.writerow(row)
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in records["val"]]
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in records["test"]]
    calibrations = {}
    for (arm, seed), (net, _) in models.items():
        cal_path = out / f"calibration_random_{arm}_{seed}.json"
        if cal_path.exists():
            calibrations[(arm, seed)] = json.loads(cal_path.read_text())
            continue
        raw_val, _ = v9.arm_scores(net, hidden["val"], records["val"], args.device)
        params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, records["val"], pools["val"], v9.TEMPERATURES_V2)
        calibrations[(arm, seed)] = {"params": params, "val_metrics": val_metrics, "boundary": boundary}
        dump(cal_path, calibrations[(arm, seed)])
    freeze = {"models": {f"random_{a}_{s}": info["checkpoint_sha256"] for (a, s), (_, info) in models.items()},
              "pool_signatures": {k: v9.pool_signature(v) for k, v in pools.items()},
              "calibration": {f"random_{a}_{s}": c["params"] for (a, s), c in calibrations.items()},
              "protocol": "P2.89-random-encoder-control", "scale": args.scale,
              "hidden": hidden_meta}
    dump(out / "freeze_manifest.json", freeze)
    rows = []
    for (arm, seed), (net, info) in models.items():
        params = calibrations[(arm, seed)]["params"]
        raw_test, _ = v9.arm_scores(net, hidden["test"], records["test"], args.device)
        metrics = p26.evaluate(raw_test, bonus_test, records["test"], pools["test"], **params)
        for i, (rec, scores) in enumerate(zip(records["test"], raw_test)):
            truth = p284_.normalized(rec, p25)
            rows.append({"arm": f"random_{arm}", "seed": seed, "index": i,
                         "AP": p284_.average_precision(truth, pools["test"][i], scores),
                         "f1": float(metrics["per_sequence"]["f1"][i]),
                         "precision": float(metrics["per_sequence"]["precision"][i]),
                         "recall": float(metrics["per_sequence"]["recall"][i])})
        print(f"P289 evaluated random_{arm} {seed} F1={metrics['f1']:.6f}", flush=True)
    absolute = {}
    for arm in ("mined", "pool"):
        subset = [r for r in rows if r["arm"] == f"random_{arm}"]
        absolute[f"random_{arm}"] = {metric: float(np.nanmean([r[metric] for r in subset
                                                                  if r[metric] is not None and np.isfinite(r[metric])]))
                                      for metric in ("AP", "f1", "precision", "recall")}
    summary = {"protocol": "P2.89 random-init encoder control; avg4 random features, frozen pools/splits/manifests; historical VL0 development panel",
               "scale": args.scale, "hidden": hidden_meta, "absolute": absolute,
               "note": "random encoder has no pretraining budget; values apply to both budget labels by construction",
               "limitations": ["one random initialization seed (17) per scale", "historical development panel",
                               "no family cluster manifest", "random-init transformer uses exact scale architecture"]}
    dump(out / "summary.json", summary)
    with (out / "per_sequence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("P289_DONE " + json.dumps({"scale": args.scale, "absolute": absolute}), flush=True)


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
