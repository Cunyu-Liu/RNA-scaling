#!/usr/bin/env python3
"""P2.84 development experiment: pre-training budget x matched readout negatives.

Uses the repaired P2.25/P2.27/P2.31 implementations. The historical 900/100/150
split is retained for development comparability, with pair coordinates remapped
after sequence filtering. It is not an independent family confirmation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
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
BUDGETS = {"2B": "RNA-Sc-100M_s17", "5.9B": "RNA-Sc-100M_s17_b59"}
ARMS = ("mined", "pool")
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
    sys.path.insert(0, str(Path(src).resolve()))
    import p2_25_solver_candidate_recall as p25
    import p2_26_solver_v8_calibration as p26
    import p2_27_solver_v9_listwise_v2 as v9
    import p2_28_solver_benchmark as p28
    import p2_31_crossfit_attribution as p31
    return p25, p26, v9, p28, p31


def records_from_parquet(path, p25):
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    legacy, fixed = [], []
    for row in rows:
        raw = row["seq"].upper().replace("T", "U")
        mapping, ids = {}, []
        for original_index, base in enumerate(raw, start=1):
            if base in "ACGU":
                mapping[original_index] = len(ids)
                ids.append("ACGU".index(base))
                if len(ids) == p25.MAXNT:
                    break
        if len(ids) < 8:
            continue
        old_pairs = [(i - 1, j - 1) for i, j in row["pairs"] if i <= len(ids) and j <= len(ids)]
        new_pairs = [(mapping[i], mapping[j]) for i, j in row["pairs"] if i in mapping and j in mapping]
        common = {"ids": ids, "source": row["source"], "original_split": row["split"]}
        legacy.append({**common, "pairs": old_pairs})
        fixed.append({**common, "pairs": new_pairs})
    return legacy, fixed


def prepare_split(legacy, fixed, p28):
    train_old = [r for r in legacy if r["original_split"] == "train"]
    train_new = [r for r in fixed if r["original_split"] == "train"]
    test_old = [r for r in legacy if r["original_split"] != "train"]
    test_new = [r for r in fixed if r["original_split"] != "train"]
    tr_old, va_old, te_old = p28.build_split(train_old, test_old)
    old_ids = {id(r): i for i, r in enumerate(train_old)}
    test_ids = {id(r): i for i, r in enumerate(test_old)}
    def select(old_rows, pool):
        return [pool[old_ids[id(r)] if id(r) in old_ids else test_ids[id(r)]] for r in old_rows]
    return {"train": select(tr_old, train_new), "val": select(va_old, train_new), "test": select(te_old, test_new)}, {
        "train": tr_old, "val": va_old, "test": te_old,
    }


def normalized(rec, p25):
    return p25.normalize_pairs(rec["pairs"])


def make_manifests(records, pools, seed, p25, p24):
    rng = random.Random(seed + 10000)
    manifests = {}
    for split, recs in records.items():
        manifests[split] = []
        for rec, pool in zip(recs, pools[split]):
            truth = normalized(rec, p25)
            positive = sorted(truth & pool)
            mined = sorted({tuple(sorted(p)) for p in p24.mine_negs(rec, rng, 3)
                            if p[1] - p[0] >= 4 and tuple(sorted(p)) not in truth})
            pool_negative = sorted(pool - truth)
            target = min(3 * len(positive), len(mined), len(pool_negative))
            a = sorted(rng.sample(mined, target))
            b = sorted(rng.sample(pool_negative, target))
            if len(a) != target or len(b) != target or len(set(a)) != target or len(set(b)) != target:
                raise RuntimeError("negative manifest mismatch")
            manifests[split].append({"positive": positive, "mined": a, "pool": b, "target": target,
                                     "overlap": len(set(a) & set(b))})
    return manifests


def manifest_signature(manifests):
    return hashlib.sha256(json.dumps(manifests, sort_keys=True).encode()).hexdigest()


def sequence_loss(net, hidden, rec, manifest, arm, device, p25):
    pairs = manifest["positive"] + manifest[arm]
    if not pairs:
        return None
    labels = [1.0] * len(manifest["positive"]) + [0.0] * len(manifest[arm])
    features = p25.pair_features(torch.tensor(hidden, device=device), rec["ids"], pairs)
    logits = net(features).squeeze(-1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(labels, device=device))
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite readout loss")
    return loss


def train_head(budget, hidden, records, pools, seed, arm, device, out, args, p25, p24):
    path = out / f"head_{budget}_{arm}_seed{seed}.pt"
    info_path = out / f"head_{budget}_{arm}_seed{seed}.json"
    if path.exists() and info_path.exists():
        net = p25.JointMLP(hidden["train"][0].shape[1]).to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        info = json.loads(info_path.read_text())
        if info.get("budget") != budget:
            raise RuntimeError("readout checkpoint budget mismatch")
        if info["checkpoint_sha256"] != sha(path):
            raise RuntimeError("readout checkpoint hash mismatch")
        return net.eval(), info
    if path.exists() or info_path.exists():
        raise RuntimeError("incomplete readout checkpoint; use a fresh attempt")
    torch.manual_seed(seed)
    net = p25.JointMLP(hidden["train"][0].shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    shuffle = random.Random(seed)
    manifests = make_manifests(records, pools, seed, p25, p24)
    best_loss, best_epoch, best_state = float("inf"), -1, None
    curve = []
    for epoch in range(args.max_epochs):
        order = list(range(len(records["train"])))
        shuffle.shuffle(order)
        net.train()
        total, count = 0.0, 0
        for i in order:
            rec, manifest = records["train"][i], manifests["train"][i]
            loss = sequence_loss(net, hidden["train"][i], rec, manifest, arm, device, p25)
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
            for h, rec, manifest in zip(hidden["val"], records["val"], manifests["val"]):
                loss = sequence_loss(net, h, rec, manifest, arm, device, p25)
                if loss is None:
                    continue
                val_total += float(loss)
                val_count += 1
        if count == 0 or val_count == 0:
            raise RuntimeError("empty training or validation manifest")
        row = {"epoch": epoch, "train": total / count, "val": val_total / val_count,
               "train_sequences": count, "val_sequences": val_count}
        curve.append(row)
        print(f"P284 {arm} seed={seed} epoch={epoch} train={row['train']:.6f} val={row['val']:.6f}", flush=True)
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
    info = {"budget": budget, "arm": arm, "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_loss,
            "epochs": len(curve), "optimizer_steps": sum(r["train_sequences"] for r in curve),
            "curve": curve, "checkpoint_sha256": sha(path),
            "manifest_sha256": manifest_signature(manifests)}
    dump(info_path, info)
    dump(out / f"manifest_{arm}_seed{seed}.json", manifests)
    return net, info


def extract_hidden(model, checkpoint, records, device, p25):
    model = model.to(device).half().eval()
    layers = [int(checkpoint["cfg"]["arch"]["n_layers"]) // 3,
              int(checkpoint["cfg"]["arch"]["n_layers"]) // 2,
              (2 * int(checkpoint["cfg"]["arch"]["n_layers"])) // 3,
              int(checkpoint["cfg"]["arch"]["n_layers"]) - 1]
    return {name: p25.collect_hidden(model, recs, layers, device) for name, recs in records.items()}


def cache_hidden(path, hidden, metadata):
    if path.exists():
        old = json.loads(path.with_suffix(".json").read_text())
        if old != metadata:
            raise RuntimeError("hidden cache metadata mismatch")
        return
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **{f"{split}_{i}": h for split, rows in hidden.items() for i, h in enumerate(rows)})
    tmp.replace(path)
    dump(path.with_suffix(".json"), metadata)


def read_hidden(path, records, metadata):
    if json.loads(path.with_suffix(".json").read_text()) != metadata:
        raise RuntimeError("hidden cache metadata mismatch")
    with np.load(path) as data:
        return {split: [data[f"{split}_{i}"] for i in range(len(recs))] for split, recs in records.items()}


def average_precision(truth, pool, scores):
    positive = sorted(truth & pool)
    if not positive:
        return None
    values = np.array([scores[p] for p in sorted(pool)])
    good = np.array([scores[p] for p in positive])
    ranks = (good[None, :] >= good[:, None]).sum(axis=1)
    ties = (values[None, :] >= good[:, None]).sum(axis=1)
    return float(np.mean(ranks / ties))


def paired_contrast(rows, value, p25):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["index"], {})[(row["budget"], row["arm"], row["seed"])] = row[value]
    per_seq = []
    for index, cell in grouped.items():
        means = {}
        complete = True
        for key in ((b, a) for b in BUDGETS for a in ARMS):
            vals = [v for (b, a, s), v in cell.items() if (b, a) == key and v is not None and np.isfinite(v)]
            if len(vals) != 3:
                complete = False
                break
            means[key] = np.mean(vals)
        if len(cell) != 12 or not complete:
            continue
        long = (means[("5.9B", "pool")] - means[("5.9B", "mined")]) - (means[("2B", "pool")] - means[("2B", "mined")])
        per_seq.append({"index": index, "interaction": float(long),
                        "budget_pool": float(means[("5.9B", "pool")] - means[("2B", "pool")]),
                        "budget_mined": float(means[("5.9B", "mined")] - means[("2B", "mined")])})
    values = [r["interaction"] for r in per_seq]
    rng = np.random.default_rng(8401)
    boot = rng.choice(values, (args_draws, len(values)), replace=True).mean(axis=1)
    return {"n_sequences": len(values), "mean": float(np.mean(values)),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(), "per_sequence": per_seq}


args_draws = 2000


def run(args):
    global BUDGETS
    BUDGETS = dict(zip(("2B", "5.9B"), SCALE_RUNS[args.scale]))
    if not torch.cuda.is_available() and not args.smoke:
        raise RuntimeError("CUDA required")
    p25, p26, v9, p28, p31 = load_modules(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary exists; test already evaluated")
    if args.smoke:
        records, pools = make_synthetic(args, p25)
        hidden_split = {split: [np.random.default_rng(100 + i).normal(size=(len(r["ids"]), 16)).astype("float32")
                                for i, r in enumerate(recs)] for split, recs in records.items()}
        hidden = {budget: hidden_split for budget in BUDGETS}
        teacher_meta = {"smoke": True}
    else:
        base = Path(args.base)
        data = base / "data/bpRNA_parsed.parquet"
        if sha(data) != DATA_SHA:
            raise RuntimeError("bpRNA parquet hash mismatch")
        legacy, fixed = records_from_parquet(data, p25)
        records, legacy_records = prepare_split(legacy, fixed, p28)
        for split in records:
            if p28.split_signature(legacy_records[split]) != json.loads((base / "results/P2_28_solver_benchmark/provenance.json").read_text())["split"]["signatures"][split]["sha256"]:
                raise RuntimeError("historical split signature mismatch")
        pools = make_synthetic_pools(records, p25)
        teacher_path = out / "teacher.pt"
        teacher_info_path = out / "teacher.json"
        if teacher_path.exists() and teacher_info_path.exists():
            teacher_info = json.loads(teacher_info_path.read_text())
            teacher = p25.JointMLP(int(teacher_info["dim"])).to(args.device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=args.device, weights_only=True))
            if teacher_info["checkpoint_sha256"] != sha(teacher_path) or teacher_info["seed"] != args.teacher_seed:
                raise RuntimeError("teacher checkpoint identity mismatch")
            teacher.eval()
            teacher_hidden, _ = v9.load_p28_hidden(base / "results/P2_28_solver_benchmark/hidden_cache", legacy_records,
                                                    [9, 14, 18, 27],
                                                    "0631ccb128900f84eb02fb0c4396ae1de5b2330d1ea003465f4134098e63512d",
                                                    "RNA-Sc-650M_s17")
        else:
            if teacher_path.exists() or teacher_info_path.exists():
                raise RuntimeError("incomplete teacher checkpoint; use a fresh attempt")
            teacher_cache = base / "results/P2_28_solver_benchmark/hidden_cache"
            teacher_hidden, _ = v9.load_p28_hidden(teacher_cache, legacy_records, [9, 14, 18, 27],
                                                   "0631ccb128900f84eb02fb0c4396ae1de5b2330d1ea003465f4134098e63512d", "RNA-Sc-650M_s17")
            teacher_dim = int(teacher_hidden["train"][0].shape[1])
            torch.manual_seed(args.teacher_seed)
            teacher = p25.JointMLP(teacher_dim).to(args.device)
            opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            rng = random.Random(args.teacher_seed)
            for epoch in range(args.teacher_epochs):
                order = list(range(len(records["train"])))
                rng.shuffle(order)
                teacher.train()
                for i in order:
                    rec = records["train"][i]
                    pos = rec["pairs"]
                    if not pos:
                        continue
                    neg = p24_mine(rec, rng, p25, v9)
                    feats = p25.pair_features(torch.tensor(teacher_hidden["train"][i], device=args.device), rec["ids"], pos + neg)
                    labels = torch.tensor([1.0] * len(pos) + [0.0] * len(neg), device=args.device)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(teacher(feats).squeeze(-1), labels)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                print(f"P284 teacher epoch={epoch}", flush=True)
            teacher.eval()
            torch.save(teacher.state_dict(), teacher_path)
            dump(teacher_info_path, {"seed": args.teacher_seed, "epochs": args.teacher_epochs,
                                     "checkpoint_sha256": sha(teacher_path), "dim": teacher_dim})
        pool_path = out / "candidate_pools.json"
        if pool_path.exists():
            doc = json.loads(pool_path.read_text())
            pools = {split: [{tuple(p) for p in pool} for pool in doc[split]] for split in records}
            if [len(pools[k]) for k in records] != [len(records[k]) for k in records]:
                raise RuntimeError("frozen candidate pool count mismatch")
        else:
            pools = {split: v9.make_pools(teacher, teacher_hidden[split], records[split], args.device) if not args.smoke else pools[split]
                     for split in records}
            dump(pool_path, {k: [sorted(p) for p in v] for k, v in pools.items()})
        del teacher
        torch.cuda.empty_cache()
        from rna_sc.probe import load_encoder
        hidden = {}
        for budget, run in BUDGETS.items():
            cache = out / f"hidden_{budget}.npz"
            run_dir = base / "weights" / run
            ck = sorted(run_dir.glob("ckpt_*.pt"), key=lambda p: int(p.name.split("_nt")[1].split("_")[0]))[-1]
            meta = {"checkpoint": ck.name, "sha256": sha(ck), "split_sha256": {k: p28.split_signature(v) for k, v in records.items()},
                    "layers": "avg4", "coordinate_remap": True}
            if args.scale != "100M":
                meta["run"] = run
            if cache.exists():
                hidden[budget] = read_hidden(cache, records, meta)
            else:
                model, checkpoint = load_encoder(str(run_dir))
                hidden[budget] = extract_hidden(model, checkpoint, records, args.device, p25)
                del model
                torch.cuda.empty_cache()
                cache_hidden(cache, hidden[budget], meta)
        teacher_meta = json.loads(teacher_info_path.read_text())
    dump(out / "candidate_pools.json", {k: [sorted(p) for p in v] for k, v in pools.items()})
    all_rows = []
    models = {}
    manifest_by_arm_seed = {}
    for budget in BUDGETS:
        for arm in ARMS:
            for seed in SEEDS:
                net, info = train_head(budget, hidden[budget], records, pools, seed, arm, args.device, out, args, p25, v9.p24)
                key = (arm, seed)
                if key in manifest_by_arm_seed and manifest_by_arm_seed[key] != info["manifest_sha256"]:
                    raise RuntimeError("training pair manifests differ across pre-training budgets")
                manifest_by_arm_seed[key] = info["manifest_sha256"]
                models[(budget, arm, seed)] = (net, info)
    with (out / "training_log.csv").open("w", newline="") as handle:
        fields = ["budget", "arm", "seed", "best_epoch", "epochs", "optimizer_steps", "best_val_loss",
                  "checkpoint_sha256", "manifest_sha256", "implementation_sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (budget, arm, seed), (_, info) in models.items():
            writer.writerow({"budget": budget, "arm": arm, "seed": seed, **{k: info[k] for k in fields[3:-1]},
                             "implementation_sha256": sha(Path(__file__))})
    calibrations = {}
    prior_freeze = json.loads((out / "freeze_manifest.json").read_text()) if (out / "freeze_manifest.json").exists() else None
    if prior_freeze is not None:
        for split, rows in pools.items():
            if v9.pool_signature(rows) != prior_freeze["pool_signatures"][split]:
                raise RuntimeError("resumed candidate pools differ from freeze manifest")
    for (budget, arm, seed), (net, _) in models.items():
        cal_path = out / f"calibration_{budget}_{arm}_{seed}.json"
        if cal_path.exists():
            calibrations[(budget, arm, seed)] = json.loads(cal_path.read_text())
            if prior_freeze is not None and calibrations[(budget, arm, seed)]["params"] != prior_freeze["calibration"][f"{budget}_{arm}_{seed}"]:
                raise RuntimeError("resumed calibration differs from freeze manifest")
            continue
        raw, bonus = v9.arm_scores(net, hidden[budget]["val"], records["val"], args.device)
        params, val_metrics, curve, boundary = p31.calibrate_grid(raw, bonus, records["val"], pools["val"], v9.TEMPERATURES_V2)
        calibrations[(budget, arm, seed)] = {"params": params, "val_metrics": val_metrics, "boundary": boundary}
        dump(cal_path, calibrations[(budget, arm, seed)])
    freeze = {"models": {f"{b}_{a}_{s}": info["checkpoint_sha256"] for (b, a, s), (_, info) in models.items()},
              "pool_signatures": {k: v9.pool_signature(v) for k, v in pools.items()},
              "calibration": {f"{b}_{a}_{s}": c["params"] for (b, a, s), c in calibrations.items()},
              "protocol": "P2.84-development" if args.scale == "100M" else "P2.85-cross-scale-development",
              "scale": args.scale}
    dump(out / "freeze_manifest.json", freeze)
    for (budget, arm, seed), (net, _) in models.items():
        params = calibrations[(budget, arm, seed)]["params"]
        raw_test, bonus_test = v9.arm_scores(net, hidden[budget]["test"], records["test"], args.device)
        metrics = p26.evaluate(raw_test, bonus_test, records["test"], pools["test"], **params)
        for i, (rec, scores) in enumerate(zip(records["test"], raw_test)):
            truth = normalized(rec, p25)
            all_rows.append({"budget": budget, "arm": arm, "seed": seed, "index": i,
                             "AP": average_precision(truth, pools["test"][i], scores),
                             "f1": float(metrics["per_sequence"]["f1"][i]),
                             "precision": float(metrics["per_sequence"]["precision"][i]),
                             "recall": float(metrics["per_sequence"]["recall"][i])})
        print(f"P284 evaluated {budget} {arm} {seed} F1={metrics['f1']:.6f}", flush=True)
    absolute = {}
    for budget in BUDGETS:
        for arm in ARMS:
            subset = [r for r in all_rows if r["budget"] == budget and r["arm"] == arm]
            absolute[f"{budget}_{arm}"] = {metric: float(np.nanmean([r[metric] for r in subset
                                                                        if r[metric] is not None and np.isfinite(r[metric])]))
                                            for metric in ("AP", "f1", "precision", "recall")}
    if any(r["AP"] is not None and not 0 <= r["AP"] <= 1 for r in all_rows):
        raise RuntimeError("AP outside [0,1]")
    summary = {"protocol": "P2.84 development, repaired coordinates and decoder; historical VL0 development panel" if args.scale == "100M" else "P2.85 cross-scale development extension of P2.84; same frozen teacher, pools and manifests; historical VL0 development panel",
               "scale": args.scale, "teacher": teacher_meta, "absolute": absolute, "shared_training_manifests": {f"{a}_{s}": h for (a, s), h in manifest_by_arm_seed.items()},
               "AP_interaction": paired_contrast(all_rows, "AP", p25),
               "F1_interaction": paired_contrast(all_rows, "f1", p25),
               "pool_recall": {k: v9.pool_recall(v, pools[k]) for k, v in records.items()},
               "limitations": ["one encoder seed per budget", "historical development panel, not blind confirmation", "no family cluster manifest"]}
    dump(out / "summary.json", summary)
    with (out / "per_sequence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print("P284_DONE " + json.dumps({"absolute": absolute, "AP_interaction": summary["AP_interaction"]["mean"],
                                      "F1_interaction": summary["F1_interaction"]["mean"]}), flush=True)


def p24_mine(rec, rng, p25, v9):
    return v9.p24.mine_negs(rec, rng, 3)


def make_synthetic_pools(records, p25):
    return {split: [{(i, j) for i in range(len(r["ids"])) for j in range(i + 4, len(r["ids"]))
                     if (i + j) % 3 == 0} | normalized(r, p25) for r in recs] for split, recs in records.items()}


def make_synthetic(args, p25):
    rng = random.Random(84)
    records = {split: [{"ids": [rng.randrange(4) for _ in range(24)],
                        "pairs": [(2, 18), (5, 15)]} for _ in range(count)]
               for split, count in (("train", 8), ("val", 4), ("test", 4))}
    return records, make_synthetic_pools(records, p25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--scale", choices=sorted(SCALE_RUNS), default="100M")
    parser.add_argument("--base", type=Path, default=Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--teacher-seed", type=int, default=8401)
    parser.add_argument("--teacher-epochs", type=int, default=6)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--improve-eps", type=float, default=1e-5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.device = "cpu"
        args.max_epochs = 2
        args.teacher_epochs = 1
    run(args)


if __name__ == "__main__":
    main()
