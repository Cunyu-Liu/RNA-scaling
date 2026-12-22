"""Fit and score fixed-exposure readouts using the frozen P2.84–91 inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import p2_84_budget_readout as p84
import p2_84_accel as accel
from p2_86_full_pool_readout import scale_dirs
from p2_87_bilinear_baseline import Bilinear

ARMS = ("bilinear", "mined", "pool", "fullpool")
BUDGETS = ("2B", "5.9B")
EPOCHS = 12
BATCH_RNAS = 8
THRESHOLDS = tuple(range(-4, 5))


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def training_schedule(records, pools, manifest, seed, arm):
    """Identical RNAs and labels in each update. Only negative identities vary."""
    offsets = np.cumsum([0] + [len(r["ids"]) for r in records])
    # Independent generators keep batch order, negative positions and seed fixed across arms.
    rng = np.random.default_rng(seed)
    ordering = np.random.default_rng(seed + 10000)
    lists = {}
    for i, (rec, pool, m) in enumerate(zip(records, pools, manifest)):
        positives = m["positive"]
        if not positives or not m["target"]:
            continue
        truth = set(map(tuple, rec["pairs"]))
        full = sorted(pool - truth)
        if set(map(tuple, positives)) != pool & truth:
            raise ValueError(f"candidate and training positives disagree at RNA {i}")
        source = full if arm == "fullpool" else m[arm]
        negatives = np.asarray(source, dtype=np.int64)
        # Cycle the fixed subsets to fill the same slots as one complete pass through the pool.
        idx = np.arange(len(full)) % len(negatives)
        rng.shuffle(idx)
        lists[i] = (np.asarray(positives) + offsets[i], negatives[idx] + offsets[i])

    batches, labels, ends = [], [], [0]
    positive_count = negative_count = 0
    for epoch in range(EPOCHS):
        order = ordering.permutation(list(lists))
        for start in range(0, len(order), BATCH_RNAS):
            batch = order[start:start + BATCH_RNAS]
            for i in batch:
                pos, neg = lists[i]
                part = neg[epoch::EPOCHS]
                pairs = np.concatenate((pos, part))
                yw = np.empty((len(pairs), 2), dtype=np.float32)
                yw[:, 0] = 0
                yw[:len(pos), 0] = 1
                yw[:, 1] = 1.0 / (len(batch) * len(pairs))
                batches.append(pairs)
                labels.append(yw)
                positive_count += len(pos)
                negative_count += len(part)
            ends.append(positive_count + negative_count)
    counts = dict(train_rnas=len(lists), epochs=EPOCHS, steps=len(ends) - 1,
                  positive_presentations=positive_count, negative_presentations=negative_count,
                  unique_negatives=sum(len(v[1]) if arm == "fullpool" else len(manifest[i][arm])
                                       for i, v in lists.items()))
    return np.concatenate(batches), np.concatenate(labels), ends, counts


def encode_inputs(hidden, records, device):
    lengths = np.asarray([len(r["ids"]) for r in records], dtype=np.int64)
    if [len(h) for h in hidden] != lengths.tolist():
        raise ValueError("hidden lengths do not match panel order")
    h = torch.from_numpy(np.concatenate(hidden)).to(device)
    ids = torch.tensor(np.concatenate([r["ids"] for r in records]), device=device)
    return h, F.one_hot(ids, 4).float(), torch.tensor(np.repeat(lengths, lengths), device=device)


def pair_logits(net, inputs, indices, arm):
    h, bases, lengths = inputs
    left, right = indices.unbind(1)
    distance = right - left
    if arm == "bilinear":
        return ((h[left] @ net.W) * h[right]).sum(dim=1) + net.dist(distance.clamp(max=net.db-1)).flatten()
    features = torch.cat((h[left], h[right], (distance / lengths[left])[:, None],
                          bases[left], bases[right]), dim=1)
    return net(features).flatten()


def fit(inputs, schedule, net, arm):
    ij, yw, ends, counts = schedule
    ij = torch.from_numpy(ij).to(inputs[0].device)
    yw = torch.from_numpy(yw).to(inputs[0].device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    net.train()
    batches_per_epoch = counts["steps"] // EPOCHS
    curve, losses = [], []
    for step, (a, b) in enumerate(zip(ends, ends[1:]), 1):
        logits = pair_logits(net, inputs, ij[a:b], arm)
        loss = F.binary_cross_entropy_with_logits(logits, yw[a:b, 0], weight=yw[a:b, 1], reduction="sum")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
        if step % batches_per_epoch == 0:
            curve.append(float(torch.stack(losses).mean()))
            if not np.isfinite(curve[-1]):
                raise ValueError("non-finite training loss")
            losses.clear()
    return curve


@torch.no_grad()
def pool_scores(net, inputs, records, pool_lists, arm):
    net.eval()
    lengths = [len(r["ids"]) for r in records]
    offsets = np.cumsum([0] + lengths)
    local = [np.asarray(p, dtype=np.int64).reshape(-1, 2) for p in pool_lists]
    ij = torch.from_numpy(np.concatenate([p + o for p, o in zip(local, offsets)])).to(inputs[0].device)
    scores = torch.cat([pair_logits(net, inputs, chunk, arm) for chunk in ij.split(4096)]).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("non-finite candidate score")
    raw, start = [], 0
    for n, pairs in zip(lengths, local):
        matrix = np.full((n, n), -1e9, dtype=np.float32)
        matrix[pairs[:, 0], pairs[:, 1]] = scores[start:start + len(pairs)]
        raw.append(matrix)
        start += len(pairs)
    return raw


def panel_objects(records, pools, p26):
    return [sorted(p) for p in pools], [p26.bonus_matrix(r["ids"]) for r in records]


def cal_params(threshold):
    return dict(temperature=1., length_thresholds=[threshold] * 3, distance_offsets=[0.] * 3)


def load_dev(base, p25, p28):
    old, fixed = p84.records_from_parquet(base / "data/bpRNA_parsed.parquet", p25)
    records, _ = p84.prepare_split(old, fixed, p28)
    folder = scale_dirs(base, "100M")
    pools = {k: [set(map(tuple, row)) for row in v] for k, v in read(folder / "candidate_pools.json").items()}
    return records, pools


def load_dev_hidden(base, scale, budget, records, p28, splits):
    folder = scale_dirs(base, scale)
    meta = read(folder / f"hidden_{budget}.json")
    if any(meta["split_sha256"][s] != p28.split_signature(records[s]) for s in splits):
        raise ValueError("P2.84 hidden cache and record split disagree")
    with np.load(folder / f"hidden_{budget}.npz") as data:
        return {s: [data[f"{s}_{i}"] for i in range(len(records[s]))] for s in splits}


def make_net(arm, dim, device, p25):
    return (Bilinear(dim) if arm == "bilinear" else p25.JointMLP(dim)).to(device)


def train(args, p25, p26, p28):
    out = args.out / args.scale
    out.mkdir(parents=True, exist_ok=True)
    records, pools = load_dev(args.base, p25, p28)
    val_pairs, val_bonus = panel_objects(records["val"], pools["val"], p26)
    folder = scale_dirs(args.base, "100M")
    logs, calibrations = [], {}
    for budget in BUDGETS:
        hidden = load_dev_hidden(args.base, args.scale, budget, records, p28, ("train","val"))
        inputs = encode_inputs(hidden["train"], records["train"], args.device)
        val = encode_inputs(hidden["val"], records["val"], args.device)
        for seed in p84.SEEDS:
            manifest = read(folder / f"manifest_mined_seed{seed}.json")["train"]
            for arm in ARMS:
                key = f"{budget}_{arm}_{seed}"
                path = out / f"head_{key}.pt"
                if path.exists():
                    result = torch.load(path, map_location="cpu", weights_only=True)
                else:
                    source = "mined" if arm == "bilinear" else arm
                    schedule = training_schedule(records["train"], pools["train"], manifest, seed, source)
                    torch.manual_seed(seed)
                    net = make_net(arm, inputs[0].shape[1], args.device, p25)
                    curve = fit(inputs, schedule, net, arm)
                    raw = pool_scores(net, val, records["val"], val_pairs, arm)
                    grid = []
                    for t in THRESHOLDS:
                        metrics = p26.evaluate(raw, val_bonus, records["val"], pools["val"], **cal_params(t))
                        grid.append([metrics["f1"], metrics["precision"]])
                    best = max(range(len(grid)), key=grid.__getitem__)
                    log = dict(scale=args.scale, budget=budget, arm=arm, seed=seed, **schedule[3],
                               threshold=THRESHOLDS[best], val_f1=grid[best][0])
                    result = dict(weights=net.cpu().state_dict(), log=log, val_grid=grid, epoch_loss=curve)
                    tmp = path.with_suffix(".pt.tmp")
                    torch.save(result, tmp)
                    tmp.replace(path)
                logs.append(result["log"])
                calibrations[key] = {"threshold": logs[-1]["threshold"], "val_grid_f1_precision": result["val_grid"],
                                     "epoch_loss": result["epoch_loss"]}
                print(f"fit {args.scale} {key} steps={logs[-1]['steps']} val_f1={logs[-1]['val_f1']:.4f}", flush=True)
    counts = {(r["train_rnas"], r["steps"], r["positive_presentations"], r["negative_presentations"]) for r in logs}
    if len(counts) != 1 or len(logs) != 24:
        raise ValueError("incomplete or unequal training exposure")
    write_csv(out / "training_log.csv", logs)
    p84.dump(out / "freeze.json", {"scale": args.scale, "thresholds": THRESHOLDS, "heads": calibrations})


def score(args, p25, p26, p28):
    out = args.out / args.scale
    freeze = read(out / "freeze.json")
    panel = args.panel
    if panel == "dev":
        dev, dev_pools = load_dev(args.base, p25, p28)
        records, pools = dev["test"], dev_pools["test"]
    else:
        paths = {"test": args.base / "results/P2_90_heldout_test",
                 "archive": args.base / "results/P2_91_external_family", "new": args.new_panel}
        folder = paths[panel]
        records = read(folder / "panel_records.json")
        for r in records:
            r["pairs"] = list(map(tuple, r["pairs"]))
        pools = [set(map(tuple, row)) for row in read(folder / "panel_pools.json")]
    lists, bonuses = panel_objects(records, pools, p26)
    rows = []
    for budget in BUDGETS:
        if panel == "dev":
            hidden = load_dev_hidden(args.base, args.scale, budget, dev, p28, ("test",))["test"]
        else:
            with np.load(folder / f"panel_hidden_{args.scale}_{budget}.npz") as f:
                hidden = [f[f"seq_{i}"] for i in range(len(records))]
        inputs = encode_inputs(hidden, records, args.device)
        for arm in ARMS:
            for seed in p84.SEEDS:
                key = f"{budget}_{arm}_{seed}"
                head = torch.load(out / f"head_{key}.pt", map_location="cpu", weights_only=True)
                net = make_net(arm, inputs[0].shape[1], args.device, p25)
                net.load_state_dict(head["weights"])
                raw = pool_scores(net, inputs, records, lists, arm)
                t = freeze["heads"][key]["threshold"]
                f1 = p26.evaluate(raw, bonuses, records, pools, **cal_params(t))["per_sequence"]["f1"]
                for i, (rec, pool, scores) in enumerate(zip(records, pools, raw)):
                    rows.append(dict(budget=budget, arm=arm, seed=seed, index=i, family=rec.get("family", ""),
                                     AP=p84.average_precision(p25.normalize_pairs(rec["pairs"]), pool, scores),
                                     f1=f1[i]))
    write_csv(out / f"per_sequence_{panel}.csv", rows)
    print(f"scored {args.scale} {panel}: {len(rows)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train","score"))
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", choices=tuple(p84.SCALE_RUNS), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--panel", choices=("dev","test","archive","new"))
    parser.add_argument("--new-panel", type=Path)
    args = parser.parse_args()
    if args.action == "score" and (not args.panel or (args.panel == "new" and not args.new_panel)):
        parser.error("scoring requires --panel and, for new, --new-panel")
    p25, p26, _, p28, _ = p84.load_modules(args.src)
    accel.patch(p25, p26)
    if args.action == "train":
        train(args, p25, p26, p28)
    else:
        score(args, p25, p26, p28)


if __name__ == "__main__":
    main()
