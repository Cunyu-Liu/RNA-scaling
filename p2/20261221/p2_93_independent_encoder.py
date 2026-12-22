"""Fit frozen-pool AP readouts on the original P2.93 and P2.94 encoder checkpoints."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import p2_84_budget_readout as p84
import p2_92_matched_readout as p92


# Nominal recipe, warmup and exact saved checkpoint used in P2.92.
RECIPES = {"2B": (2_000_000_000, 10_000_000, 1_900_122_218),
           "5.9B": (5_900_000_000, 29_500_000, 5_800_296_014)}
SMALL_SCALE_NT = {"1M": 1_900_121_822, "10M": 1_900_171_155}


def run(args, out):
    p25, _, _, p28, _ = p84.load_modules(args.src)
    from rna_sc.probe import load_encoder

    nominal, warmup, nt = RECIPES[args.budget]
    arms = p84.ARMS
    if args.scale in SMALL_SCALE_NT:
        if (args.encoder_seed, args.budget) != (17, "2B"):
            raise ValueError("the small-scale series uses the original seed-17 short recipe")
        nt = SMALL_SCALE_NT[args.scale]
        arms = p92.ARMS
    model, checkpoint = load_encoder(str(args.run_dir), nt)
    cfg = checkpoint["cfg"]
    identity = (cfg["model_id"], cfg["seed"], cfg["budget_nt"], cfg["warmup_nt"],
                cfg["corpus_tag"], checkpoint["nt"])
    if identity != (f"RNA-Sc-{args.scale}", args.encoder_seed, nominal, warmup, "full", nt):
        raise ValueError(f"checkpoint does not match the requested original recipe: {identity}")
    source = args.run_dir / f"ckpt_nt{nt:09d}_step{checkpoint['step']:06d}.pt"
    if not source.is_file():
        raise ValueError(f"could not identify the selected checkpoint: {source}")

    dev, pools = p92.load_dev(args.base, p25, p28)
    panel = p92.read(args.panel / "panel_records.json")
    candidates = [set(map(tuple, row)) for row in p92.read(args.panel / "panel_pools.json")]
    if len(panel) != len(candidates) or (len(panel), len({r["family"] for r in panel})) != (49, 31):
        raise ValueError("expected the frozen P2.92 confirmation panel")
    hidden = p84.extract_hidden(model, checkpoint, {"train": dev["train"], "new": panel}, args.device, p25)
    del model, checkpoint
    train = p92.encode_inputs(hidden["train"], dev["train"], args.device)
    test = p92.encode_inputs(hidden["new"], panel, args.device)
    del hidden

    folder = p92.scale_dirs(args.base, "100M")
    logs = []
    for seed in p84.SEEDS:
        manifest = p92.read(folder / f"manifest_mined_seed{seed}.json")["train"]
        for arm in arms:
            source_arm = "mined" if arm == "bilinear" else arm
            schedule = p92.training_schedule(dev["train"], pools["train"], manifest, seed, source_arm)
            counts = schedule[3]
            if (counts["train_rnas"], counts["steps"], counts["positive_presentations"],
                counts["negative_presentations"]) != (898, 1356, 207660, 713219):
                raise ValueError(f"training exposure differs from P2.92: {counts}")
            torch.manual_seed(seed)
            head = p92.make_net(arm, train[0].shape[1], args.device, p25)
            curve = p92.fit(train, schedule, head, arm)
            log = dict(encoder_seed=args.encoder_seed, budget=args.budget, arm=arm, seed=seed, **counts)
            logs.append(log)
            torch.save(dict(weights=head.cpu().state_dict(), log=log, epoch_loss=curve),
                       out / f"head_{arm}_{seed}.pt")
            print(f"s{args.encoder_seed} {args.budget} {arm} head {seed} fitted", flush=True)
    p92.write_csv(out / "training_log.csv", logs)
    p84.dump(out / "freeze.json", dict(scale=args.scale, encoder_seed=args.encoder_seed, budget=args.budget,
             checkpoint=str(source), valid_nt=nt, warmup_nt=warmup, config=cfg,
             panel_dir=str(args.panel), readout_seeds=list(p84.SEEDS)))

    pairs = [sorted(row) for row in candidates]
    rows = []
    for log in logs:
        arm, seed = log["arm"], log["seed"]
        saved = torch.load(out / f"head_{arm}_{seed}.pt", map_location="cpu", weights_only=True)
        head = p92.make_net(arm, test[0].shape[1], args.device, p25)
        head.load_state_dict(saved["weights"])
        scores = p92.pool_scores(head, test, panel, pairs, arm)
        for i, (record, pool, score) in enumerate(zip(panel, candidates, scores)):
            ap = p84.average_precision(p25.normalize_pairs(record["pairs"]), pool, score)
            if ap is None:
                raise ValueError(f"missing AP for previously eligible panel row {i}")
            rows.append(dict(encoder_seed=args.encoder_seed, budget=args.budget, arm=arm, seed=seed,
                             index=i, family=record["family"], AP=ap))
    p92.write_csv(out / "per_sequence_new.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("src", "base", "panel", "run-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--encoder-seed", type=int, required=True)
    parser.add_argument("--scale", choices=("100M", *SMALL_SCALE_NT), default="100M")
    parser.add_argument("--budget", choices=RECIPES, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    seed_dir = args.out / f"s{args.encoder_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    target = seed_dir / args.budget
    if target.exists():
        parser.error(f"completed output already exists: {target}")
    with TemporaryDirectory(dir=seed_dir, prefix="working-") as tmp:
        out = Path(tmp) / args.budget
        out.mkdir()
        run(args, out)
        out.rename(target)


if __name__ == "__main__":
    main()
