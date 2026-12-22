"""Fit frozen-pool readouts on the P2.95 recovered-corpus seed-29 pair."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import p2_84_budget_readout as p84
import p2_92_matched_readout as p92


RECIPES = {"2B": (2_000_000_000, 10_000_000),
           "5.9B": (5_900_000_000, 29_500_000)}
ARMS = ("mined", "pool")
EXPECTED_EXPOSURE = (898, 1356, 207660, 713219)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_endpoint(run_dir, scale, seed, budget, corpus_sha256):
    nominal, warmup = RECIPES[budget]
    manifest_path = run_dir / "manifest.json"
    manifest = p92.read(manifest_path)
    cfg = manifest["config"]
    if (manifest.get("status") != "DONE" or manifest.get("cpu_fallback_count") != 0
            or int(manifest.get("final_nt") or 0) < nominal):
        raise ValueError(f"incomplete or invalid training manifest: {manifest_path}")
    if (cfg["model_id"], seed, cfg["budget_nt"], cfg["warmup_nt"], cfg["corpus_tag"],
            cfg["batch_nt"], cfg["context_nt"], cfg["lr"], cfg["mlm_p"],
            cfg["val_split"]) != (f"RNA-Sc-{scale}", seed, nominal, warmup, "full",
                                  16384, 1024, 0.0003, 0.15, "validation"):
        raise ValueError(f"training recipe mismatch: {manifest_path}")
    if cfg.get("smoke_nt") is not None or manifest.get("early_stop_patience") not in (None, 0):
        raise ValueError(f"smoke or early-stop run cannot be a primary encoder: {manifest_path}")
    checkpoints = manifest.get("checkpoints") or []
    if not checkpoints:
        raise ValueError(f"no saved checkpoint: {manifest_path}")
    last = checkpoints[-1]
    nt = int(last["nt"])
    if nt >= nominal or nt <= nominal - 200_000_000:
        raise ValueError(f"terminal checkpoint outside the expected final 100M interval: {nt}")
    source = run_dir / Path(last["path"]).name
    if not source.is_file():
        raise ValueError(f"terminal checkpoint file is missing: {source}")
    return dict(nominal=nominal, warmup=warmup, nt=nt, step=int(last["step"]),
                source=source, manifest_path=manifest_path, manifest=manifest,
                manifest_sha256=sha256(manifest_path),
                checkpoint_sha256=sha256(source), corpus_sha256=corpus_sha256)


def run(args, out, endpoint):
    p25, _, _, p28, _ = p84.load_modules(args.src)
    from rna_sc.probe import load_encoder

    model, checkpoint = load_encoder(str(args.run_dir), endpoint["nt"])
    cfg = checkpoint["cfg"]
    identity = (cfg["model_id"], cfg["seed"], cfg["budget_nt"], cfg["warmup_nt"],
                cfg["corpus_tag"], checkpoint["nt"])
    if identity != (f"RNA-Sc-{args.scale}", args.encoder_seed, endpoint["nominal"],
                    endpoint["warmup"], "full", endpoint["nt"]):
        raise ValueError(f"checkpoint does not match the requested recovered recipe: {identity}")
    if checkpoint.get("seed") != args.encoder_seed or checkpoint.get("step") != endpoint["step"]:
        raise ValueError("checkpoint seed/step disagrees with its training manifest")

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
        for arm in ARMS:
            source_arm = "mined" if arm == "bilinear" else arm
            schedule = p92.training_schedule(dev["train"], pools["train"], manifest, seed, source_arm)
            counts = schedule[3]
            if (counts["train_rnas"], counts["steps"], counts["positive_presentations"],
                counts["negative_presentations"]) != EXPECTED_EXPOSURE:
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
    p84.dump(out / "freeze.json", dict(
        scale=args.scale, encoder_seed=args.encoder_seed, budget=args.budget,
        checkpoint=str(endpoint["source"]), checkpoint_step=endpoint["step"],
        checkpoint_sha256=endpoint["checkpoint_sha256"],
        run_manifest=str(endpoint["manifest_path"]),
        run_manifest_sha256=endpoint["manifest_sha256"],
        run_final_nt=int(endpoint["manifest"]["final_nt"]),
        corpus_sha256=endpoint["corpus_sha256"], valid_nt=endpoint["nt"],
        warmup_nt=endpoint["warmup"], config=cfg,
        panel_dir=str(args.panel), readout_seeds=list(p84.SEEDS),
        readout_arms=list(ARMS)))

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
    parser.add_argument("--scale", default="100M", choices=("100M",))
    parser.add_argument("--budget", choices=RECIPES, required=True)
    parser.add_argument("--corpus-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.corpus_sha256 != "bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658":
        raise ValueError("expected the P2.95 recovered-corpus SHA-256")
    endpoint = load_endpoint(args.run_dir, args.scale, args.encoder_seed, args.budget, args.corpus_sha256)
    seed_dir = args.out / f"s{args.encoder_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    target = seed_dir / args.budget
    if target.exists():
        parser.error(f"completed output already exists: {target}")
    with TemporaryDirectory(dir=seed_dir, prefix="working-") as tmp:
        out = Path(tmp) / args.budget
        out.mkdir()
        run(args, out, endpoint)
        out.rename(target)


if __name__ == "__main__":
    main()
