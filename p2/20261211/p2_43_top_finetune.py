#!/usr/bin/env python3
from __future__ import annotations

"""P2.43 — 顶层部分微调 + 配对头（刷分杠杆②，v14 候选）。

预注册 `prereg/P2_43_top_finetune.md`（已冻结）。
PW=v10 冻结 JointMLP 点级 pool-BCE 精确复现（v9.train_arm，frozen hidden cache）。
FT=冻结 encoder L0-23，微调 blocks[24:28]+JointMLP 头；表征=微调后 top4 均值；
候选池=冻结 v7 老师在冻结 avg4 上 top-10（固定池）；pool-BCE，AdamW 顶层 lr1e-4/头 lr1e-3。
种子{2701,2702,2703}，扩展网格 validation-only 校准，非交叉 DP，freeze 后 test 一次。
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_31_crossfit_attribution as p31  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_43_top_finetune"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["PW", "FT"]
CANDIDATE = "FT"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FT_PW": 4301, "delta_FT_v8": 4302}
GRID_EXT = list(v9.TEMPERATURES_V2)
MAX_EPOCHS = 60
PATIENCE = 6
IMPROVE_EPS = 1e-5
FT_LR = 1e-4
HEAD_LR = 1e-3
WD = 0.01
TOP_LAYERS = [24, 25, 26, 27]
V10_MEAN = 0.6117
V10_TOL = 0.01


def load_frozen_encoder(device):
    from rna_sc.probe import load_encoder
    enc, ck = load_encoder(str(p25.WEIGHTS))
    enc = enc.to(device)
    for p in enc.parameters():
        p.requires_grad = False
    for li in TOP_LAYERS:
        for p in enc.blocks[li].parameters():
            p.requires_grad = True
    return enc, ck


def encode_ft(enc, ids, device, grad):
    x = torch.tensor([ids], device=device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    use_amp = str(device).startswith("cuda")
    with ctx:
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = enc(x, return_all_hiddens=True)
                top4 = torch.stack([out[2][li][0] for li in TOP_LAYERS]).mean(0).float()
        else:
            out = enc(x, return_all_hiddens=True)
            top4 = torch.stack([out[2][li][0] for li in TOP_LAYERS]).mean(0).float()
    return top4


def train_ft(enc, head, recs_tr, pools_tr, recs_val, pools_val, device, seed, tag):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([
        {"params": [p for li in TOP_LAYERS for p in enc.blocks[li].parameters()], "lr": FT_LR},
        {"params": head.parameters(), "lr": HEAD_LR}], weight_decay=WD)
    rng = random.Random(seed)
    curve = []
    best_loss = float("inf")
    best_epoch = -1
    best_state = None
    skipped_train = v9.no_true_counts(recs_tr, pools_tr)
    skipped_val = v9.no_true_counts(recs_val, pools_val)

    def seq_loss(ids, rec, pool, grad):
        pairs = sorted(pool)
        if not pairs:
            return None
        true = p25.normalize_pairs(rec["pairs"])
        labels = [1.0 if p in true else 0.0 for p in pairs]
        if not any(labels):
            return None
        h = encode_ft(enc, ids, device, grad)
        feats = p25.pair_features(h, ids, pairs)
        logits = head(feats).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite FT logits {tag}")
        target = torch.tensor(labels, device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite FT loss {tag}")
        return loss

    for epoch in range(MAX_EPOCHS):
        order = list(range(len(recs_tr)))
        rng.shuffle(order)
        enc.train(); head.train()
        total = 0.0; count = 0
        for si in order:
            loss = seq_loss(recs_tr[si]["ids"], recs_tr[si], pools_tr[si], True)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()); count += 1
        enc.eval(); head.eval()
        vtotal = 0.0; vcount = 0
        for rec, pool in zip(recs_val, pools_val):
            loss = seq_loss(rec["ids"], rec, pool, False)
            if loss is None:
                continue
            vtotal += float(loss); vcount += 1
        train_loss = total / max(1, count); val_loss = vtotal / max(1, vcount)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite FT epoch loss {tag} ep{epoch}")
        if count != len(recs_tr) - skipped_train or vcount != len(recs_val) - skipped_val:
            raise RuntimeError(f"FT skip-count inconsistency {tag} ep{epoch}")
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"FT {tag} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - IMPROVE_EPS:
            best_loss = val_loss; best_epoch = epoch
            best_state = {"head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                          "top": {li: {k: v.detach().clone() for k, v in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no valid FT checkpoint {tag}")
    head.load_state_dict(best_state["head"])
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(best_state["top"][li])
    enc.eval(); head.eval()
    return {"objective": "top_finetune_pool_bce", "init_seed": seed, "best_epoch": best_epoch,
            "best_val_loss": best_loss, "top_layers": TOP_LAYERS, "ft_lr": FT_LR, "head_lr": HEAD_LR,
            "skipped_no_true_in_pool": {"train": skipped_train, "val": skipped_val}, "curve": curve}


def arm_scores_ft(enc, head, recs, device):
    raw, bonus = [], []
    enc.eval(); head.eval()
    with torch.no_grad():
        for rec in recs:
            h = encode_ft(enc, rec["ids"], device, False)
            raw.append(p25.score_all(head, h, rec["ids"], 0.5))
            bonus.append(p26.bonus_matrix(rec["ids"]))
    return raw, bonus


def run_pipeline(ctx):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json already exists; test150 evaluated once already. Use a fresh output directory.")
    records, hidden, device = ctx["records"], ctx["hidden"], ctx["device"]
    draws, smoke, guard = ctx["draws"], ctx["smoke"], ctx.get("guard")
    v7_net, v8_ref, enc = ctx["v7_net"], ctx["v8_reference"], ctx["encoder"]
    trn, val, te = records["train"], records["val"], records["test"]
    d = hidden["train"][0].shape[1]

    def alive():
        if guard is not None:
            guard.verify_cuda_alive()

    alive()
    pools_train = v9.make_pools(v7_net, hidden["train"], trn, device)
    pools_val = v9.make_pools(v7_net, hidden["val"], val, device)
    pools_test = v9.make_pools(v7_net, hidden["test"], te, device)
    pools = {"train": pools_train, "val": pools_val, "test": pools_test}

    models = {}
    for seed in SEEDS:
        alive()
        netPW, infoPW = v9.train_arm(hidden["train"], trn, pools["train"], hidden["val"], val, pools["val"],
                                     "pointwise", d, device, seed, f"PW_seed{seed}")
        ckPW = out / f"jointmlp_PW_seed{seed}.pt"
        torch.save(netPW.state_dict(), ckPW)
        raw_val_pw, bonus_val_pw = v9.arm_scores(netPW, hidden["val"], val, device)
        paramsPW, vmPW, _, bPW = p31.calibrate_grid(raw_val_pw, bonus_val_pw, val, pools["val"], GRID_EXT)
        models[(seed, "PW")] = {"net": netPW, "training": infoPW, "checkpoint": ckPW.name,
                                "checkpoint_sha256": p28.sha256_file(ckPW), "selected_params": paramsPW,
                                "val_metrics": vmPW, "boundary": bPW}
        alive()
        torch.manual_seed(seed)
        head = p25.JointMLP(d).to(device)
        infoFT = train_ft(enc, head, trn, pools["train"], val, pools["val"], device, seed, f"FT_seed{seed}")
        ckFT = out / f"finetune_FT_seed{seed}.pt"
        torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in TOP_LAYERS}}, ckFT)
        raw_val_ft, bonus_val_ft = arm_scores_ft(enc, head, val, device)
        paramsFT, vmFT, _, bFT = p31.calibrate_grid(raw_val_ft, bonus_val_ft, val, pools["val"], GRID_EXT)
        models[(seed, "FT")] = {"head": head, "training": infoFT, "checkpoint": ckFT.name,
                                "checkpoint_sha256": p28.sha256_file(ckFT), "selected_params": paramsFT,
                                "val_metrics": vmFT, "boundary": bFT}

    freeze = {
        "protocol": "P2.43", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "candidate_arm_prespecified": CANDIDATE,
        "top_layers": TOP_LAYERS, "ft_lr": FT_LR, "head_lr": HEAD_LR,
        "pool_signatures": {n: v9.pool_signature(pools[n]) for n in records},
        "checkpoints": {f"{arm}_seed{s}": models[(s, arm)]["checkpoint_sha256"] for s in SEEDS for arm in ARMS},
        "calibration": {f"{arm}_seed{s}": models[(s, arm)]["selected_params"] for s in SEEDS for arm in ARMS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    alive()
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for seed in SEEDS:
        rawPW, _ = v9.arm_scores(models[(seed, "PW")]["net"], hidden["test"], te, device)
        rawFT, _ = arm_scores_ft(enc, models[(seed, "FT")]["head"], te, device)
        for arm, raw in (("PW", rawPW), ("FT", rawFT)):
            params = models[(seed, arm)]["selected_params"]
            metrics = p26.evaluate(raw, bonus_test, te, pools["test"], **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    ft_pw = [seedmean_f1["FT"][i] - seedmean_f1["PW"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    ft_v8 = [seedmean_f1["FT"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FT_PW": {"mean_delta": float(np.mean(ft_pw)), "ci95": p31.paired_ci(ft_pw, CI_SEEDS["delta_FT_PW"], draws)},
        "delta_FT_v8": {"mean_delta": float(np.mean(ft_v8)), "ci95": p31.paired_ci(ft_v8, CI_SEEDS["delta_FT_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FT"][s]["f1"] > test_metrics["PW"][s]["f1"])
    pw_mean = agg["PW"]["f1"]["mean"]; ft_mean = agg["FT"]["f1"]["mean"]
    gates = {
        "FT_f1_ge_PW_plus_margin": bool(ft_mean >= pw_mean + MARGIN),
        "delta_FT_PW_ci_lower_gt_0": bool(paired["delta_FT_PW"]["ci95"][0] > 0),
        "FT_precision_ge_PW_minus_margin": bool(agg["FT"]["precision"]["mean"] >= agg["PW"]["precision"]["mean"] - PR_MARGIN),
        "FT_recall_ge_PW_minus_margin": bool(agg["FT"]["recall"]["mean"] >= agg["PW"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FT_over_PW_ge_2of3": bool(seed_wins >= 2),
        "PW_mean_within_v10_tol": bool(abs(pw_mean - V10_MEAN) <= V10_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.43; top-4-layer partial finetune + pairing head vs frozen pointwise pool-BCE; seeds 2701-2703 (v10 reproduction); fixed teacher top-10 pool on frozen avg4; extended-grid validation-only calibration; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "candidate_arm_prespecified": CANDIDATE,
        "top_layers": TOP_LAYERS,
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[nm]) for nm in records}},
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
        "v10_reference_mean": V10_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FT_over_PW": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_43_DONE {json.dumps({'pass': passed, 'FT_f1': ft_mean, 'PW_f1': pw_mean, 'delta_FT_PW': paired['delta_FT_PW']['mean_delta'], 'seed_wins': seed_wins})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.43 requires cuda:0")
    guard = v9.census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    required = [p25.BPRNA, p25.V7_DIR / "jointmlp_best.pt", p26.OUT / "solver_v8_calibration.json",
                P28_OUT / "summary.json", P28_OUT / "provenance.json", P28_OUT / "predictions.jsonl",
                P28_OUT / "freeze_manifest.json", P28_OUT / "hidden_cache" / "manifest.json"]
    for path in required:
        if not path.exists():
            raise RuntimeError(f"required input missing: {path}")
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"unexpected split sizes: {len(trn)}/{len(val)}/{len(te)}")
    records = {"train": trn, "val": val, "test": te}
    ckpt_path = p28.encoder_ckpt_path(p25.WEIGHTS)
    weight_sha = p28.sha256_file(ckpt_path)
    p28_prov = json.loads((P28_OUT / "provenance.json").read_text())
    p28_freeze = json.loads((P28_OUT / "freeze_manifest.json").read_text())
    if p28_prov["encoder"]["sha256"] != weight_sha:
        raise RuntimeError("encoder hash mismatch vs P2.28 provenance")
    expected_layers = p28_prov["representation"]["layers"]["avg4"]
    for name, recs in records.items():
        sig = p28.split_signature(recs)
        if p28_prov["split"]["signatures"][name]["sha256"] != sig or p28_freeze["splits"][name] != sig:
            raise RuntimeError(f"split signature mismatch for {name}")
    hidden, _ = v9.load_p28_hidden(P28_OUT / "hidden_cache", records, expected_layers, weight_sha, "RNA-Sc-650M_s17")
    d = hidden["train"][0].shape[1]
    v7_net = p25.JointMLP(d).to(args.device)
    v7_net.load_state_dict(torch.load(p25.V7_DIR / "jointmlp_best.pt", map_location=args.device))
    v7_net.eval()
    v8_ref = v9.load_v8_reference(te)
    enc, _ = load_frozen_encoder(args.device)
    prov_inputs = {
        "data": {"path": str(p25.BPRNA), "sha256": p28.sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "sha256": weight_sha, "note": "top-4 finetune; bottom frozen"},
        "hidden_cache": {"dir": str(P28_OUT / "hidden_cache"), "manifest_sha256": p28.sha256_file(P28_OUT / "hidden_cache" / "manifest.json"), "read_only": True},
        "frozen_inputs": {"v7_checkpoint_sha256": p28.sha256_file(p25.V7_DIR / "jointmlp_best.pt"),
                          "p28_summary_sha256": p28.sha256_file(P28_OUT / "summary.json")},
        "device": args.device, "torch_version": torch.__version__,
    }
    return {"out": args.out or OUT, "records": records, "hidden": hidden, "device": args.device,
            "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
            "v7_net": v7_net, "v8_reference": v8_ref, "encoder": enc, "prov_inputs": prov_inputs}


def setup_smoke(args):
    out = args.out or Path.cwd() / "p2_43_smoke_out"
    if out.resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    device, d = "cpu", 16
    rng = random.Random(p28.SPLIT_SEED)
    np_rng = np.random.default_rng(p28.SPLIT_SEED)
    train_pool, hmap_tr = p28.make_synthetic(40, d, rng, np_rng)
    test_pool, hmap_te = p28.make_synthetic(8, d, rng, np_rng)
    hmap = {**hmap_tr, **hmap_te}
    trn, val, te = p28.build_split(train_pool, test_pool, n_total=30, n_val=6, n_test=6)
    records = {"train": trn, "val": val, "test": te}
    expected_layers = [2, 4, 6, 7]
    weight_sha, model_name = "synthetic-smoke", "synthetic-smoke-encoder"
    cache = out / "p28_synthetic_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": "P2.28", "model": model_name, "encoder_weight_sha256": weight_sha,
                "maxnt": p25.MAXNT, "layers": {"avg4": expected_layers, "l15": [7]},
                "splits": {nm: [p28.record_signature(r) for r in recs] for nm, recs in records.items()}}
    for name, recs in records.items():
        for idx, rec in enumerate(recs):
            path = cache / f"avg4_{name}_{idx:04d}.npy"
            if not path.exists():
                np.save(path, hmap[p28.record_signature(rec)])
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
    hidden, _ = v9.load_p28_hidden(cache, records, expected_layers, weight_sha, model_name)
    torch.manual_seed(p28.INIT_SEED)
    v7_net = p25.JointMLP(d).to(device)
    v7_net.eval()
    pools_te = v9.make_pools(v7_net, hidden["test"], te, device)
    raw_te, bonus_te = v9.arm_scores(v7_net, hidden["test"], te, device)
    v8_params = {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}
    v8_metrics = p26.evaluate(raw_te, bonus_te, te, pools_te, **v8_params)
    v8_ref = {"source": "synthetic-smoke frozen v8", "f1": v8_metrics["f1"], "precision": v8_metrics["precision"],
              "recall": v8_metrics["recall"], "per_sequence": v8_metrics["per_sequence"], "p2_26_registered_f1": None}

    # synthetic tiny encoder for FT smoke (4 blocks, top2 finetune)
    class TinyEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])
        def forward(self, x, return_all_hiddens=True):
            h = torch.nn.functional.one_hot(x, 4).float() @ torch.randn(4, d, device=x.device) * 0.1
            hs = []
            for blk in self.blocks:
                h = blk(h); hs.append(h)
            return (h, h, hs)
    enc = TinyEnc().to(device)
    for p in enc.parameters():
        p.requires_grad = False
    for p in enc.blocks[2:].parameters():
        p.requires_grad = True
    global TOP_LAYERS
    TOP_LAYERS = [2, 3]
    prov_inputs = {"data": {"source": "synthetic-smoke"}, "encoder": {"name": model_name, "sha256": weight_sha},
                   "device": device, "torch_version": torch.__version__}
    return {"out": out, "records": records, "hidden": hidden, "device": device,
            "draws": min(args.bootstrap_draws, 200), "guard": None, "smoke": True,
            "v7_net": v7_net, "v8_reference": v8_ref, "encoder": enc, "prov_inputs": prov_inputs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=DEV)
    ap.add_argument("--bootstrap-draws", type=int, default=DRAWS)
    args = ap.parse_args()
    ctx = setup_smoke(args) if args.smoke else setup_real(args)
    summary = run_pipeline(ctx)
    if args.smoke:
        assert len(summary["arms"]) == 2
        for arm in ARMS:
            assert len(summary["per_seed_test150"][arm]) == len(SEEDS)
        rows = [json.loads(line) for line in (ctx["out"] / "predictions.jsonl").read_text().splitlines()]
        assert len(rows) == len(ARMS) * len(SEEDS) * len(ctx["records"]["test"])
        try:
            run_pipeline(ctx)
            raise AssertionError("rerun gate failed to refuse")
        except RuntimeError as exc:
            assert "already exists" in str(exc)
        print("P2_43_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()