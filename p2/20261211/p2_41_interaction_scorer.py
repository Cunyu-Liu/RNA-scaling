#!/usr/bin/env python3
from __future__ import annotations

"""P2.41 — 交互特征增强打分器（刷分杠杆①，v13 候选）。

预注册 `prereg/P2_41_interaction_scorer.md`（已冻结）。
PW=v10 JointMLP(2d+9) 点级 pool-BCE 精确复现（v9.train_arm）；
IX=InteractionMLP(4d+9→768→256→1)，特征 [h_i,h_j,h_i*h_j,|h_i-h_j|,dist,bases]，同 pool-BCE/配方。
种子{2701,2702,2703}，avg4/seed17/老师top-10池/扩展网格校准/非交叉DP。freeze后test一次。
IX 定制 score/train（ix 特征）；校准/DP/evaluate 复用 p26/p31（作用于 raw 分数矩阵，与架构无关）。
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
OUT = BASE / "results" / "P2_41_interaction_scorer"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["PW", "IX"]
CANDIDATE = "IX"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_IX_PW": 4101, "delta_IX_v8": 4102}
GRID_EXT = list(v9.TEMPERATURES_V2)
MAX_EPOCHS = 60
PATIENCE = 6
IMPROVE_EPS = 1e-5
LR = 1e-3
WD = 0.01
V10_MEAN = 0.6117
V10_TOL = 0.01


class InteractionMLP(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * hidden_dim + 1 + 8, 768), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, features):
        return self.net(features)


def pair_features_ix(hidden, ids, pairs):
    ii = torch.tensor([p[0] for p in pairs], device=hidden.device)
    jj = torch.tensor([p[1] for p in pairs], device=hidden.device)
    n = hidden.shape[0]
    distance = (jj - ii).float().abs() / max(1, n)
    token_ids = torch.tensor(ids, device=hidden.device)
    left = nn.functional.one_hot(token_ids[ii], 4).float()
    right = nn.functional.one_hot(token_ids[jj], 4).float()
    hi, hj = hidden[ii], hidden[jj]
    return torch.cat([hi, hj, hi * hj, (hi - hj).abs(), distance.unsqueeze(1), left, right], dim=1)


def score_all_ix(net, hidden, ids, bonus, batch_size=8192):
    n = hidden.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 4, n)]
    scores = np.full((n, n), -1e9, dtype=np.float32)
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        feats = pair_features_ix(hidden, ids, chunk)
        values = net(feats).squeeze(-1).float().cpu().numpy()
        if bonus:
            values = values + p25.soft_complementarity(ids, chunk, bonus)
        for (i, j), v in zip(chunk, values):
            scores[i, j] = v
    return scores


def arm_scores_ix(net, hidden, recs, device):
    raw, bonus = [], []
    net.eval()
    with torch.no_grad():
        for h, rec in zip(hidden, recs):
            ht = torch.tensor(h, device=device)
            raw.append(score_all_ix(net, ht, rec["ids"], 0.5))
            bonus.append(p26.bonus_matrix(rec["ids"]))
    return raw, bonus


def train_ix(hidden_tr, recs_tr, pools_tr, hidden_val, recs_val, pools_val, d, device, seed, tag):
    torch.manual_seed(seed)
    net = InteractionMLP(d).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    rng = random.Random(seed)
    curve = []
    best_loss = float("inf")
    best_epoch = -1
    best_state = None
    skipped_train = v9.no_true_counts(recs_tr, pools_tr)
    skipped_val = v9.no_true_counts(recs_val, pools_val)

    def seq_loss(h, rec, pool):
        pairs = sorted(pool)
        if not pairs:
            return None
        true = p25.normalize_pairs(rec["pairs"])
        labels = [1.0 if p in true else 0.0 for p in pairs]
        if not any(labels):
            return None
        feats = pair_features_ix(h, rec["ids"], pairs)
        logits = net(feats).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite IX logits {tag}")
        target = torch.tensor(labels, device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite IX loss {tag}")
        return loss

    for epoch in range(MAX_EPOCHS):
        order = list(range(len(recs_tr)))
        rng.shuffle(order)
        net.train()
        total = 0.0
        count = 0
        for si in order:
            loss = seq_loss(torch.tensor(hidden_tr[si], device=device), recs_tr[si], pools_tr[si])
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        vtotal = 0.0
        vcount = 0
        with torch.no_grad():
            for h, rec, pool in zip(hidden_val, recs_val, pools_val):
                loss = seq_loss(torch.tensor(h, device=device), rec, pool)
                if loss is None:
                    continue
                vtotal += float(loss)
                vcount += 1
        train_loss = total / max(1, count)
        val_loss = vtotal / max(1, vcount)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite IX epoch loss {tag} ep{epoch}")
        if count != len(recs_tr) - skipped_train or vcount != len(recs_val) - skipped_val:
            raise RuntimeError(f"IX skip-count inconsistency {tag} ep{epoch}")
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"IX {tag} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - IMPROVE_EPS:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no valid IX checkpoint {tag}")
    net.load_state_dict(best_state)
    net.eval()
    return net, {"objective": "interaction_pool_bce", "init_seed": seed, "best_epoch": best_epoch,
                 "best_val_loss": best_loss, "skipped_no_true_in_pool": {"train": skipped_train, "val": skipped_val},
                 "curve": curve}


def run_pipeline(ctx):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json already exists; test150 evaluated once already. Use a fresh output directory.")
    records, hidden, device = ctx["records"], ctx["hidden"], ctx["device"]
    draws, smoke, guard = ctx["draws"], ctx["smoke"], ctx.get("guard")
    v7_net, v8_ref = ctx["v7_net"], ctx["v8_reference"]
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
        alive()
        netIX, infoIX = train_ix(hidden["train"], trn, pools["train"], hidden["val"], val, pools["val"],
                                 d, device, seed, f"IX_seed{seed}")
        ckIX = out / f"interactionmlp_IX_seed{seed}.pt"
        torch.save(netIX.state_dict(), ckIX)
        for arm, net, info, ck, scorer in (("PW", netPW, infoPW, ckPW, "joint"), ("IX", netIX, infoIX, ckIX, "ix")):
            if scorer == "joint":
                raw_val, bonus_val = v9.arm_scores(net, hidden["val"], val, device)
            else:
                raw_val, bonus_val = arm_scores_ix(net, hidden["val"], val, device)
            params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, val, pools["val"], GRID_EXT)
            models[(seed, arm)] = {"net": net, "scorer": scorer, "training": info, "checkpoint": ck.name,
                                   "checkpoint_sha256": p28.sha256_file(ck), "selected_params": params,
                                   "val_metrics": val_metrics, "boundary": boundary}

    freeze = {
        "protocol": "P2.41", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "candidate_arm_prespecified": CANDIDATE,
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
    for arm in ARMS:
        for seed in SEEDS:
            net = models[(seed, arm)]["net"]
            params = models[(seed, arm)]["selected_params"]
            if models[(seed, arm)]["scorer"] == "joint":
                raw, _ = v9.arm_scores(net, hidden["test"], te, device)
            else:
                raw, _ = arm_scores_ix(net, hidden["test"], te, device)
            metrics = p26.evaluate(raw, bonus_test, te, pools["test"], **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    ix_pw = [seedmean_f1["IX"][i] - seedmean_f1["PW"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    ix_v8 = [seedmean_f1["IX"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_IX_PW": {"mean_delta": float(np.mean(ix_pw)), "ci95": p31.paired_ci(ix_pw, CI_SEEDS["delta_IX_PW"], draws)},
        "delta_IX_v8": {"mean_delta": float(np.mean(ix_v8)), "ci95": p31.paired_ci(ix_v8, CI_SEEDS["delta_IX_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["IX"][s]["f1"] > test_metrics["PW"][s]["f1"])
    pw_mean = agg["PW"]["f1"]["mean"]
    ix_mean = agg["IX"]["f1"]["mean"]
    gates = {
        "IX_f1_ge_PW_plus_margin": bool(ix_mean >= pw_mean + MARGIN),
        "delta_IX_PW_ci_lower_gt_0": bool(paired["delta_IX_PW"]["ci95"][0] > 0),
        "IX_precision_ge_PW_minus_margin": bool(agg["IX"]["precision"]["mean"] >= agg["PW"]["precision"]["mean"] - PR_MARGIN),
        "IX_recall_ge_PW_minus_margin": bool(agg["IX"]["recall"]["mean"] >= agg["PW"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_IX_over_PW_ge_2of3": bool(seed_wins >= 2),
        "PW_mean_within_v10_tol": bool(abs(pw_mean - V10_MEAN) <= V10_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.41; interaction-feature scorer vs pointwise pool-BCE; seeds 2701-2703 (v10 reproduction); fixed avg4/seed17/teacher top-10 pool/extended-grid validation-only calibration; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "candidate_arm_prespecified": CANDIDATE,
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[nm]) for nm in records}},
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("scorer", "training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
        "v10_reference_mean": V10_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_IX_over_PW": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_41_DONE {json.dumps({'pass': passed, 'IX_f1': ix_mean, 'PW_f1': pw_mean, 'delta_IX_PW': paired['delta_IX_PW']['mean_delta'], 'seed_wins': seed_wins})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.41 requires cuda:0")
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
    prov_inputs = {
        "data": {"path": str(p25.BPRNA), "sha256": p28.sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "sha256": weight_sha, "note": "cache reuse; encoder never loaded"},
        "hidden_cache": {"dir": str(P28_OUT / "hidden_cache"), "manifest_sha256": p28.sha256_file(P28_OUT / "hidden_cache" / "manifest.json"), "read_only": True},
        "frozen_inputs": {"v7_checkpoint_sha256": p28.sha256_file(p25.V7_DIR / "jointmlp_best.pt"),
                          "p28_summary_sha256": p28.sha256_file(P28_OUT / "summary.json")},
        "device": args.device, "torch_version": torch.__version__,
    }
    return {"out": args.out or OUT, "records": records, "hidden": hidden, "device": args.device,
            "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
            "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs}


def setup_smoke(args):
    out = args.out or Path.cwd() / "p2_41_smoke_out"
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
    prov_inputs = {"data": {"source": "synthetic-smoke"}, "encoder": {"name": model_name, "sha256": weight_sha},
                   "device": device, "torch_version": torch.__version__}
    return {"out": out, "records": records, "hidden": hidden, "device": device,
            "draws": min(args.bootstrap_draws, 200), "guard": None, "smoke": True,
            "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs}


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
        print("P2_41_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()