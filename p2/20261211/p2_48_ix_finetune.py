#!/usr/bin/env python3
from __future__ import annotations

"""P2.48 — 交互增强打分器 + 顶层微调（刷分杠杆⑦，v15 候选）。

预注册 `prereg/P2_48_ix_finetune.md`（已冻结）。
FT=v14 复现（base JointMLP 2d+9 + top-4）；IXFT=InteractionJointMLP 4d+9（h_i,h_j,h_i*h_j,|h_i-h_j|,dist,bases）+ top-4。
种子{2701,2702,2703}。K10 固定老师池；pool-BCE；扩展网格 validation-only 校准；非交叉 DP；freeze 后 test 一次。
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
import p2_43_top_finetune as p43  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_48_ix_finetune"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FT", "IXFT"]
CANDIDATE = "IXFT"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_IXFT_FT": 4801, "delta_IXFT_v8": 4802}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
V14_MEAN = 0.6413
V14_TOL = 0.01


class InteractionJointMLP(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * hidden_dim + 1 + 8, 512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, features):
        return self.net(features)


def ix_pair_features(hidden, ids, pairs):
    ii = torch.tensor([p[0] for p in pairs], device=hidden.device)
    jj = torch.tensor([p[1] for p in pairs], device=hidden.device)
    hi, hj = hidden[ii], hidden[jj]
    distance = (jj - ii).float().abs() / max(1, hidden.shape[0])
    token_ids = torch.tensor(ids, device=hidden.device)
    left = nn.functional.one_hot(token_ids[ii], 4).float()
    right = nn.functional.one_hot(token_ids[jj], 4).float()
    return torch.cat([hi, hj, hi * hj, (hi - hj).abs(), distance.unsqueeze(1), left, right], dim=1)


def score_all_feat(net, hidden, ids, bonus, feature_fn, batch_size=8192):
    n = hidden.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 4, n)]
    scores = np.full((n, n), -1e9, dtype=np.float32)
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        features = feature_fn(hidden, ids, chunk)
        values = net(features).squeeze(-1).float().cpu().numpy()
        if bonus:
            values = values + p25.soft_complementarity(ids, chunk, bonus)
        for (i, j), value in zip(chunk, values):
            scores[i, j] = value
    return scores


def arm_scores_feat(enc, head, recs, device, feature_fn):
    raw, bonus = [], []
    enc.eval(); head.eval()
    with torch.no_grad():
        for rec in recs:
            h = p43.encode_ft(enc, rec["ids"], device, False)
            raw.append(score_all_feat(head, h, rec["ids"], 0.5, feature_fn))
            bonus.append(p26.bonus_matrix(rec["ids"]))
    return raw, bonus


def train_ft_feat(enc, head, recs_tr, pools_tr, recs_val, pools_val, device, seed, tag, feature_fn, objective):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([
        {"params": [p for li in TOP_LAYERS for p in enc.blocks[li].parameters()], "lr": p43.FT_LR},
        {"params": head.parameters(), "lr": p43.HEAD_LR}], weight_decay=p43.WD)
    rng = random.Random(seed)
    curve = []; best_loss = float("inf"); best_epoch = -1; best_state = None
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
        h = p43.encode_ft(enc, ids, device, grad)
        feats = feature_fn(h, ids, pairs)
        logits = head(feats).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite logits {tag}")
        target = torch.tensor(labels, device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss {tag}")
        return loss

    for epoch in range(p43.MAX_EPOCHS):
        order = list(range(len(recs_tr))); rng.shuffle(order)
        enc.train(); head.train()
        total = 0.0; count = 0
        for si in order:
            loss = seq_loss(recs_tr[si]["ids"], recs_tr[si], pools_tr[si], True)
            if loss is None:
                continue
            opt.zero_grad(); loss.backward(); opt.step()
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
            raise RuntimeError(f"non-finite epoch loss {tag} ep{epoch}")
        if count != len(recs_tr) - skipped_train or vcount != len(recs_val) - skipped_val:
            raise RuntimeError(f"skip-count inconsistency {tag} ep{epoch}")
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"FT {tag} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - p43.IMPROVE_EPS:
            best_loss = val_loss; best_epoch = epoch
            best_state = {"head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                          "top": {li: {k: v.detach().clone() for k, v in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}}
        if epoch - best_epoch >= p43.PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no valid checkpoint {tag}")
    head.load_state_dict(best_state["head"])
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(best_state["top"][li])
    enc.eval(); head.eval()
    return {"objective": objective, "init_seed": seed, "best_epoch": best_epoch, "best_val_loss": best_loss,
            "top_layers": TOP_LAYERS, "ft_lr": p43.FT_LR, "head_lr": p43.HEAD_LR,
            "skipped_no_true_in_pool": {"train": skipped_train, "val": skipped_val}, "curve": curve}


def reset_top(enc, base_top):
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(base_top[li])


def run_pipeline(ctx):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json already exists; test150 evaluated once already. Use a fresh output directory.")
    records, hidden, device = ctx["records"], ctx["hidden"], ctx["device"]
    draws, smoke, guard = ctx["draws"], ctx["smoke"], ctx.get("guard")
    v7_net, v8_ref, enc, base_top = ctx["v7_net"], ctx["v8_reference"], ctx["encoder"], ctx["base_top"]
    trn, val, te = records["train"], records["val"], records["test"]
    d = hidden["train"][0].shape[1]

    def alive():
        if guard is not None:
            guard.verify_cuda_alive()

    alive()
    pools = {"train": v9.make_pools(v7_net, hidden["train"], trn, device),
             "val": v9.make_pools(v7_net, hidden["val"], val, device),
             "test": v9.make_pools(v7_net, hidden["test"], te, device)}
    feat_fn = {"FT": p25.pair_features, "IXFT": ix_pair_features}
    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            alive()
            reset_top(enc, base_top)
            torch.manual_seed(seed)
            head = (p25.JointMLP(d) if arm == "FT" else InteractionJointMLP(d)).to(device)
            obj = "top_finetune_pool_bce" if arm == "FT" else "top_finetune_ix_pool_bce"
            info = train_ft_feat(enc, head, trn, pools["train"], val, pools["val"], device, seed, f"{arm}_seed{seed}", feat_fn[arm], obj)
            ck = out / f"finetune_{arm}_seed{seed}.pt"
            torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in TOP_LAYERS}}, ck)
            top_state = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}
            head_state = {kk: vv.detach().clone() for kk, vv in head.state_dict().items()}
            raw_val, bonus_val = arm_scores_feat(enc, head, val, device, feat_fn[arm])
            params, vm, _, bnd = p31.calibrate_grid(raw_val, bonus_val, val, pools["val"], GRID_EXT)
            models[(seed, arm)] = {"training": info, "checkpoint": ck.name, "checkpoint_sha256": p28.sha256_file(ck),
                                   "selected_params": params, "val_metrics": vm, "boundary": bnd,
                                   "top_state": top_state, "head_state": head_state, "arm": arm}

    freeze = {
        "protocol": "P2.48", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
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
        for arm in ARMS:
            reset_top(enc, models[(seed, arm)]["top_state"])
            head = (p25.JointMLP(d) if arm == "FT" else InteractionJointMLP(d)).to(device)
            head.load_state_dict(models[(seed, arm)]["head_state"])
            enc.eval(); head.eval()
            raw, _ = arm_scores_feat(enc, head, te, device, feat_fn[arm])
            params = models[(seed, arm)]["selected_params"]
            metrics = p26.evaluate(raw, bonus_test, te, pools["test"], **params)
            test_metrics[arm][seed] = {kk: float(metrics[kk]) for kk in METRICS}
            per_seq[arm][seed] = {kk: [float(x) for x in metrics["per_sequence"][kk]] for kk in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    agg = {arm: {kk: p31.mean_sd([float(np.mean(per_seq[arm][s][kk])) for s in SEEDS]) for kk in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    d_ix = [seedmean_f1["IXFT"][i] - seedmean_f1["FT"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d_v8 = [seedmean_f1["IXFT"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_IXFT_FT": {"mean_delta": float(np.mean(d_ix)), "ci95": p31.paired_ci(d_ix, CI_SEEDS["delta_IXFT_FT"], draws)},
        "delta_IXFT_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_IXFT_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["IXFT"][s]["f1"] > test_metrics["FT"][s]["f1"])
    ft_mean = agg["FT"]["f1"]["mean"]; ix_mean = agg["IXFT"]["f1"]["mean"]
    gates = {
        "IXFT_f1_ge_FT_plus_margin": bool(ix_mean >= ft_mean + MARGIN),
        "delta_IXFT_FT_ci_lower_gt_0": bool(paired["delta_IXFT_FT"]["ci95"][0] > 0),
        "IXFT_precision_ge_FT_minus_margin": bool(agg["IXFT"]["precision"]["mean"] >= agg["FT"]["precision"]["mean"] - PR_MARGIN),
        "IXFT_recall_ge_FT_minus_margin": bool(agg["IXFT"]["recall"]["mean"] >= agg["FT"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_IXFT_over_FT_ge_2of3": bool(seed_wins >= 2),
        "FT_mean_within_v14_tol": bool(abs(ft_mean - V14_MEAN) <= V14_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.48; interaction-augmented scorer (4d+9) + top-4 finetune vs base JointMLP (2d+9) + top-4 (v14 repro); seeds 2701-2703; K10 fixed teacher pool; extended-grid validation-only calibration; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[nm]) for nm in records}},
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "v14_reference_mean": V14_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_IXFT_over_FT": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_48_DONE {json.dumps({'pass': passed, 'IXFT_f1': ix_mean, 'FT_f1': ft_mean, 'delta_IXFT_FT': paired['delta_IXFT_FT']['mean_delta'], 'seed_wins': seed_wins})}", flush=True)
    return summary


def setup_real(args):
    ctx = p43.setup_real(args)
    ctx["out"] = args.out or OUT
    enc = ctx["encoder"]
    ctx["base_top"] = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}
    return ctx


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_48_smoke_out"
    if ctx["out"].resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    enc = ctx["encoder"]
    ctx["base_top"] = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in p43.TOP_LAYERS}
    global TOP_LAYERS
    TOP_LAYERS = p43.TOP_LAYERS
    return ctx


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
        print("P2_48_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()