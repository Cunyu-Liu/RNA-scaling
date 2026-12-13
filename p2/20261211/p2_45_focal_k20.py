#!/usr/bin/env python3
from __future__ import annotations

"""P2.45 — 硬负例感知读出训练（focal loss + K20 池，刷分杠杆④，v15 候选）。

预注册 `prereg/P2_45_focal_k20.md`（已冻结）。由 P2.44 阴性导出：K20 召回足但读出拒干扰不足。
FT10=v14 复现（top-4 微调+K10 池+plain pool-BCE）；FT20F=top-4 微调+K20 池+focal loss（γ=2,α=0.5）。
种子{2701,2702,2703}。编码器状态管理：load 一次保存 base_top，每臂训练前 reset top-4 到 base；test 按 ckpt 恢复。
focal 仅改训练损失；校准/DP/评估与 plain 一致。扩展网格 validation-only 校准，非交叉 DP，freeze 后 test 一次。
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
import p2_36_solver_v11 as p36  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_45_focal_k20"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FT10", "FT20F"]
ARM_K = {"FT10": 10, "FT20F": 20}
CANDIDATE = "FT20F"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FT20F_FT10": 4501, "delta_FT20F_v8": 4502}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.5
V14_MEAN = 0.6413
V14_TOL = 0.01


def reset_top(enc, base_top):
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(base_top[li])


def train_ft_focal(enc, head, recs_tr, pools_tr, recs_val, pools_val, device, seed, tag):
    """p43.train_ft 的 focal-loss 变体（γ=2,α=0.5）；其余协议完全一致。"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([
        {"params": [p for li in TOP_LAYERS for p in enc.blocks[li].parameters()], "lr": p43.FT_LR},
        {"params": head.parameters(), "lr": p43.HEAD_LR}], weight_decay=p43.WD)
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
        h = p43.encode_ft(enc, ids, device, grad)
        feats = p25.pair_features(h, ids, pairs)
        logits = head(feats).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite FT20F logits {tag}")
        target = torch.tensor(labels, device=device)
        p = torch.sigmoid(logits)
        p_t = torch.where(target > 0.5, p, 1.0 - p).clamp(1e-7, 1.0 - 1e-7)
        alpha_t = torch.where(target > 0.5, FOCAL_ALPHA, 1.0 - FOCAL_ALPHA)
        loss = -(alpha_t * (1.0 - p_t) ** FOCAL_GAMMA * torch.log(p_t)).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite FT20F loss {tag}")
        return loss

    for epoch in range(p43.MAX_EPOCHS):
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
            raise RuntimeError(f"non-finite FT20F epoch loss {tag} ep{epoch}")
        if count != len(recs_tr) - skipped_train or vcount != len(recs_val) - skipped_val:
            raise RuntimeError(f"FT20F skip-count inconsistency {tag} ep{epoch}")
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"FT {tag} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - p43.IMPROVE_EPS:
            best_loss = val_loss; best_epoch = epoch
            best_state = {"head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                          "top": {li: {k: v.detach().clone() for k, v in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}}
        if epoch - best_epoch >= p43.PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no valid FT20F checkpoint {tag}")
    head.load_state_dict(best_state["head"])
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(best_state["top"][li])
    enc.eval(); head.eval()
    return {"objective": "top_finetune_focal_k20", "init_seed": seed, "best_epoch": best_epoch,
            "best_val_loss": best_loss, "top_layers": TOP_LAYERS, "ft_lr": p43.FT_LR, "head_lr": p43.HEAD_LR,
            "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
            "skipped_no_true_in_pool": {"train": skipped_train, "val": skipped_val}, "curve": curve}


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
    pools = {}
    for k in (10, 20):
        pools[k] = {"train": p36.make_pools_k(v7_net, hidden["train"], trn, device, k),
                    "val": p36.make_pools_k(v7_net, hidden["val"], val, device, k),
                    "test": p36.make_pools_k(v7_net, hidden["test"], te, device, k)}

    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            alive()
            k = ARM_K[arm]
            reset_top(enc, base_top)
            torch.manual_seed(seed)
            head = p25.JointMLP(d).to(device)
            if arm == "FT10":
                info = p43.train_ft(enc, head, trn, pools[k]["train"], val, pools[k]["val"], device, seed, f"{arm}_seed{seed}")
            else:
                info = train_ft_focal(enc, head, trn, pools[k]["train"], val, pools[k]["val"], device, seed, f"{arm}_seed{seed}")
            ck = out / f"finetune_{arm}_seed{seed}.pt"
            torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in TOP_LAYERS}}, ck)
            top_state = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}
            head_state = {kk: vv.detach().clone() for kk, vv in head.state_dict().items()}
            raw_val, bonus_val = p43.arm_scores_ft(enc, head, val, device)
            params, vm, _, bnd = p31.calibrate_grid(raw_val, bonus_val, val, pools[k]["val"], GRID_EXT)
            models[(seed, arm)] = {"training": info, "checkpoint": ck.name, "checkpoint_sha256": p28.sha256_file(ck),
                                   "selected_params": params, "val_metrics": vm, "boundary": bnd,
                                   "top_state": top_state, "head_state": head_state, "k": k}

    freeze = {
        "protocol": "P2.45", "seeds": SEEDS, "arms": ARMS, "arm_k": ARM_K, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
        "pool_signatures": {str(k): {n: v9.pool_signature(pools[k][n]) for n in records} for k in (10, 20)},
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
    head = p25.JointMLP(d).to(device)
    for seed in SEEDS:
        for arm in ARMS:
            reset_top(enc, models[(seed, arm)]["top_state"])
            head.load_state_dict(models[(seed, arm)]["head_state"])
            enc.eval(); head.eval()
            raw, _ = p43.arm_scores_ft(enc, head, te, device)
            params = models[(seed, arm)]["selected_params"]
            metrics = p26.evaluate(raw, bonus_test, te, pools[ARM_K[arm]]["test"], **params)
            test_metrics[arm][seed] = {kk: float(metrics[kk]) for kk in METRICS}
            per_seq[arm][seed] = {kk: [float(x) for x in metrics["per_sequence"][kk]] for kk in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools[ARM_K[arm]]["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    agg = {arm: {kk: p31.mean_sd([float(np.mean(per_seq[arm][s][kk])) for s in SEEDS]) for kk in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    dF10 = [seedmean_f1["FT20F"][i] - seedmean_f1["FT10"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    dFv8 = [seedmean_f1["FT20F"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FT20F_FT10": {"mean_delta": float(np.mean(dF10)), "ci95": p31.paired_ci(dF10, CI_SEEDS["delta_FT20F_FT10"], draws)},
        "delta_FT20F_v8": {"mean_delta": float(np.mean(dFv8)), "ci95": p31.paired_ci(dFv8, CI_SEEDS["delta_FT20F_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FT20F"][s]["f1"] > test_metrics["FT10"][s]["f1"])
    ft10_mean = agg["FT10"]["f1"]["mean"]; ft20f_mean = agg["FT20F"]["f1"]["mean"]
    gates = {
        "FT20F_f1_ge_FT10_plus_margin": bool(ft20f_mean >= ft10_mean + MARGIN),
        "delta_FT20F_FT10_ci_lower_gt_0": bool(paired["delta_FT20F_FT10"]["ci95"][0] > 0),
        "FT20F_precision_ge_FT10_minus_margin": bool(agg["FT20F"]["precision"]["mean"] >= agg["FT10"]["precision"]["mean"] - PR_MARGIN),
        "FT20F_recall_ge_FT10_minus_margin": bool(agg["FT20F"]["recall"]["mean"] >= agg["FT10"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FT20F_over_FT10_ge_2of3": bool(seed_wins >= 2),
        "FT10_mean_within_v14_tol": bool(abs(ft10_mean - V14_MEAN) <= V14_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.45; top-4 finetune + K20 focal-loss (gamma2,alpha0.5) vs K10 plain pool-BCE (v14 reproduction); seeds 2701-2703; fixed teacher pool on frozen avg4; extended-grid validation-only calibration; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "arm_k": ARM_K, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
        "pools": {str(k): {"recall": {nm: v9.pool_recall(records[nm], pools[k][nm]) for nm in records},
                           "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[k][nm]) for nm in records}} for k in (10, 20)},
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary", "k")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "v14_reference_mean": V14_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FT20F_over_FT10": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_45_DONE {json.dumps({'pass': passed, 'FT20F_f1': ft20f_mean, 'FT10_f1': ft10_mean, 'delta_FT20F_FT10': paired['delta_FT20F_FT10']['mean_delta'], 'seed_wins': seed_wins})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.45 requires cuda:0")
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
    enc, _ = p43.load_frozen_encoder(args.device)
    base_top = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}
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
            "v7_net": v7_net, "v8_reference": v8_ref, "encoder": enc, "base_top": base_top, "prov_inputs": prov_inputs}


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_45_smoke_out"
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
        print("P2_45_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()