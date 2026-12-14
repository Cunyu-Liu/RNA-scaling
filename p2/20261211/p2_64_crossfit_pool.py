#!/usr/bin/env python3
from __future__ import annotations

"""P2.64 — cross-fit 候选池去老师混杂 × FT 读出（刷分杠杆㉓，由总表 §10.5 登记混杂导出）。

预注册 `prereg/P2_64_crossfit_pool.md`（已冻结）。
FT_insample=v14 复现（in-sample v7 train 池）；FT_crossfit=cross-fit train 池（P2.27 v9
candidate_pools.json，fold=i%3，p31.build_crossfit_pools）。val/test 池两臂均冻结 v7 老师（无混杂）。
唯一差异 train 池来源。每次 FT 前重置编码器为冻结预训练（独立）。3 种子{2701,2702,2703}，
扩展网格 val 校准，非交叉 DP，freeze 后 test 一次。次要臂：+GC 堆叠（v15 式）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_31_crossfit_attribution as p31  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_58_focal_stack as p58  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_64_crossfit_pool"
SEEDS = [2701, 2702, 2703]
ARMS = ["FT_insample", "FT_crossfit"]
CANDIDATE = "FT_crossfit"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_crossfit_insample": 6401, "delta_crossfit_v8": 6402}
GRID_EXT = list(v9.TEMPERATURES_V2)
V14_MEAN = 0.6413
V14_TOL = 0.01


def fresh_encoder(ctx, args):
    if ctx["smoke"]:
        return p43.setup_smoke(args)["encoder"]
    enc, _ = p43.load_frozen_encoder(args.device)
    return enc


def run_pipeline(ctx, args):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json already exists; test150 evaluated once already. Use a fresh output directory.")
    records, hidden, device = ctx["records"], ctx["hidden"], ctx["device"]
    draws, smoke = ctx["draws"], ctx["smoke"]
    v7_net, v8_ref = ctx["v7_net"], ctx["v8_reference"]
    trn, val, te = records["train"], records["val"], records["test"]
    d = hidden["train"][0].shape[1]
    pools_val = v9.make_pools(v7_net, hidden["val"], val, device)
    pools_test = v9.make_pools(v7_net, hidden["test"], te, device)
    pools_train = {
        "FT_insample": v9.make_pools(v7_net, hidden["train"], trn, device),
        "FT_crossfit": p31.build_crossfit_pools(hidden["train"], trn, d, device, out, smoke)[0],
    }
    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            enc = fresh_encoder(ctx, args)
            head = p25.JointMLP(d).to(device)
            info = p43.train_ft(enc, head, trn, pools_train[arm], val, pools_val, device, seed, f"{arm}_seed{seed}")
            ck = out / f"finetune_{arm}_seed{seed}.pt"
            torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in p43.TOP_LAYERS}}, ck)
            raw_val, bonus_val = p43.arm_scores_ft(enc, head, val, device)
            params, vm, _, bnd = p31.calibrate_grid(raw_val, bonus_val, val, pools_val, GRID_EXT)
            w_base, wcurve = p58.calibrate_w(raw_val, bonus_val, val, pools_val, params)
            models[(seed, arm)] = {"training": info, "checkpoint": ck.name,
                                   "checkpoint_sha256": p28.sha256_file(ck), "selected_params": params,
                                   "val_metrics": vm, "boundary": bnd, "w_base": w_base, "w_base_val_curve": wcurve}
            del enc, head
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    freeze = {"protocol": "P2.64", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT,
              "candidate_arm_prespecified": CANDIDATE, "top_layers": p43.TOP_LAYERS,
              "pool_signatures": {arm: v9.pool_signature(pools_train[arm]) for arm in ARMS},
              "val_test_pool_signature": v9.pool_signature(pools_val),
              "checkpoints": {f"{arm}_seed{s}": models[(s, arm)]["checkpoint_sha256"] for s in SEEDS for arm in ARMS},
              "calibration": {f"{arm}_seed{s}": models[(s, arm)]["selected_params"] for s in SEEDS for arm in ARMS}}
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    per_seq_stack = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_stack = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for seed in SEEDS:
        for arm in ARMS:
            m = models[(seed, arm)]
            enc = fresh_encoder(ctx, args)
            head = p25.JointMLP(d).to(device)
            ck = torch.load(out / m["checkpoint"], map_location=device)
            for li in p43.TOP_LAYERS:
                enc.blocks[li].load_state_dict(ck["top"][li])
            head.load_state_dict(ck["head"])
            enc.eval(); head.eval()
            raw, _ = p43.arm_scores_ft(enc, head, te, device)
            params = m["selected_params"]
            metrics = p26.evaluate(raw, bonus_test, te, pools_test, **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools_test, params, metrics)
            ms = p58.evaluate_gc(raw, bonus_test, te, pools_test, m["w_base"], **params)
            test_stack[arm][seed] = {k: float(ms[k]) for k in METRICS}
            per_seq_stack[arm][seed] = {k: [float(x) for x in ms["per_sequence"][k]] for k in METRICS}
            del enc, head, ck
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    v9.write_predictions(out / "predictions.jsonl", pred_rows)
    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    agg_stack = {arm: {k: p31.mean_sd([float(np.mean(per_seq_stack[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    n = len(te)
    seedmean = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(n)] for arm in ARMS}
    d_ci = [seedmean["FT_crossfit"][i] - seedmean["FT_insample"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d_v8 = [seedmean["FT_crossfit"][i] - v8seq[i] for i in range(n)]
    paired = {"delta_crossfit_insample": {"mean_delta": float(np.mean(d_ci)), "ci95": p31.paired_ci(d_ci, CI_SEEDS["delta_crossfit_insample"], draws)},
              "delta_crossfit_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_crossfit_v8"], draws)}}
    seed_wins = sum(1 for s in SEEDS if test_metrics["FT_crossfit"][s]["f1"] > test_metrics["FT_insample"][s]["f1"])
    ins_mean = agg["FT_insample"]["f1"]["mean"]; cf_mean = agg["FT_crossfit"]["f1"]["mean"]
    gates = {"crossfit_f1_ge_insample_plus_margin": bool(cf_mean >= ins_mean + MARGIN),
             "delta_crossfit_insample_ci_lower_gt_0": bool(paired["delta_crossfit_insample"]["ci95"][0] > 0),
             "crossfit_precision_ge_insample_minus_margin": bool(agg["FT_crossfit"]["precision"]["mean"] >= agg["FT_insample"]["precision"]["mean"] - PR_MARGIN),
             "crossfit_recall_ge_insample_minus_margin": bool(agg["FT_crossfit"]["recall"]["mean"] >= agg["FT_insample"]["recall"]["mean"] - PR_MARGIN),
             "seed_wins_crossfit_ge_2of3": bool(seed_wins >= 2),
             "insample_mean_within_v14_tol": bool(abs(ins_mean - V14_MEAN) <= V14_TOL)}
    passed = all(gates.values())
    summary = {"protocol": "P2.64; cross-fit train candidate pools (de-bias teacher) vs in-sample v7 pools for top-4 FT readout; val/test pools frozen v7 (no confound); fresh encoder per FT; seeds 2701-2703; extended-grid val calibration; freeze-before-test; test once",
               "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "candidate_arm_prespecified": CANDIDATE,
               "top_layers": p43.TOP_LAYERS,
               "pools": {"train_recall": {arm: v9.pool_recall(trn, pools_train[arm]) for arm in ARMS},
                         "train_no_true": {arm: v9.no_true_counts(trn, pools_train[arm]) for arm in ARMS}},
               "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary", "w_base")} for s in SEEDS for arm in ARMS},
               "aggregate_test150": agg, "aggregate_test150_stack": agg_stack,
               "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
               "per_seed_test150_stack": {arm: {str(s): test_stack[arm][s] for s in SEEDS} for arm in ARMS},
               "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
               "v14_reference_mean": V14_MEAN, "paired_bootstrap_test150": paired,
               "seed_wins_crossfit_over_insample": seed_wins, "gates": gates, "pass": passed,
               "freeze_manifest_sha256": freeze_sha, "draws": draws}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"]); prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_64_DONE {json.dumps({'pass': passed, 'crossfit_f1': cf_mean, 'insample_f1': ins_mean, 'delta': paired['delta_crossfit_insample']['mean_delta'], 'seed_wins': seed_wins, 'crossfit_stack': agg_stack['FT_crossfit']['f1']['mean']})}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=p43.DEV)
    ap.add_argument("--bootstrap-draws", type=int, default=DRAWS)
    args = ap.parse_args()
    ctx = p43.setup_smoke(args) if args.smoke else p43.setup_real(args)
    default_out = (HERE / "p2_64_smoke_out") if args.smoke else OUT
    ctx["out"] = args.out or default_out
    summary = run_pipeline(ctx, args)
    if args.smoke:
        assert len(summary["arms"]) == 2
        for arm in ARMS:
            assert len(summary["per_seed_test150"][arm]) == len(SEEDS)
        print("P2_64_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()