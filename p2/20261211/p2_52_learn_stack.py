#!/usr/bin/env python3
from __future__ import annotations

"""P2.52 — 学习式堆叠权重（正则化验证集坐标上升，刷分杠杆⑪，v16 候选）。

预注册 `prereg/P2_52_learn_stack.md`（已冻结）。复用 P2.43 三个 v14 微调 ckpt（top-4）。
FTv15=GC 缩放 stacking（v15 复现）；FTlearn=学习式 16 步权重（验证集坐标上升 + L2 收缩向 GC 先验）。
K10 固定老师池；v14 温度/阈值 per-seed 复用；w_base 网格 + 学习权重 validation-only；freeze 后 test 一次。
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

BASE = p25.BASE
OUT = BASE / "results" / "P2_52_learn_stack"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
P43_OUT = BASE / "results" / "P2_43_top_finetune"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FTv15", "FTlearn"]
CANDIDATE = "FTlearn"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FTlearn_FTv15": 5201, "delta_FTlearn_v8": 5202}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
W_BASE_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
V15_MEAN = 0.6588
V15_TOL = 0.01
STEPS = [(a, b) for a in range(4) for b in range(4)]
LEARN_MULT_GRID = [0.6, 0.8, 1.0, 1.2, 1.4]
LEARN_PASSES = 2
SHRINK_LAM = 0.02


def gc_prior_weights(ids):
    gc_ids = {1, 2}
    w = {}
    for (a, b) in STEPS:
        gc_count = sum(1 for x in (a, b) if x in gc_ids)
        w[(a, b)] = 1.0 + 0.5 * (gc_count / 2.0)
    return w


def stack_bonus_from_weights(ids, w_base, weights):
    from p2_25_solver_candidate_recall import COMP
    n = len(ids)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 4, n):
            if i + 1 > j - 1 or ids[j - 1] not in COMP.get(ids[i + 1], set()):
                continue
            out[i, j] = w_base * weights.get((ids[i], ids[i + 1]), 1.0)
    return out


def gc_stack_bonus(ids, w_base):
    from p2_25_solver_candidate_recall import COMP
    n = len(ids)
    out = np.zeros((n, n), dtype=np.float64)
    gc_ids = {1, 2}
    for i in range(n):
        for j in range(i + 4, n):
            if i + 1 > j - 1 or ids[j - 1] not in COMP.get(ids[i + 1], set()):
                continue
            gc_count = sum(1 for b in (ids[i], ids[j], ids[i + 1], ids[j - 1]) if b in gc_ids)
            out[i, j] = w_base * (1.0 + 0.5 * (gc_count / 4.0))
    return out


def stacking_nussinov(scores, stack_bonus, min_loop=3):
    n = scores.shape[0]
    dp = np.zeros((n, n), dtype=np.float64)
    trace = np.zeros((n, n), dtype=np.int32)
    paired = np.zeros((n, n), dtype=bool)
    for length in range(min_loop + 2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            best = dp[i, j - 1]; choice = 0
            value = dp[i + 1, j]
            if value > best:
                best, choice = value, 1
            sb = stack_bonus[i, j] if (i + 1 <= j - 1 and paired[i + 1, j - 1]) else 0.0
            value = dp[i + 1, j - 1] + scores[i, j] + sb
            if value > best:
                best, choice = value, 2
            if j - i >= 2:
                split_values = dp[i, i + 1:j] + dp[i + 1:j, j]
                split = int(np.argmax(split_values))
                value = split_values[split]
                if value > best:
                    best, choice = value, 3 + i + 1 + split
            dp[i, j] = best; trace[i, j] = choice
            paired[i, j] = (choice == 2)
    pairs = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        choice = trace[i, j]
        if choice == 0:
            stack.append((i, j - 1))
        elif choice == 1:
            stack.append((i + 1, j))
        elif choice == 2:
            pairs.append((i, j)); stack.append((i + 1, j - 1))
        else:
            split = choice - 3
            stack.append((i, split)); stack.append((split + 1, j))
    return pairs


def evaluate_weights(scores, bonuses, records, pools, weights, w_base, temperature, length_thresholds, distance_offsets):
    f1s, precs, recs = [], [], []
    for raw, bonus, rec, pool in zip(scores, bonuses, records, pools):
        dm = p26.decision_matrix(raw, bonus, rec["ids"], pool, temperature, length_thresholds, distance_offsets)
        sb = stack_bonus_from_weights(rec["ids"], w_base, weights)
        pred = p25.normalize_pairs(stacking_nussinov(dm, sb))
        f1, precision, recall = p26.prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(precision); recs.append(recall)
    return {"f1": float(np.mean(f1s)), "precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "per_sequence": {"f1": f1s, "precision": precs, "recall": recs}}


def evaluate_gc(scores, bonuses, records, pools, w_base, temperature, length_thresholds, distance_offsets):
    f1s, precs, recs = [], [], []
    for raw, bonus, rec, pool in zip(scores, bonuses, records, pools):
        dm = p26.decision_matrix(raw, bonus, rec["ids"], pool, temperature, length_thresholds, distance_offsets)
        sb = gc_stack_bonus(rec["ids"], w_base)
        pred = p25.normalize_pairs(stacking_nussinov(dm, sb))
        f1, precision, recall = p26.prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(precision); recs.append(recall)
    return {"f1": float(np.mean(f1s)), "precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "per_sequence": {"f1": f1s, "precision": precs, "recall": recs}}


def learn_weights(raw_val, bonus_val, val, pools_val, params, w_base, prior):
    weights = dict(prior)
    for _ in range(LEARN_PASSES):
        for step in STEPS:
            best_obj, best_w = -1e9, weights[step]
            for mult in LEARN_MULT_GRID:
                trial = dict(weights)
                trial[step] = prior[step] * mult
                m = evaluate_weights(raw_val, bonus_val, val, pools_val, trial, w_base, **params)
                shrink = sum((trial[s] - prior[s]) ** 2 for s in STEPS)
                obj = m["f1"] - SHRINK_LAM * shrink
                if obj > best_obj:
                    best_obj, best_w = obj, trial[step]
            weights[step] = best_w
    return weights


def prediction_rows_weights(split, seed, arm, raw, recs, pools, params, metrics, weights, w_base):
    rows = []
    for idx, (scores, rec, pool) in enumerate(zip(raw, recs, pools)):
        bonus = p26.bonus_matrix(rec["ids"])
        dm = p26.decision_matrix(scores, bonus, rec["ids"], pool, **params)
        sb = stack_bonus_from_weights(rec["ids"], w_base, weights)
        pred = {(int(i), int(j)) for i, j in p25.normalize_pairs(stacking_nussinov(dm, sb))}
        true = {(int(i), int(j)) for i, j in p25.normalize_pairs(rec["pairs"])}
        rows.append({"split": split, "seed": seed, "arm": arm, "index": idx, "n": len(rec["ids"]),
                     "ids": rec["ids"], "true": sorted(true), "pred": sorted(pred), "candidate": sorted(pool),
                     "candidate_raw_scores": {f"{i},{j}": float(scores[i, j]) for i, j in sorted(pool)},
                     "f1": metrics["per_sequence"]["f1"][idx], "precision": metrics["per_sequence"]["precision"][idx],
                     "recall": metrics["per_sequence"]["recall"][idx]})
    return rows


def prediction_rows_gc(split, seed, arm, raw, recs, pools, params, metrics, w_base):
    rows = []
    for idx, (scores, rec, pool) in enumerate(zip(raw, recs, pools)):
        bonus = p26.bonus_matrix(rec["ids"])
        dm = p26.decision_matrix(scores, bonus, rec["ids"], pool, **params)
        sb = gc_stack_bonus(rec["ids"], w_base)
        pred = {(int(i), int(j)) for i, j in p25.normalize_pairs(stacking_nussinov(dm, sb))}
        true = {(int(i), int(j)) for i, j in p25.normalize_pairs(rec["pairs"])}
        rows.append({"split": split, "seed": seed, "arm": arm, "index": idx, "n": len(rec["ids"]),
                     "ids": rec["ids"], "true": sorted(true), "pred": sorted(pred), "candidate": sorted(pool),
                     "candidate_raw_scores": {f"{i},{j}": float(scores[i, j]) for i, j in sorted(pool)},
                     "f1": metrics["per_sequence"]["f1"][idx], "precision": metrics["per_sequence"]["precision"][idx],
                     "recall": metrics["per_sequence"]["recall"][idx]})
    return rows


def load_model(enc, head, ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device)
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(ck["top"][li])
    head.load_state_dict(ck["head"])
    enc.eval(); head.eval()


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
    pools = {"train": v9.make_pools(v7_net, hidden["train"], trn, device),
             "val": v9.make_pools(v7_net, hidden["val"], val, device),
             "test": v9.make_pools(v7_net, hidden["test"], te, device)}
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in val]
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    p43_summary = ctx["p43_summary"]
    head = p25.JointMLP(d).to(device)
    prior = gc_prior_weights(None)

    models = {}
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for seed in SEEDS:
        alive()
        ck = ctx["ckpts"][seed]
        load_model(enc, head, ck, device)
        raw_val, _ = p43.arm_scores_ft(enc, head, val, device)
        raw_test, _ = p43.arm_scores_ft(enc, head, te, device)
        params = p43_summary["models"][f"FT_seed{seed}"]["selected_params"]
        # calibrate w_base for FTv15 (GC scaled)
        best_w15, best_key = 0.0, (-1, -1)
        for w in W_BASE_GRID:
            mv = evaluate_gc(raw_val, bonus_val, val, pools["val"], w, **params)
            k = (mv["f1"], mv["precision"])
            if k > best_key:
                best_key, best_w15 = k, w
        # learn weights at best_w15 (FTlearn)
        learned = learn_weights(raw_val, bonus_val, val, pools["val"], params, best_w15, prior)
        models[seed] = {"checkpoint": ck.name, "checkpoint_sha256": p28.sha256_file(ck),
                        "selected_params": params, "w_base_v15": best_w15, "w_base_learn": best_w15,
                        "learned_weights": {f"{a},{b}": learned[(a, b)] for (a, b) in STEPS},
                        "prior_weights": {f"{a},{b}": prior[(a, b)] for (a, b) in STEPS},
                        "shrink_lam": SHRINK_LAM, "learn_passes": LEARN_PASSES}
        m_v15 = evaluate_gc(raw_test, bonus_test, te, pools["test"], best_w15, **params)
        m_learn = evaluate_weights(raw_test, bonus_test, te, pools["test"], learned, best_w15, **params)
        for arm, m in (("FTv15", m_v15), ("FTlearn", m_learn)):
            test_metrics[arm][seed] = {k: float(m[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in m["per_sequence"][k]] for k in METRICS}
            if arm == "FTlearn":
                pred_rows += prediction_rows_weights("test", seed, arm, raw_test, te, pools["test"], params, m, learned, best_w15)
            else:
                pred_rows += prediction_rows_gc("test", seed, arm, raw_test, te, pools["test"], params, m, best_w15)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    freeze = {
        "protocol": "P2.52", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "learn_mult_grid": LEARN_MULT_GRID, "learn_passes": LEARN_PASSES, "shrink_lam": SHRINK_LAM,
        "pool_signatures": {n: v9.pool_signature(pools[n]) for n in records},
        "checkpoints": {f"FT_seed{s}": models[s]["checkpoint_sha256"] for s in SEEDS},
        "calibration": {f"FT_seed{s}": models[s]["selected_params"] for s in SEEDS},
        "w_base_selected": {str(s): models[s]["w_base_learn"] for s in SEEDS},
        "learned_weights": {str(s): models[s]["learned_weights"] for s in SEEDS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    d_learn = [seedmean_f1["FTlearn"][i] - seedmean_f1["FTv15"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d_v8 = [seedmean_f1["FTlearn"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FTlearn_FTv15": {"mean_delta": float(np.mean(d_learn)), "ci95": p31.paired_ci(d_learn, CI_SEEDS["delta_FTlearn_FTv15"], draws)},
        "delta_FTlearn_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_FTlearn_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FTlearn"][s]["f1"] > test_metrics["FTv15"][s]["f1"])
    v15_mean = agg["FTv15"]["f1"]["mean"]; learn_mean = agg["FTlearn"]["f1"]["mean"]
    gates = {
        "FTlearn_f1_ge_FTv15_plus_margin": bool(learn_mean >= v15_mean + MARGIN),
        "delta_FTlearn_FTv15_ci_lower_gt_0": bool(paired["delta_FTlearn_FTv15"]["ci95"][0] > 0),
        "FTlearn_precision_ge_FTv15_minus_margin": bool(agg["FTlearn"]["precision"]["mean"] >= agg["FTv15"]["precision"]["mean"] - PR_MARGIN),
        "FTlearn_recall_ge_FTv15_minus_margin": bool(agg["FTlearn"]["recall"]["mean"] >= agg["FTv15"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FTlearn_over_FTv15_ge_2of3": bool(seed_wins >= 2),
        "FTv15_mean_within_v15_tol": bool(abs(v15_mean - V15_MEAN) <= V15_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.52; learned 16-step stacking weights (validation coordinate ascent + L2 shrinkage to GC prior) vs GC-scaled stacking (v15 repro); reuse P2.43 top-4 ckpts; K10 fixed teacher pool; v14 temp/threshold per-seed; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "learn_mult_grid": LEARN_MULT_GRID, "learn_passes": LEARN_PASSES, "shrink_lam": SHRINK_LAM,
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[nm]) for nm in records}},
        "models": {f"FT_seed{s}": models[s] for s in SEEDS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "v15_reference_mean": V15_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FTlearn_over_FTv15": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_52_DONE {json.dumps({'pass': passed, 'FTlearn_f1': learn_mean, 'FTv15_f1': v15_mean, 'delta_FTlearn_FTv15': paired['delta_FTlearn_FTv15']['mean_delta'], 'seed_wins': seed_wins})}", flush=True)
    return summary


def setup_real(args):
    ctx = p43.setup_real(args)
    ctx["out"] = args.out or OUT
    ctx["ckpts"] = {s: P43_OUT / f"finetune_FT_seed{s}.pt" for s in SEEDS}
    for s, ck in ctx["ckpts"].items():
        if not ck.exists():
            raise RuntimeError(f"missing v14 checkpoint: {ck}")
    ctx["p43_summary"] = json.loads((P43_OUT / "summary.json").read_text())
    return ctx


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_52_smoke_out"
    if ctx["out"].resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    enc = ctx["encoder"]; head = p25.JointMLP(ctx["hidden"]["train"][0].shape[1]).to(ctx["device"])
    ctx["ckpts"] = {}
    for s in SEEDS:
        ck = ctx["out"] / f"finetune_FT_seed{s}.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in p43.TOP_LAYERS}}, ck)
        ctx["ckpts"][s] = ck
    ctx["p43_summary"] = {"models": {f"FT_seed{s}": {"selected_params": {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}} for s in SEEDS}}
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
        print("P2_52_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()