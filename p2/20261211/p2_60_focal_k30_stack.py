#!/usr/bin/env python3
from __future__ import annotations

"""P2.60 — focal K30 读出 × 堆叠（硬负例剂量响应，刷分杠杆⑲·读出判别强化，v16 候选）。

预注册 `prereg/P2_60_focal_k30_stack.md`（已冻结）。
FT20Fstack=focal K20 复现（P2.45 FT20F ckpt γ2,α0.5 + K20 池 + GC 堆叠，w_base K20 val 校准）＝P2.58 复现；
FT30Fstack=focal K30 读出（train_ft_focal γ2,α0.5，top-4 微调，K30 池，val 早停）+ K30 池 + GC 堆叠
（温度/阈值 p31.calibrate_grid + w_base K30 val 校准）。
唯一差异池大小 K30 vs K20（硬负例剂量响应）。freeze 后 test 一次。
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
import p2_36_solver_v11 as p36  # noqa: E402
import p2_43_top_finetune as p43  # noqa: E402
import p2_45_focal_k20 as p45  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_60_focal_k30_stack"
P45_OUT = BASE / "results" / "P2_45_focal_k20"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FT20Fstack", "FT30Fstack"]
CANDIDATE = "FT30Fstack"
BASELINE = "FT20Fstack"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FT30Fstack_FT20Fstack": 6001, "delta_FT30Fstack_v8": 6002}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
W_BASE_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
FOCAL20_MEAN = 0.6641
FOCAL20_TOL = 0.01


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


def calibrate_w(raw_val, bonus_val, val, pool_val, params):
    best_w, best_key = 0.0, (-1, -1)
    curve = []
    for w in W_BASE_GRID:
        mv = evaluate_gc(raw_val, bonus_val, val, pool_val, w, **params)
        curve.append({"w_base": w, "val_f1": mv["f1"]})
        k = (mv["f1"], mv["precision"])
        if k > best_key:
            best_key, best_w = k, w
    return best_w, curve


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
    v7_net, v8_ref, enc, base_top = ctx["v7_net"], ctx["v8_reference"], ctx["encoder"], ctx["base_top"]
    trn, val, te = records["train"], records["val"], records["test"]
    d = hidden["train"][0].shape[1]

    def alive():
        if guard is not None:
            guard.verify_cuda_alive()

    alive()
    pools20 = {"train": p36.make_pools_k(v7_net, hidden["train"], trn, device, 20),
               "val": p36.make_pools_k(v7_net, hidden["val"], val, device, 20),
               "test": p36.make_pools_k(v7_net, hidden["test"], te, device, 20)}
    pools30 = {"train": p36.make_pools_k(v7_net, hidden["train"], trn, device, 30),
               "val": p36.make_pools_k(v7_net, hidden["val"], val, device, 30),
               "test": p36.make_pools_k(v7_net, hidden["test"], te, device, 30)}
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in val]
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    p45_summary = ctx["p45_summary"]

    models = {}
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for seed in SEEDS:
        alive()
        # FT20Fstack: focal K20, reuse P2.45 FT20F ckpt
        head = p25.JointMLP(d).to(device)
        load_model(enc, head, ctx["ckpts_ft20f"][seed], device)
        raw_val20, _ = p43.arm_scores_ft(enc, head, val, device)
        raw_test20, _ = p43.arm_scores_ft(enc, head, te, device)
        params20 = p45_summary["models"][f"FT20F_seed{seed}"]["selected_params"]
        w20, curve20 = calibrate_w(raw_val20, bonus_val, val, pools20["val"], params20)
        # FT30Fstack: focal K30, train from base
        alive()
        p45.reset_top(enc, base_top)
        torch.manual_seed(seed)
        headF = p25.JointMLP(d).to(device)
        infoF = p45.train_ft_focal(enc, headF, trn, pools30["train"], val, pools30["val"], device, seed, f"FT30F_seed{seed}")
        ckF = out / f"finetune_FT30F_seed{seed}.pt"
        torch.save({"head": headF.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in TOP_LAYERS}}, ckF)
        raw_val30, _ = p43.arm_scores_ft(enc, headF, val, device)
        raw_test30, _ = p43.arm_scores_ft(enc, headF, te, device)
        params30, vm30, _, bnd30 = p31.calibrate_grid(raw_val30, bonus_val, val, pools30["val"], GRID_EXT)
        w30, curve30 = calibrate_w(raw_val30, bonus_val, val, pools30["val"], params30)
        models[seed] = {"ckpt_ft20f": ctx["ckpts_ft20f"][seed].name, "ckpt_ft20f_sha256": p28.sha256_file(ctx["ckpts_ft20f"][seed]),
                        "ckpt_ft30f": ckF.name, "ckpt_ft30f_sha256": p28.sha256_file(ckF),
                        "training_ft30f": infoF, "params_ft20f": params20, "params_ft30f": params30,
                        "val_metrics_ft30f": vm30, "boundary_ft30f": bnd30,
                        "w_base_ft20f": w20, "w_base_val_curve_ft20f": curve20,
                        "w_base_ft30f": w30, "w_base_val_curve_ft30f": curve30}
        m_20 = evaluate_gc(raw_test20, bonus_test, te, pools20["test"], w20, **params20)
        m_30 = evaluate_gc(raw_test30, bonus_test, te, pools30["test"], w30, **params30)
        for arm, m in (("FT20Fstack", m_20), ("FT30Fstack", m_30)):
            test_metrics[arm][seed] = {k: float(m[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in m["per_sequence"][k]] for k in METRICS}
            if arm == "FT30Fstack":
                pred_rows += prediction_rows_gc("test", seed, arm, raw_test30, te, pools30["test"], params30, m, w30)
            else:
                pred_rows += prediction_rows_gc("test", seed, arm, raw_test20, te, pools20["test"], params20, m, w20)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    freeze = {
        "protocol": "P2.60", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "focal_gamma": p45.FOCAL_GAMMA, "focal_alpha": p45.FOCAL_ALPHA,
        "pool_signatures": {"K20": {n: v9.pool_signature(pools20[n]) for n in records},
                            "K30": {n: v9.pool_signature(pools30[n]) for n in records}},
        "checkpoints": {f"{arm}_seed{s}": models[s]["ckpt_ft20f_sha256" if arm == "FT20Fstack" else "ckpt_ft30f_sha256"] for arm in ARMS for s in SEEDS},
        "calibration": {f"FT20Fstack_seed{s}": models[s]["params_ft20f"] for s in SEEDS} | {f"FT30Fstack_seed{s}": models[s]["params_ft30f"] for s in SEEDS},
        "w_base_selected": {f"FT20Fstack_{s}": models[s]["w_base_ft20f"] for s in SEEDS} | {f"FT30Fstack_{s}": models[s]["w_base_ft30f"] for s in SEEDS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    d_30 = [seedmean_f1["FT30Fstack"][i] - seedmean_f1["FT20Fstack"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d_v8 = [seedmean_f1["FT30Fstack"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FT30Fstack_FT20Fstack": {"mean_delta": float(np.mean(d_30)), "ci95": p31.paired_ci(d_30, CI_SEEDS["delta_FT30Fstack_FT20Fstack"], draws)},
        "delta_FT30Fstack_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_FT30Fstack_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FT30Fstack"][s]["f1"] > test_metrics["FT20Fstack"][s]["f1"])
    f20_mean = agg["FT20Fstack"]["f1"]["mean"]; f30_mean = agg["FT30Fstack"]["f1"]["mean"]
    gates = {
        "FT30Fstack_f1_ge_FT20Fstack_plus_margin": bool(f30_mean >= f20_mean + MARGIN),
        "delta_FT30Fstack_FT20Fstack_ci_lower_gt_0": bool(paired["delta_FT30Fstack_FT20Fstack"]["ci95"][0] > 0),
        "FT30Fstack_precision_ge_FT20Fstack_minus_margin": bool(agg["FT30Fstack"]["precision"]["mean"] >= agg["FT20Fstack"]["precision"]["mean"] - PR_MARGIN),
        "FT30Fstack_recall_ge_FT20Fstack_minus_margin": bool(agg["FT30Fstack"]["recall"]["mean"] >= agg["FT20Fstack"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FT30Fstack_over_FT20Fstack_ge_2of3": bool(seed_wins >= 2),
        "FT20Fstack_mean_within_focal20_tol": bool(abs(f20_mean - FOCAL20_MEAN) <= FOCAL20_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.60; focal K30 readout x GC-stacking (hard-negative dose-response): FT30Fstack (focal K30 train_ft_focal gamma2 alpha0.5 top-4 finetune + K30 pool + GC stacking, temp/threshold p31.calibrate_grid + w_base K30 val-calibrated) vs FT20Fstack (P2.45 FT20F focal-K20 ckpt + K20 pool + GC stacking, P2.58 repro); only pool size differs (K30 vs K20); freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "focal_gamma": p45.FOCAL_GAMMA, "focal_alpha": p45.FOCAL_ALPHA,
        "pools": {"K20": {"recall": {nm: v9.pool_recall(records[nm], pools20[nm]) for nm in records},
                          "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools20[nm]) for nm in records}},
                  "K30": {"recall": {nm: v9.pool_recall(records[nm], pools30[nm]) for nm in records},
                          "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools30[nm]) for nm in records}}},
        "models": {f"seed{s}": models[s] for s in SEEDS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "focal20_reference_mean": FOCAL20_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FT30Fstack_over_FT20Fstack": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_60_DONE {json.dumps({'pass': passed, 'FT30Fstack_f1': f30_mean, 'FT20Fstack_f1': f20_mean, 'delta_FT30Fstack_FT20Fstack': paired['delta_FT30Fstack_FT20Fstack']['mean_delta'], 'seed_wins': seed_wins, 'w_base': [[models[s]['w_base_ft20f'], models[s]['w_base_ft30f']] for s in SEEDS]})}", flush=True)
    return summary


def setup_real(args):
    ctx = p43.setup_real(args)
    ctx["out"] = args.out or OUT
    enc = ctx["encoder"]
    ctx["base_top"] = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in TOP_LAYERS}
    ctx["ckpts_ft20f"] = {s: P45_OUT / f"finetune_FT20F_seed{s}.pt" for s in SEEDS}
    for s, ck in ctx["ckpts_ft20f"].items():
        if not ck.exists():
            raise RuntimeError(f"missing focal K20 checkpoint: {ck}")
    ctx["p45_summary"] = json.loads((P45_OUT / "summary.json").read_text())
    return ctx


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_60_smoke_out"
    if ctx["out"].resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    enc = ctx["encoder"]
    ctx["base_top"] = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in p43.TOP_LAYERS}
    head = p25.JointMLP(ctx["hidden"]["train"][0].shape[1]).to(ctx["device"])
    ctx["ckpts_ft20f"] = {}
    for s in SEEDS:
        ck = ctx["out"] / f"finetune_FT20F_seed{s}.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in p43.TOP_LAYERS}}, ck)
        ctx["ckpts_ft20f"][s] = ck
    ctx["p45_summary"] = {"models": {f"FT20F_seed{s}": {"selected_params": {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}} for s in SEEDS}}
    global TOP_LAYERS
    TOP_LAYERS = p43.TOP_LAYERS
    p45.TOP_LAYERS = p43.TOP_LAYERS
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
        print("P2_60_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()