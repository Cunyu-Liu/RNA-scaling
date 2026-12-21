#!/usr/bin/env python3
from __future__ import annotations

"""P2.58 — focal 硬负例读出 × K20 × 堆叠先验（刷分杠杆⑰·读出×决策×供给 triple 交互，v16 候选）。

预注册 `prereg/P2_58_focal_stack.md`（已冻结）。
FTv15=v15 复现（P2.43 FT ckpt K10 训练 + K10 池 + GC 堆叠，w_base K10 val 校准）；
FT20Fstack=P2.45 FT20F ckpt（focal K20 训练 γ2,α0.5）+ K20 池 + GC 堆叠（w_base K20 val 校准，P2.45 FT20F 温度/阈值）。
检验 focal 读出（拒假增强）+ K20 高召回 + GC 堆叠决策拒假 triple 交互是否超越 v15。freeze 后 test 一次。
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

BASE = p25.BASE
OUT = BASE / "results" / "P2_58_focal_stack"
P43_OUT = BASE / "results" / "P2_43_top_finetune"
P45_OUT = BASE / "results" / "P2_45_focal_k20"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FTv15", "FT20Fstack"]
CANDIDATE = "FT20Fstack"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FT20Fstack_FTv15": 5801, "delta_FT20Fstack_v8": 5802}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
W_BASE_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
V15_MEAN = 0.6588
V15_TOL = 0.01
FT20F_NUSSINOV_MEAN = 0.6522  # P2.45 FT20F focal K20 standard Nussinov (descriptive)
FT20STACK_MEAN = 0.6411  # P2.56 FT20stack BCE K20 + stacking (descriptive, isolates focal)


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
    """Maximize pair scores plus bonus[i,j] if both (i,j),(i+1,j-1) occur.

    F = free endpoints. B forces an outer pair. U forbids that outer pair.
    One scalar F plus a flag indicating which optimum won is insufficient:
    a locally suboptimal B can activate a sufficiently large outer bonus.
    """
    scores = np.asarray(scores, dtype=np.float64)
    stack_bonus = np.asarray(stack_bonus, dtype=np.float64)
    n = scores.shape[0]
    if min_loop < 0 or scores.shape != (n, n) or stack_bonus.shape != (n, n):
        raise ValueError("invalid score dimensions or loop size")
    free = np.zeros((n, n))
    bound = np.full((n, n), -np.inf)
    unbound = np.zeros((n, n))
    split = np.zeros((n, n), dtype=np.int32)
    take_pair = np.zeros((n, n), dtype=bool)
    take_inner_pair = np.zeros((n, n), dtype=bool)
    for length in range(min_loop + 2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best, step = free[i, j - 1], 0
            if free[i + 1, j] > best:
                best, step = free[i + 1, j], 1
            drop = best
            if j > i + 1:
                # [i,k] and [k+1,j] have no shared nucleotide.
                values = free[i, i+1:j] + free[i+2:j+1, j]
                k = int(np.argmax(values))
                if values[k] > best:
                    best, step = values[k], i + 1 + k + 2
            unbound[i, j], split[i, j] = best, step
            stacked = bound[i+1, j-1] + stack_bonus[i, j]
            other = unbound[i+1, j-1]
            take_inner_pair[i, j] = stacked > other
            bound[i, j] = scores[i, j] + max(stacked, other)
            take_pair[i, j] = bound[i, j] > drop and bound[i, j] >= best
            free[i, j] = max(bound[i, j], best)
    F, B, U = 0, 1, 2
    pairs, todo = [], [(0, n-1, F)]
    while todo:
        i, j, state = todo.pop()
        if j - i <= min_loop:
            continue
        if state == F:
            state = B if take_pair[i, j] else U
        if state == B:
            pairs.append((i, j))
            todo.append((i+1, j-1, B if take_inner_pair[i, j] else U))
        else:
            step = int(split[i, j])
            if step == 0:
                todo.append((i, j-1, F))
            elif step == 1:
                todo.append((i+1, j, F))
            else:
                k = step - 2
                todo.extend([(i, k, F), (k+1, j, F)])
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


def load_model(enc, head, ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device)
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(ck["top"][li])
    head.load_state_dict(ck["head"])
    enc.eval(); head.eval()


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
    pools10 = {"train": v9.make_pools(v7_net, hidden["train"], trn, device),
               "val": v9.make_pools(v7_net, hidden["val"], val, device),
               "test": v9.make_pools(v7_net, hidden["test"], te, device)}
    pools20 = {"train": p36.make_pools_k(v7_net, hidden["train"], trn, device, 20),
               "val": p36.make_pools_k(v7_net, hidden["val"], val, device, 20),
               "test": p36.make_pools_k(v7_net, hidden["test"], te, device, 20)}
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in val]
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    p43_summary = ctx["p43_summary"]
    p45_summary = ctx["p45_summary"]
    head = p25.JointMLP(d).to(device)

    models = {}
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for seed in SEEDS:
        alive()
        # FTv15: K10, P2.43 FT ckpt
        load_model(enc, head, ctx["ckpts_v15"][seed], device)
        raw_val10, _ = p43.arm_scores_ft(enc, head, val, device)
        raw_test10, _ = p43.arm_scores_ft(enc, head, te, device)
        params10 = p43_summary["models"][f"FT_seed{seed}"]["selected_params"]
        w15, curve15 = calibrate_w(raw_val10, bonus_val, val, pools10["val"], params10)
        # FT20Fstack: K20, P2.45 FT20F focal ckpt
        load_model(enc, head, ctx["ckpts_ft20f"][seed], device)
        raw_val20, _ = p43.arm_scores_ft(enc, head, val, device)
        raw_test20, _ = p43.arm_scores_ft(enc, head, te, device)
        params20 = p45_summary["models"][f"FT20F_seed{seed}"]["selected_params"]
        w20f, curve20f = calibrate_w(raw_val20, bonus_val, val, pools20["val"], params20)
        models[seed] = {"ckpt_v15": ctx["ckpts_v15"][seed].name, "ckpt_v15_sha256": p28.sha256_file(ctx["ckpts_v15"][seed]),
                        "ckpt_ft20f": ctx["ckpts_ft20f"][seed].name, "ckpt_ft20f_sha256": p28.sha256_file(ctx["ckpts_ft20f"][seed]),
                        "params_v15": params10, "params_ft20f": params20,
                        "w_base_v15": w15, "w_base_val_curve_v15": curve15,
                        "w_base_ft20f": w20f, "w_base_val_curve_ft20f": curve20f}
        m_v15 = evaluate_gc(raw_test10, bonus_test, te, pools10["test"], w15, **params10)
        m_20 = evaluate_gc(raw_test20, bonus_test, te, pools20["test"], w20f, **params20)
        for arm, m in (("FTv15", m_v15), ("FT20Fstack", m_20)):
            test_metrics[arm][seed] = {k: float(m[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in m["per_sequence"][k]] for k in METRICS}
            if arm == "FT20Fstack":
                pred_rows += prediction_rows_gc("test", seed, arm, raw_test20, te, pools20["test"], params20, m, w20f)
            else:
                pred_rows += prediction_rows_gc("test", seed, arm, raw_test10, te, pools10["test"], params10, m, w15)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    freeze = {
        "protocol": "P2.58", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "pool_signatures": {"K10": {n: v9.pool_signature(pools10[n]) for n in records},
                            "K20": {n: v9.pool_signature(pools20[n]) for n in records}},
        "checkpoints": {f"{arm}_seed{s}": models[s]["ckpt_v15_sha256" if arm == "FTv15" else "ckpt_ft20f_sha256"] for arm in ARMS for s in SEEDS},
        "calibration": {f"FTv15_seed{s}": models[s]["params_v15"] for s in SEEDS} | {f"FT20Fstack_seed{s}": models[s]["params_ft20f"] for s in SEEDS},
        "w_base_selected": {f"FTv15_{s}": models[s]["w_base_v15"] for s in SEEDS} | {f"FT20Fstack_{s}": models[s]["w_base_ft20f"] for s in SEEDS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    d_20 = [seedmean_f1["FT20Fstack"][i] - seedmean_f1["FTv15"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d_v8 = [seedmean_f1["FT20Fstack"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FT20Fstack_FTv15": {"mean_delta": float(np.mean(d_20)), "ci95": p31.paired_ci(d_20, CI_SEEDS["delta_FT20Fstack_FTv15"], draws)},
        "delta_FT20Fstack_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_FT20Fstack_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FT20Fstack"][s]["f1"] > test_metrics["FTv15"][s]["f1"])
    v15_mean = agg["FTv15"]["f1"]["mean"]; s20_mean = agg["FT20Fstack"]["f1"]["mean"]
    gates = {
        "FT20Fstack_f1_ge_FTv15_plus_margin": bool(s20_mean >= v15_mean + MARGIN),
        "delta_FT20Fstack_FTv15_ci_lower_gt_0": bool(paired["delta_FT20Fstack_FTv15"]["ci95"][0] > 0),
        "FT20Fstack_precision_ge_FTv15_minus_margin": bool(agg["FT20Fstack"]["precision"]["mean"] >= agg["FTv15"]["precision"]["mean"] - PR_MARGIN),
        "FT20Fstack_recall_ge_FTv15_minus_margin": bool(agg["FT20Fstack"]["recall"]["mean"] >= agg["FTv15"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FT20Fstack_over_FTv15_ge_2of3": bool(seed_wins >= 2),
        "FTv15_mean_within_v15_tol": bool(abs(v15_mean - V15_MEAN) <= V15_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.58; focal hard-neg readout x K20 x GC-stacking triple interaction: FT20Fstack (P2.45 FT20F focal-K20-trained ckpt gamma2 alpha0.5 + K20 pool + GC stacking, w_base K20 val-calibrated, P2.45 FT20F temp/threshold) vs FTv15 (P2.43 FT K10-trained ckpt + K10 pool + GC stacking, v15 repro); tests whether focal readout unlocks K20 higher recall with stacking; reuse ckpts no retrain; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "pools": {"K10": {"recall": {nm: v9.pool_recall(records[nm], pools10[nm]) for nm in records},
                          "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools10[nm]) for nm in records}},
                  "K20": {"recall": {nm: v9.pool_recall(records[nm], pools20[nm]) for nm in records},
                          "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools20[nm]) for nm in records}}},
        "models": {f"seed{s}": models[s] for s in SEEDS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "v15_reference_mean": V15_MEAN, "ft20f_nussinov_reference_mean": FT20F_NUSSINOV_MEAN,
        "ft20stack_reference_mean": FT20STACK_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FT20Fstack_over_FTv15": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_58_DONE {json.dumps({'pass': passed, 'FT20Fstack_f1': s20_mean, 'FTv15_f1': v15_mean, 'delta_FT20Fstack_FTv15': paired['delta_FT20Fstack_FTv15']['mean_delta'], 'seed_wins': seed_wins, 'w_base': [[models[s]['w_base_v15'], models[s]['w_base_ft20f']] for s in SEEDS]})}", flush=True)
    return summary


def setup_real(args):
    ctx = p43.setup_real(args)
    ctx["out"] = args.out or OUT
    ctx["ckpts_v15"] = {s: P43_OUT / f"finetune_FT_seed{s}.pt" for s in SEEDS}
    ctx["ckpts_ft20f"] = {s: P45_OUT / f"finetune_FT20F_seed{s}.pt" for s in SEEDS}
    for s in SEEDS:
        for ck in (ctx["ckpts_v15"][s], ctx["ckpts_ft20f"][s]):
            if not ck.exists():
                raise RuntimeError(f"missing checkpoint: {ck}")
    ctx["p43_summary"] = json.loads((P43_OUT / "summary.json").read_text())
    ctx["p45_summary"] = json.loads((P45_OUT / "summary.json").read_text())
    return ctx


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_56_smoke_out"
    if ctx["out"].resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    enc = ctx["encoder"]; head = p25.JointMLP(ctx["hidden"]["train"][0].shape[1]).to(ctx["device"])
    ctx["ckpts_v15"] = {}; ctx["ckpts_ft20f"] = {}
    for s in SEEDS:
        for key, fn in (("ckpts_v15", f"finetune_FT_seed{s}.pt"), ("ckpts_ft20f", f"finetune_FT20F_seed{s}.pt")):
            ck = ctx["out"] / fn
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in p43.TOP_LAYERS}}, ck)
            ctx[key][s] = ck
    ctx["p43_summary"] = {"models": {f"FT_seed{s}": {"selected_params": {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}} for s in SEEDS}}
    ctx["p45_summary"] = {"models": {f"FT20F_seed{s}": {"selected_params": {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}} for s in SEEDS}}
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
        print("P2_58_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()