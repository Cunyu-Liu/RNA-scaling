#!/usr/bin/env python3
from __future__ import annotations

"""P2.63 — 发夹环惩罚 × focal K20 × 堆叠（环热力学先验，刷分杠杆㉒·决策结构先验深化，v16 候选）。

预注册 `prereg/P2_63_hairpin_stack.md`（已冻结）。复用 P2.45 FT20F ckpt（无重训）。
FT20Fstack=focal γ2 K20+GC 堆叠复现（P2.58，无环惩罚）；
FT20Fhp=同 ckpt/池/堆叠 + 发夹环长度依赖惩罚（npairs 跟踪，闭合发夹扣 w_loop×hairpin_cost(L)，
w_loop/w_base 联合 K20 val 校准）。唯一差异发夹环惩罚。freeze 后 test 一次。
"""

import argparse
import json
import math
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
OUT = BASE / "results" / "P2_63_hairpin_stack"
P45_OUT = BASE / "results" / "P2_45_focal_k20"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FT20Fstack", "FT20Fhp"]
CANDIDATE = "FT20Fhp"
BASELINE = "FT20Fstack"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FT20Fhp_FT20Fstack": 6301, "delta_FT20Fhp_v8": 6302}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
W_BASE_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
W_LOOP_GRID = [0.0, 0.1, 0.25, 0.5, 1.0]
HAIRPIN_TABLE = {3: 5.4, 4: 5.6, 5: 5.7, 6: 5.4, 7: 5.9, 8: 5.5, 9: 6.4}
FOCAL20_MEAN = 0.6641
FOCAL20_TOL = 0.01


def hairpin_cost(L):
    if L in HAIRPIN_TABLE:
        return HAIRPIN_TABLE[L]
    if L > 9:
        return 6.4 + 1.75 * math.log(L / 9.0)
    return 0.0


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


def stacking_nussinov(scores, stack_bonus, w_loop=0.0, min_loop=3):
    n = scores.shape[0]
    dp = np.zeros((n, n), dtype=np.float64)
    npairs = np.zeros((n, n), dtype=np.int32)
    trace = np.zeros((n, n), dtype=np.int32)
    paired = np.zeros((n, n), dtype=bool)
    for length in range(min_loop + 2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            best = dp[i, j - 1]; choice = 0; bestnp = npairs[i, j - 1]
            value = dp[i + 1, j]
            if value > best:
                best, choice, bestnp = value, 1, npairs[i + 1, j]
            sb = stack_bonus[i, j] if (i + 1 <= j - 1 and paired[i + 1, j - 1]) else 0.0
            hp = w_loop * hairpin_cost(j - i - 1) if (w_loop > 0 and npairs[i + 1, j - 1] == 0) else 0.0
            value = dp[i + 1, j - 1] + scores[i, j] + sb - hp
            if value > best:
                best, choice, bestnp = value, 2, npairs[i + 1, j - 1] + 1
            if j - i >= 2:
                split_values = dp[i, i + 1:j] + dp[i + 1:j, j]
                split = int(np.argmax(split_values))
                value = split_values[split]
                if value > best:
                    best, choice = value, 3 + i + 1 + split
                    bestnp = npairs[i, i + 1 + split] + npairs[i + 1 + split + 1, j]
            dp[i, j] = best; trace[i, j] = choice; npairs[i, j] = bestnp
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
        pred = p25.normalize_pairs(stacking_nussinov(dm, sb, 0.0))
        f1, precision, recall = p26.prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(precision); recs.append(recall)
    return {"f1": float(np.mean(f1s)), "precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "per_sequence": {"f1": f1s, "precision": precs, "recall": recs}}


def evaluate_hp(scores, bonuses, records, pools, w_base, w_loop, temperature, length_thresholds, distance_offsets):
    f1s, precs, recs = [], [], []
    for raw, bonus, rec, pool in zip(scores, bonuses, records, pools):
        dm = p26.decision_matrix(raw, bonus, rec["ids"], pool, temperature, length_thresholds, distance_offsets)
        sb = gc_stack_bonus(rec["ids"], w_base)
        pred = p25.normalize_pairs(stacking_nussinov(dm, sb, w_loop))
        f1, precision, recall = p26.prf(pred, set(rec["pairs"]))
        f1s.append(f1); precs.append(precision); recs.append(recall)
    return {"f1": float(np.mean(f1s)), "precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "per_sequence": {"f1": f1s, "precision": precs, "recall": recs}}


def prediction_rows_hp(split, seed, arm, raw, recs, pools, params, metrics, w_base, w_loop):
    rows = []
    for idx, (scores, rec, pool) in enumerate(zip(raw, recs, pools)):
        bonus = p26.bonus_matrix(rec["ids"])
        dm = p26.decision_matrix(scores, bonus, rec["ids"], pool, **params)
        sb = gc_stack_bonus(rec["ids"], w_base)
        pred = {(int(i), int(j)) for i, j in p25.normalize_pairs(stacking_nussinov(dm, sb, w_loop))}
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
    pools20 = {"train": p36.make_pools_k(v7_net, hidden["train"], trn, device, 20),
               "val": p36.make_pools_k(v7_net, hidden["val"], val, device, 20),
               "test": p36.make_pools_k(v7_net, hidden["test"], te, device, 20)}
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in val]
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    p45_summary = ctx["p45_summary"]
    head = p25.JointMLP(d).to(device)

    models = {}
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for seed in SEEDS:
        alive()
        load_model(enc, head, ctx["ckpts_ft20f"][seed], device)
        raw_val, _ = p43.arm_scores_ft(enc, head, val, device)
        raw_test, _ = p43.arm_scores_ft(enc, head, te, device)
        params = p45_summary["models"][f"FT20F_seed{seed}"]["selected_params"]
        # baseline: w_base only (no hairpin)
        best_wb, best_key = 0.0, (-1, -1)
        curve_b = []
        for w in W_BASE_GRID:
            mv = evaluate_gc(raw_val, bonus_val, val, pools20["val"], w, **params)
            curve_b.append({"w_base": w, "val_f1": mv["f1"]})
            k = (mv["f1"], mv["precision"])
            if k > best_key:
                best_key, best_wb = k, w
        # candidate: w_base x w_loop joint
        best_hp, best_key = (0.0, 0.0), (-1, -1)
        curve_hp = []
        for w in W_BASE_GRID:
            for wl in W_LOOP_GRID:
                mv = evaluate_hp(raw_val, bonus_val, val, pools20["val"], w, wl, **params)
                curve_hp.append({"w_base": w, "w_loop": wl, "val_f1": mv["f1"]})
                k = (mv["f1"], mv["precision"])
                if k > best_key:
                    best_key, best_hp = k, (w, wl)
        models[seed] = {"ckpt_ft20f": ctx["ckpts_ft20f"][seed].name, "ckpt_ft20f_sha256": p28.sha256_file(ctx["ckpts_ft20f"][seed]),
                        "params": params, "w_base_baseline": best_wb, "w_base_val_curve_baseline": curve_b,
                        "w_base_hp": best_hp[0], "w_loop_hp": best_hp[1], "hp_val_curve": curve_hp}
        m_b = evaluate_gc(raw_test, bonus_test, te, pools20["test"], best_wb, **params)
        m_hp = evaluate_hp(raw_test, bonus_test, te, pools20["test"], best_hp[0], best_hp[1], **params)
        for arm, m in (("FT20Fstack", m_b), ("FT20Fhp", m_hp)):
            test_metrics[arm][seed] = {k: float(m[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in m["per_sequence"][k]] for k in METRICS}
            if arm == "FT20Fhp":
                pred_rows += prediction_rows_hp("test", seed, arm, raw_test, te, pools20["test"], params, m, best_hp[0], best_hp[1])
            else:
                pred_rows += prediction_rows_hp("test", seed, arm, raw_test, te, pools20["test"], params, m, best_wb, 0.0)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    freeze = {
        "protocol": "P2.63", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT,
        "w_base_grid": W_BASE_GRID, "w_loop_grid": W_LOOP_GRID, "hairpin_table": HAIRPIN_TABLE,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "pool_signatures": {n: v9.pool_signature(pools20[n]) for n in records},
        "checkpoints": {f"FT20F_seed{s}": models[s]["ckpt_ft20f_sha256"] for s in SEEDS},
        "calibration": {f"FT20F_seed{s}": models[s]["params"] for s in SEEDS},
        "w_base_baseline_selected": {str(s): models[s]["w_base_baseline"] for s in SEEDS},
        "hp_selected": {str(s): [models[s]["w_base_hp"], models[s]["w_loop_hp"]] for s in SEEDS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    d_hp = [seedmean_f1["FT20Fhp"][i] - seedmean_f1["FT20Fstack"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d_v8 = [seedmean_f1["FT20Fhp"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FT20Fhp_FT20Fstack": {"mean_delta": float(np.mean(d_hp)), "ci95": p31.paired_ci(d_hp, CI_SEEDS["delta_FT20Fhp_FT20Fstack"], draws)},
        "delta_FT20Fhp_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_FT20Fhp_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FT20Fhp"][s]["f1"] > test_metrics["FT20Fstack"][s]["f1"])
    b_mean = agg["FT20Fstack"]["f1"]["mean"]; hp_mean = agg["FT20Fhp"]["f1"]["mean"]
    gates = {
        "FT20Fhp_f1_ge_FT20Fstack_plus_margin": bool(hp_mean >= b_mean + MARGIN),
        "delta_FT20Fhp_FT20Fstack_ci_lower_gt_0": bool(paired["delta_FT20Fhp_FT20Fstack"]["ci95"][0] > 0),
        "FT20Fhp_precision_ge_FT20Fstack_minus_margin": bool(agg["FT20Fhp"]["precision"]["mean"] >= agg["FT20Fstack"]["precision"]["mean"] - PR_MARGIN),
        "FT20Fhp_recall_ge_FT20Fstack_minus_margin": bool(agg["FT20Fhp"]["recall"]["mean"] >= agg["FT20Fstack"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FT20Fhp_over_FT20Fstack_ge_2of3": bool(seed_wins >= 2),
        "FT20Fstack_mean_within_focal20_tol": bool(abs(b_mean - FOCAL20_MEAN) <= FOCAL20_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.63; hairpin loop penalty x focal K20 x GC-stacking: FT20Fhp (same P2.45 FT20F ckpt + K20 pool + GC stacking + hairpin length-dependent penalty w_loop*hairpin_cost(L) when closing hairpin, npairs-tracked DP, w_loop/w_base joint K20 val-calibrated) vs FT20Fstack (P2.58 repro, no hairpin penalty); only hairpin penalty differs; reuse ckpt no retrain; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT,
        "w_base_grid": W_BASE_GRID, "w_loop_grid": W_LOOP_GRID, "hairpin_table": HAIRPIN_TABLE,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS,
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools20[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools20[nm]) for nm in records}},
        "models": {f"FT20F_seed{s}": models[s] for s in SEEDS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "focal20_reference_mean": FOCAL20_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FT20Fhp_over_FT20Fstack": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_63_DONE {json.dumps({'pass': passed, 'FT20Fhp_f1': hp_mean, 'FT20Fstack_f1': b_mean, 'delta_FT20Fhp_FT20Fstack': paired['delta_FT20Fhp_FT20Fstack']['mean_delta'], 'seed_wins': seed_wins, 'hp': [[models[s]['w_base_hp'], models[s]['w_loop_hp']] for s in SEEDS]})}", flush=True)
    return summary


def setup_real(args):
    ctx = p43.setup_real(args)
    ctx["out"] = args.out or OUT
    ctx["ckpts_ft20f"] = {s: P45_OUT / f"finetune_FT20F_seed{s}.pt" for s in SEEDS}
    for s, ck in ctx["ckpts_ft20f"].items():
        if not ck.exists():
            raise RuntimeError(f"missing focal K20 checkpoint: {ck}")
    ctx["p45_summary"] = json.loads((P45_OUT / "summary.json").read_text())
    return ctx


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_63_smoke_out"
    if ctx["out"].resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    enc = ctx["encoder"]; head = p25.JointMLP(ctx["hidden"]["train"][0].shape[1]).to(ctx["device"])
    ctx["ckpts_ft20f"] = {}
    for s in SEEDS:
        ck = ctx["out"] / f"finetune_FT20F_seed{s}.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in p43.TOP_LAYERS}}, ck)
        ctx["ckpts_ft20f"][s] = ck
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
        print("P2_63_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()