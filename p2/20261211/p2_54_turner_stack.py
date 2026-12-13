#!/usr/bin/env python3
from __future__ import annotations

"""P2.54 — 真实 Turner 2004 堆叠自由能（刷分杠杆⑬，v16 候选）。

预注册 `prereg/P2_54_turner_stack.md`（已冻结）。复用 P2.43 三个 v14 微调 ckpt（top-4）。
FTv15=v15 复现（GC 缩放 stacking，w_base 验证集校准）；
FTturner=真实 Turner 2004 最近邻堆叠 stacking（stack_bonus=w_base×(−STACK[outer][inner]/100)，
STACK 为 ViennaRNA rna_turner2004.par # stack 表，按 (闭合配对类型,内层配对类型) 索引，w_base 验证集校准）。
K10 固定老师池；v14 温度/阈值 per-seed 复用；freeze 后 test 一次。STACK 表 sha 入 provenance（fail-closed 校验）。
"""

import argparse
import hashlib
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
OUT = BASE / "results" / "P2_54_turner_stack"
P43_OUT = BASE / "results" / "P2_43_top_finetune"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FTv15", "FTturner"]
CANDIDATE = "FTturner"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FTturner_FTv15": 5401, "delta_FTturner_v8": 5402}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
W_BASE_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
V15_MEAN = 0.6588
V15_TOL = 0.01

# Turner 2004 stacking ΔG°37 (0.01 kcal/mol), rows=closing pair type, cols=inner pair type.
# Order: CG=0, GC=1, GU=2, UG=3, AU=4, UA=5, NN=6. Source: ViennaRNA rna_turner2004.par # stack.
STACK = [
    [-240, -330, -210, -140, -210, -210, -140],
    [-330, -340, -250, -150, -220, -240, -150],
    [-210, -250, 130, -50, -140, -130, 130],
    [-140, -150, -50, 30, -60, -100, 30],
    [-210, -220, -140, -60, -110, -90, -60],
    [-210, -240, -130, -100, -90, -130, -90],
    [-140, -150, 130, 30, -60, -90, 130],
]
STACK_PAR_SHA = "6770148019932a8b303d970dbfe460c9427a72e38cd8181c15949b50bc63df26"
PAIR_TYPE = {(1, 2): 0, (2, 1): 1, (2, 3): 2, (3, 2): 3, (0, 3): 4, (3, 0): 5}


def pair_type(a, b):
    return PAIR_TYPE.get((a, b), 6)


def verify_stack_par():
    par = HERE / "turner2004_stack.par"
    sha = hashlib.sha256(par.read_bytes()).hexdigest()
    if sha != STACK_PAR_SHA:
        raise RuntimeError(f"turner2004_stack.par sha mismatch: {sha}")
    rows = []
    in_stack = False
    for line in par.read_text().splitlines():
        if line.strip() == "# stack":
            in_stack = True
            continue
        if in_stack and line.strip().startswith("# stack_enthalpies"):
            break
        if in_stack and "/*" in line and not line.strip().startswith("/*"):
            nums = [int(x) for x in line.split("/*")[0].split()]
            if len(nums) == 7:
                rows.append(nums)
    if rows != STACK:
        raise RuntimeError("embedded STACK != turner2004_stack.par # stack table")
    return sha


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


def turner_stack_bonus(ids, w_base):
    from p2_25_solver_candidate_recall import COMP
    n = len(ids)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 4, n):
            if i + 1 > j - 1 or ids[j - 1] not in COMP.get(ids[i + 1], set()):
                continue
            ot = pair_type(ids[i], ids[j])
            it = pair_type(ids[i + 1], ids[j - 1])
            out[i, j] = w_base * (-STACK[ot][it] / 100.0)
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


def evaluate_turner(scores, bonuses, records, pools, w_base, temperature, length_thresholds, distance_offsets):
    f1s, precs, recs = [], [], []
    for raw, bonus, rec, pool in zip(scores, bonuses, records, pools):
        dm = p26.decision_matrix(raw, bonus, rec["ids"], pool, temperature, length_thresholds, distance_offsets)
        sb = turner_stack_bonus(rec["ids"], w_base)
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


def prediction_rows_turner(split, seed, arm, raw, recs, pools, params, metrics, w_base):
    rows = []
    for idx, (scores, rec, pool) in enumerate(zip(raw, recs, pools)):
        bonus = p26.bonus_matrix(rec["ids"])
        dm = p26.decision_matrix(scores, bonus, rec["ids"], pool, **params)
        sb = turner_stack_bonus(rec["ids"], w_base)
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
    stack_par_sha = verify_stack_par()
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
        best_w15, best_key = 0.0, (-1, -1)
        val_curve15 = []
        for w in W_BASE_GRID:
            mv = evaluate_gc(raw_val, bonus_val, val, pools["val"], w, **params)
            val_curve15.append({"w_base": w, "val_f1": mv["f1"]})
            k = (mv["f1"], mv["precision"])
            if k > best_key:
                best_key, best_w15 = k, w
        best_wt, best_key = 0.0, (-1, -1)
        val_curve_t = []
        for w in W_BASE_GRID:
            mv = evaluate_turner(raw_val, bonus_val, val, pools["val"], w, **params)
            val_curve_t.append({"w_base": w, "val_f1": mv["f1"]})
            k = (mv["f1"], mv["precision"])
            if k > best_key:
                best_key, best_wt = k, w
        models[seed] = {"checkpoint": ck.name, "checkpoint_sha256": p28.sha256_file(ck),
                        "selected_params": params, "w_base_v15": best_w15, "w_base_val_curve": val_curve15,
                        "w_base_turner": best_wt, "turner_val_curve": val_curve_t}
        m_v15 = evaluate_gc(raw_test, bonus_test, te, pools["test"], best_w15, **params)
        m_turner = evaluate_turner(raw_test, bonus_test, te, pools["test"], best_wt, **params)
        for arm, m in (("FTv15", m_v15), ("FTturner", m_turner)):
            test_metrics[arm][seed] = {k: float(m[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in m["per_sequence"][k]] for k in METRICS}
            if arm == "FTturner":
                pred_rows += prediction_rows_turner("test", seed, arm, raw_test, te, pools["test"], params, m, best_wt)
            else:
                pred_rows += prediction_rows_gc("test", seed, arm, raw_test, te, pools["test"], params, m, best_w15)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    freeze = {
        "protocol": "P2.54", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS, "stack_par_sha256": stack_par_sha,
        "pool_signatures": {n: v9.pool_signature(pools[n]) for n in records},
        "checkpoints": {f"FT_seed{s}": models[s]["checkpoint_sha256"] for s in SEEDS},
        "calibration": {f"FT_seed{s}": models[s]["selected_params"] for s in SEEDS},
        "w_base_selected": {str(s): models[s]["w_base_v15"] for s in SEEDS},
        "w_base_turner_selected": {str(s): models[s]["w_base_turner"] for s in SEEDS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    d_t = [seedmean_f1["FTturner"][i] - seedmean_f1["FTv15"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d_v8 = [seedmean_f1["FTturner"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FTturner_FTv15": {"mean_delta": float(np.mean(d_t)), "ci95": p31.paired_ci(d_t, CI_SEEDS["delta_FTturner_FTv15"], draws)},
        "delta_FTturner_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_FTturner_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FTturner"][s]["f1"] > test_metrics["FTv15"][s]["f1"])
    v15_mean = agg["FTv15"]["f1"]["mean"]; turner_mean = agg["FTturner"]["f1"]["mean"]
    gates = {
        "FTturner_f1_ge_FTv15_plus_margin": bool(turner_mean >= v15_mean + MARGIN),
        "delta_FTturner_FTv15_ci_lower_gt_0": bool(paired["delta_FTturner_FTv15"]["ci95"][0] > 0),
        "FTturner_precision_ge_FTv15_minus_margin": bool(agg["FTturner"]["precision"]["mean"] >= agg["FTv15"]["precision"]["mean"] - PR_MARGIN),
        "FTturner_recall_ge_FTv15_minus_margin": bool(agg["FTturner"]["recall"]["mean"] >= agg["FTv15"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FTturner_over_FTv15_ge_2of3": bool(seed_wins >= 2),
        "FTv15_mean_within_v15_tol": bool(abs(v15_mean - V15_MEAN) <= V15_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.54; real Turner 2004 nearest-neighbor stacking free energies (ViennaRNA rna_turner2004.par # stack, stack_bonus=w_base*(-STACK[closing][inner]/100), w_base val-calibrated) vs GC-scaled stacking (v15 repro, w_base val-calibrated); reuse P2.43 top-4 ckpts; K10 fixed teacher pool; v14 temp/threshold per-seed; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT, "w_base_grid": W_BASE_GRID,
        "candidate_arm_prespecified": CANDIDATE, "top_layers": TOP_LAYERS, "stack_par_sha256": stack_par_sha,
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[nm]) for nm in records}},
        "models": {f"FT_seed{s}": models[s] for s in SEEDS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "v15_reference_mean": V15_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FTturner_over_FTv15": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE,
                 "stack_par_sha256": stack_par_sha})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_54_DONE {json.dumps({'pass': passed, 'FTturner_f1': turner_mean, 'FTv15_f1': v15_mean, 'delta_FTturner_FTv15': paired['delta_FTturner_FTv15']['mean_delta'], 'seed_wins': seed_wins, 'w_base_turner': [models[s]['w_base_turner'] for s in SEEDS]})}", flush=True)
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
    ctx["out"] = args.out or Path.cwd() / "p2_54_smoke_out"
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
        print("P2_54_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()