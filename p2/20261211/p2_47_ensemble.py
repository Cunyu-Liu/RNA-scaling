#!/usr/bin/env python3
from __future__ import annotations

"""P2.47 — v14 多种子读出集成推理（刷分杠杆⑥，v15 候选）。

预注册 `prereg/P2_47_ensemble.md`（已冻结）。平均 P2.43 三个 v14 微调模型原始分数→校准+DP。
复用 p43 基础设施（encoder/hidden/v7 老师/v8 参考）+ P2.43 已训 ckpt（纯推理，无重训）。
K10 固定老师池；扩展网格 validation-only 校准；非交叉 DP；freeze 后 test 一次。
对照 v14 单种子均值（P2.43 per-seq seedmean）。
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
OUT = BASE / "results" / "P2_47_ensemble"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
P43_OUT = BASE / "results" / "P2_43_top_finetune"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_ens_v14": 4701, "delta_ens_v8": 4702}
GRID_EXT = list(v9.TEMPERATURES_V2)
TOP_LAYERS = [24, 25, 26, 27]
V14_MEAN = 0.6413
V14_TOL = 0.01
V14_BEST = 0.6572


def load_model(enc, head, ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device)
    for li in TOP_LAYERS:
        enc.blocks[li].load_state_dict(ck["top"][li])
    head.load_state_dict(ck["head"])
    enc.eval(); head.eval()


def ensemble_raw(enc, head, ckpts, recs, device):
    raws = []
    for ck in ckpts:
        load_model(enc, head, ck, device)
        raw, _ = p43.arm_scores_ft(enc, head, recs, device)
        raws.append(raw)
    return [np.mean([raws[m][i] for m in range(len(ckpts))], axis=0) for i in range(len(recs))]


def v14_seedmean_perseq():
    rows = [json.loads(l) for l in (P43_OUT / "predictions.jsonl").read_text().splitlines() if l.strip()]
    ft = [r for r in rows if r["arm"] == "FT"]
    by = {s: {} for s in SEEDS}
    for r in ft:
        by[r["seed"]][r["index"]] = r["f1"]
    n = len(by[SEEDS[0]])
    return [float(np.mean([by[s][i] for s in SEEDS])) for i in range(n)]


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
    ckpts = ctx["ckpts"]
    head = p25.JointMLP(d).to(device)

    alive()
    raw_val = ensemble_raw(enc, head, ckpts, val, device)
    bonus_val = [p26.bonus_matrix(rec["ids"]) for rec in val]
    params, vm, _, bnd = p31.calibrate_grid(list(raw_val), bonus_val, val, pools["val"], GRID_EXT)

    freeze = {
        "protocol": "P2.47", "seeds": SEEDS, "grid_ext": GRID_EXT, "top_layers": TOP_LAYERS,
        "member_checkpoints": {ck.name: p28.sha256_file(ck) for ck in ckpts},
        "pool_signatures": {n: v9.pool_signature(pools[n]) for n in records},
        "calibration": params,
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    alive()
    raw_test = ensemble_raw(enc, head, ckpts, te, device)
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    metrics = p26.evaluate(list(raw_test), bonus_test, te, pools["test"], **params)
    ens_perseq = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
    ens_agg = {k: float(metrics[k]) for k in METRICS}
    pred_rows = v9.prediction_rows("test", 0, "ENS", list(raw_test), te, pools["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    v14seq = ctx["v14_seedmean"]
    v8seq = v8_ref["per_sequence"]["f1"]
    n = len(te)
    d_v14 = [ens_perseq["f1"][i] - v14seq[i] for i in range(n)]
    d_v8 = [ens_perseq["f1"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_ens_v14": {"mean_delta": float(np.mean(d_v14)), "ci95": p31.paired_ci(d_v14, CI_SEEDS["delta_ens_v14"], draws)},
        "delta_ens_v8": {"mean_delta": float(np.mean(d_v8)), "ci95": p31.paired_ci(d_v8, CI_SEEDS["delta_ens_v8"], draws)},
    }
    v14_mean = float(np.mean(v14seq))
    gates = {
        "ens_f1_ge_v14_plus_margin": bool(ens_agg["f1"] >= v14_mean + MARGIN),
        "delta_ens_v14_ci_lower_gt_0": bool(paired["delta_ens_v14"]["ci95"][0] > 0),
        "ens_precision_ge_v14_minus_margin": bool(ens_agg["precision"] >= ctx["v14_precision"] - PR_MARGIN),
        "ens_recall_ge_v14_minus_margin": bool(ens_agg["recall"] >= ctx["v14_recall"] - PR_MARGIN),
        "ens_f1_ge_v14_best_minus_tol": bool(ens_agg["f1"] >= V14_BEST - 0.005),
        "v14_mean_within_tol": bool(abs(v14_mean - V14_MEAN) <= V14_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.47; ensemble of 3 v14 finetune readouts (logit-mean) + K10 pool + extended-grid validation-only calibration; freeze-before-test; test once",
        "smoke": smoke, "seeds": SEEDS, "grid_ext": GRID_EXT, "top_layers": TOP_LAYERS,
        "member_checkpoints": [ck.name for ck in ckpts],
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[nm]) for nm in records}},
        "selected_params": params, "val_metrics": vm, "boundary": bnd,
        "ensemble_test150": ens_agg,
        "ensemble_per_sequence": ens_perseq,
        "v14_reference": {"mean": v14_mean, "precision": ctx["v14_precision"], "recall": ctx["v14_recall"], "best_single": V14_BEST},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "paired_bootstrap_test150": paired,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_47_DONE {json.dumps({'pass': passed, 'ens_f1': ens_agg['f1'], 'v14_mean': v14_mean, 'delta_ens_v14': paired['delta_ens_v14']['mean_delta']})}", flush=True)
    return summary


def setup_real(args):
    ctx = p43.setup_real(args)
    ctx["out"] = args.out or OUT
    ckpts = [P43_OUT / f"finetune_FT_seed{s}.pt" for s in SEEDS]
    for ck in ckpts:
        if not ck.exists():
            raise RuntimeError(f"missing v14 member checkpoint: {ck}")
    ctx["ckpts"] = ckpts
    p43_summary = json.loads((P43_OUT / "summary.json").read_text())
    ctx["v14_seedmean"] = v14_seedmean_perseq()
    ctx["v14_precision"] = p43_summary["aggregate_test150"]["FT"]["precision"]["mean"]
    ctx["v14_recall"] = p43_summary["aggregate_test150"]["FT"]["recall"]["mean"]
    return ctx


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_47_smoke_out"
    if ctx["out"].resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    # synthetic member ckpts: save current top+head as 3 members
    enc = ctx["encoder"]; head = p25.JointMLP(ctx["hidden"]["train"][0].shape[1]).to(ctx["device"])
    ckpts = []
    for s in SEEDS:
        ck = ctx["out"] / f"finetune_FT_seed{s}.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in p43.TOP_LAYERS}}, ck)
        ckpts.append(ck)
    ctx["ckpts"] = ckpts
    n = len(ctx["records"]["test"])
    ctx["v14_seedmean"] = [0.5] * n
    ctx["v14_precision"] = 0.5; ctx["v14_recall"] = 0.5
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
        assert "ensemble_test150" in summary
        rows = [json.loads(line) for line in (ctx["out"] / "predictions.jsonl").read_text().splitlines()]
        assert len(rows) == len(ctx["records"]["test"])
        try:
            run_pipeline(ctx)
            raise AssertionError("rerun gate failed to refuse")
        except RuntimeError as exc:
            assert "already exists" in str(exc)
        print("P2_47_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()