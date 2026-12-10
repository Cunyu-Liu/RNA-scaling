#!/usr/bin/env python3
from __future__ import annotations

"""P2.34 — v10 表征敏感性（多层 avg4 vs 单层 L15/L27），固定 pool-aware 目标。

描述性敏感性臂（非 SOTA 判决）。背景更正：v7(p2_24) 与 P2.28 avg4 的层集公式相同
（[L//3, L//2, 2L//3, L-1] = [9,14,18,27]），故"avg4 vs v7 指定层"实为同一表征，
该差异空泛；真正的表征问题是**多层集成 vs 单层**。本臂固定 pool-aware 目标、seed17
900/100/test150 划分、in-sample 池（full v7 老师）、种子 {2701,2702,2703}、扩展网格
validation-only 校准，只变表征层集：avg4=[9,14,18,27]、l15=[15]、l27=[27]。
每臂冻结后 test150 每臂每种子恰评一次；报告各臂 mean±SD 与相对 avg4 的逐序列配对
sequence-bootstrap 95% CI。fail-closed：summary 已存在拒绝重跑；split/encoder 签名
校验；CPU fallback 拒绝。--smoke 小合成 CPU 走完整管线。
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
from rna_sc.probe import load_encoder  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_34_repr_sensitivity"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
REPS = {"avg4": [9, 14, 18, 27], "l15": [15], "l27": [27]}
ARMS = list(REPS)
REF = "avg4"
METRICS = ("f1", "precision", "recall")
DRAWS = 2000
GRID_EXT = list(v9.TEMPERATURES_V2)


def run(ctx):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json exists; test150 already evaluated once. Use a fresh output dir.")
    records, hidden_by_rep, device = ctx["records"], ctx["hidden"], ctx["device"]
    guard, v7_net, v8_ref = ctx["guard"], ctx["v7_net"], ctx["v8_reference"]
    trn, val, te = records["train"], records["val"], records["test"]

    def alive():
        if guard is not None:
            guard.verify_cuda_alive()

    alive()
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    models, pools_by_rep, test_metrics, per_seq = {}, {}, {a: {s: {} for s in SEEDS} for a in ARMS}, {a: {s: {} for s in SEEDS} for a in ARMS}
    pred_rows = []
    for arm in ARMS:
        hidden = hidden_by_rep[arm]
        d = hidden["train"][0].shape[1]
        pools = {"train": v9.make_pools(v7_net, hidden["train"], trn, device),
                 "val": v9.make_pools(v7_net, hidden["val"], val, device),
                 "test": v9.make_pools(v7_net, hidden["test"], te, device)}
        pools_by_rep[arm] = pools
        for seed in SEEDS:
            alive()
            net, info = v9.train_arm(hidden["train"], trn, pools["train"], hidden["val"], val, pools["val"],
                                     "pointwise", d, device, seed, f"{arm}_seed{seed}")
            ck = out / f"jointmlp_{arm}_seed{seed}.pt"
            torch.save(net.state_dict(), ck)
            raw_val, bonus_val = v9.arm_scores(net, hidden["val"], val, device)
            params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, val, pools["val"], GRID_EXT)
            models[(arm, seed)] = {"net": net, "training": info, "checkpoint_sha256": p28.sha256_file(ck),
                                   "selected_params": params, "val_metrics": val_metrics, "boundary": boundary}
    freeze = {"protocol": "P2.34", "seeds": SEEDS, "arms": ARMS, "reps": REPS, "objective": "pool-aware pointwise",
              "grid_ext": GRID_EXT,
              "pool_signatures": {a: {n: v9.pool_signature(pools_by_rep[a][n]) for n in records} for a in ARMS},
              "calibration": {f"{a}_seed{s}": models[(a, s)]["selected_params"] for a in ARMS for s in SEEDS},
              "checkpoints": {f"{a}_seed{s}": models[(a, s)]["checkpoint_sha256"] for a in ARMS for s in SEEDS}}
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")
    alive()
    for arm in ARMS:
        hidden = hidden_by_rep[arm]
        pools = pools_by_rep[arm]
        for seed in SEEDS:
            net = models[(arm, seed)]["net"]
            params = models[(arm, seed)]["selected_params"]
            raw, _ = v9.arm_scores(net, hidden["test"], te, device)
            metrics = p26.evaluate(raw, bonus_test, te, pools["test"], **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)
    agg = {a: {k: p31.mean_sd([float(np.mean(per_seq[a][s][k])) for s in SEEDS]) for k in METRICS} for a in ARMS}
    seedmean_f1 = {a: [float(np.mean([per_seq[a][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for a in ARMS}
    n = len(te)
    paired = {}
    for arm in ARMS:
        if arm == REF:
            continue
        delta = [seedmean_f1[arm][i] - seedmean_f1[REF][i] for i in range(n)]
        paired[f"{arm}_minus_{REF}"] = {"mean_delta": float(np.mean(delta)),
                                        "ci95": p31.paired_ci(delta, 3400 + ARMS.index(arm), DRAWS)}
    summary = {"protocol": "P2.34; representation sensitivity avg4 vs single-layer; fixed pool-aware objective/seed17 split/in-sample pool/seeds; validation-only extended-grid calibration; freeze-before-test; test once per arm per seed; descriptive (no SOTA gate)",
               "note": "v7(p2_24) and P2.28 avg4 use identical layer formula [9,14,18,27]; the meaningful representation contrast is multi-layer vs single-layer.",
               "seeds": SEEDS, "arms": ARMS, "reps": REPS, "reference_arm": REF,
               "aggregate_test150": agg,
               "per_seed_test150": {a: {str(s): test_metrics[a][s] for s in SEEDS} for a in ARMS},
               "paired_vs_avg4": paired,
               "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
               "models": {f"{a}_seed{s}": {kk: models[(a, s)][kk] for kk in ("training", "checkpoint_sha256", "selected_params", "val_metrics", "boundary")} for a in ARMS for s in SEEDS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print("P2_34_DONE", json.dumps({a: agg[a]["f1"]["mean"] for a in ARMS}), flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.34 requires cuda:0")
    guard = v9.census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    for path in [p25.BPRNA, p25.WEIGHTS, p25.V7_DIR / "jointmlp_best.pt", P28_OUT / "provenance.json", P28_OUT / "predictions.jsonl"]:
        if not path.exists():
            raise RuntimeError(f"required input missing: {path}")
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if (len(trn), len(val), len(te)) != (900, 100, 150):
        raise RuntimeError("unexpected split sizes")
    records = {"train": trn, "val": val, "test": te}
    ckpt_path = p28.encoder_ckpt_path(p25.WEIGHTS)
    weight_sha = p28.sha256_file(ckpt_path)
    p28_prov = json.loads((P28_OUT / "provenance.json").read_text())
    if p28_prov["encoder"]["sha256"] != weight_sha:
        raise RuntimeError("encoder hash mismatch vs P2.28")
    if p28_prov["representation"]["layers"]["avg4"] != REPS["avg4"]:
        raise RuntimeError("avg4 layer set mismatch vs P2.28")
    for name, recs in records.items():
        if p28_prov["split"]["signatures"][name]["sha256"] != p28.split_signature(recs):
            raise RuntimeError(f"split signature mismatch for {name}")
    model, checkpoint = load_encoder(str(p25.WEIGHTS))
    model = model.to(args.device).half().eval()
    hidden = p28.load_or_extract_hidden(
        args.out or OUT, records, REPS, weight_sha, "RNA-Sc-650M_s17",
        lambda rep, rec: p25.collect_hidden(model, [rec], REPS[rep], args.device)[0])
    del model
    torch.cuda.empty_cache()
    d = hidden["avg4"]["train"][0].shape[1]
    v7_net = p25.JointMLP(d).to(args.device)
    v7_net.load_state_dict(torch.load(p25.V7_DIR / "jointmlp_best.pt", map_location=args.device))
    v7_net.eval()
    v8_ref = v9.load_v8_reference(te)
    prov_inputs = {"data": {"path": str(p25.BPRNA), "sha256": p28.sha256_file(p25.BPRNA)},
                   "encoder": {"name": "RNA-Sc-650M_s17", "sha256": weight_sha},
                   "reps": REPS, "device": args.device, "torch_version": torch.__version__,
                   "frozen_inputs": {"v7_checkpoint_sha256": p28.sha256_file(p25.V7_DIR / "jointmlp_best.pt"),
                                     "p28_provenance_sha256": p28.sha256_file(P28_OUT / "provenance.json")}}
    return {"out": args.out or OUT, "records": records, "hidden": hidden, "device": args.device,
            "guard": guard, "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs}


def main():
    global DRAWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=DEV)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap-draws", type=int, default=DRAWS)
    args = ap.parse_args()
    DRAWS = args.bootstrap_draws
    run(setup_real(args))


if __name__ == "__main__":
    main()