#!/usr/bin/env python3
from __future__ import annotations

"""P2.29 — forward-COV 条件重打分（攻 v10 剩余 oracle gap）。

冻结 v10 pool-aware JointMLP（P2.32 P 臂 seed2701）+ avg4 表征 + seed17 900/100/test150
+ top-10 in-sample 池。两臂：
  A = v10 raw + 静态互补 bonus（bonus_matrix，v8 校准参数）；
  B = v10 raw + forward-COV bonus（前向计算配对相容性，validation-only 拟合混合权重 λ 与校准）。
COV bonus[i,j]：遮蔽位置 i，读位置 j 取 base_i 互补碱基的前向概率（配对相容性信号，
probe-free，复用 RNAScAdapter）。仅对候选池对计算前向（开销控制），池外沿用静态 bonus。
冻结后 test150 每臂恰评一次；Δ_B−A 逐序列配对 sequence-bootstrap 95% CI。描述性，无通用 SOTA 门。
fail-closed：summary 已存在拒绝重跑；CPU fallback 拒绝；--smoke 3 序列 CPU 走管线。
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
import run_p2_3_cov as cov  # noqa: E402
from rna_sc.probe import load_encoder  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_29_cov_rerank"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
P32_OUT = BASE / "results" / "P2_32_objective_attribution"
DEV = "cuda:0"
SEED = 2701
METRICS = ("f1", "precision", "recall")
DRAWS = 2000
GRID_EXT = list(v9.TEMPERATURES_V2)
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
COMP = p25.COMP


def cov_bonus_matrix(adapter, ids, pool):
    """Forward pairing compatibility: mask i, read P(complement(base_i)) at j, for pool pairs."""
    n = len(ids)
    out = np.zeros((n, n), dtype=np.float32)
    pairs = sorted({(min(i, j), max(i, j)) for i, j in pool if abs(i - j) >= 4})
    if not pairs:
        return out
    rows, read_pos, want, kept = [], [], [], []
    for i, j in pairs:
        bi = ids[i]
        comps = COMP.get(bi, set())
        if not comps:
            continue
        row = list(ids)
        row[i] = adapter.mask
        rows.append(row)
        read_pos.append(j)
        want.append(sorted(comps))
        kept.append((i, j))
    if not rows:
        return out
    BS = 8
    for s in range(0, len(rows), BS):
        probs = adapter.run_model_batch(rows[s:s + BS], read_pos[s:s + BS])  # (b,4)
        for (i, j), w, p in zip(kept[s:s + BS], want[s:s + BS], probs):
            out[i, j] = float(sum(p[b] for b in w))
    return out


def run(ctx):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary exists; refusing rerun")
    records, hidden, device = ctx["records"], ctx["hidden"], ctx["device"]
    adapter, v7_net, v8_ref = ctx["adapter"], ctx["v7_net"], ctx["v8_reference"]
    trn, val, te = records["train"], records["val"], records["test"]
    pools_val = v9.make_pools(v7_net, hidden["val"], val, device)
    pools_test = v9.make_pools(v7_net, hidden["test"], te, device)
    raw_val, _ = v9.arm_scores(ctx["net"], hidden["val"], val, device)
    raw_test, _ = v9.arm_scores(ctx["net"], hidden["test"], te, device)
    static_val = [p26.bonus_matrix(r["ids"]) for r in val]
    static_test = [p26.bonus_matrix(r["ids"]) for r in te]
    cov_val = [cov_bonus_matrix(adapter, r["ids"], pools_val[k]) for k, r in enumerate(val)]
    cov_test = [cov_bonus_matrix(adapter, r["ids"], pools_test[k]) for k, r in enumerate(te)]

    def blend(static, covmat, lam):
        return [(1 - lam) * s + lam * c for s, c in zip(static, covmat)]

    # validation-only: select lambda + calibration for arm B; arm A uses frozen v8 params
    best = None
    for lam in LAMBDAS:
        bonus_v = blend(static_val, cov_val, lam)
        params, vm, curve, boundary = p31.calibrate_grid(raw_val, bonus_v, val, pools_val, GRID_EXT)
        if best is None or vm["f1"] > best["val_f1"]:
            best = {"lambda": lam, "params": params, "val_f1": vm["f1"], "boundary": boundary}
    lam = best["lambda"]
    bonus_test_B = blend(static_test, cov_test, lam)
    bonus_test_A = static_test
    # Fair baseline: arm A = static bonus (lambda=0) with the SAME validation-only
    # extended-grid calibration as B, so A/B differ only in the COV contribution.
    # (v8 frozen params were calibrated for v7 raw scores, not v10 raw; using them
    # on v10 raw mis-calibrates A and confounds the COV contrast.)
    paramsA = p31.calibrate_grid(raw_val, static_val, val, pools_val, GRID_EXT)[0]
    paramsB = best["params"]
    freeze = {"protocol": "P2.29", "seed": SEED, "lambda": lam, "lambdas": LAMBDAS,
              "paramsA": paramsA, "paramsB": paramsB, "val_f1_B": best["val_f1"],
              "v8_reference_f1": v8_ref["f1"]}
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    mA = p26.evaluate(raw_test, bonus_test_A, te, pools_test, **paramsA)
    mB = p26.evaluate(raw_test, bonus_test_B, te, pools_test, **paramsB)
    perA = {k: [float(x) for x in mA["per_sequence"][k]] for k in METRICS}
    perB = {k: [float(x) for x in mB["per_sequence"][k]] for k in METRICS}
    delta = [perB["f1"][i] - perA["f1"][i] for i in range(len(te))]
    paired = {"mean_delta": float(np.mean(delta)), "ci95": p31.paired_ci(delta, 2901, DRAWS)}
    summary = {"protocol": "P2.29; forward-COV conditional rerank vs static bonus; frozen v10 pool-aware/avg4/seed17; validation-only lambda+calibration; freeze-before-test; test once per arm; descriptive (no general SOTA)",
               "lambda_selected": lam, "test150": {"A_static": {k: float(mA[k]) for k in METRICS},
                                                   "B_cov": {k: float(mB[k]) for k in METRICS}},
               "paired_B_minus_A": paired, "v8_reference": {k: v8_ref[k] for k in ("source", "f1")},
               "per_sequence": {"A": perA, "B": perB}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "provenance.json").write_text(json.dumps({**ctx["prov_inputs"], "freeze_sha256": p28.sha256_file(out / "freeze_manifest.json")}, indent=1))
    print("P2_29_DONE", json.dumps({"A": summary["test150"]["A_static"]["f1"], "B": summary["test150"]["B_cov"]["f1"], "delta": paired["mean_delta"], "ci": paired["ci95"], "lambda": lam}), flush=True)


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("requires cuda:0")
    guard = v9.census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    records = {"train": trn, "val": val, "test": te}
    ckpt_path = p28.encoder_ckpt_path(p25.WEIGHTS)
    weight_sha = p28.sha256_file(ckpt_path)
    expected_layers = [9, 14, 18, 27]
    hidden, _ = v9.load_p28_hidden(P28_OUT / "hidden_cache", records, expected_layers, weight_sha, "RNA-Sc-650M_s17")
    if args.smoke:
        records = {k: v[:3] for k, v in records.items()}
        hidden = {k: v[:3] for k, v in hidden.items()}
    d = hidden["train"][0].shape[1]
    net = p25.JointMLP(d).to(args.device)
    net.load_state_dict(torch.load(P32_OUT / f"jointmlp_poolaware_seed{SEED}.pt", map_location=args.device))
    net.eval()
    v7_net = p25.JointMLP(d).to(args.device)
    v7_net.load_state_dict(torch.load(p25.V7_DIR / "jointmlp_best.pt", map_location=args.device))
    v7_net.eval()
    model, ck = load_encoder(str(p25.WEIGHTS))
    model = model.to(args.device).half().eval()
    adapter = cov.RNAScAdapter(model, args.device)
    v8_ref = v9.load_v8_reference(te)
    paramsA = json.loads((p26.OUT / "solver_v8_calibration.json").read_text())["selected_params"]
    prov = {"encoder_sha256": weight_sha, "v10_checkpoint": f"jointmlp_poolaware_seed{SEED}.pt",
            "device": args.device, "torch": torch.__version__, "smoke": args.smoke}
    return {"out": Path(args.out) if args.out else OUT, "records": records, "hidden": hidden, "device": args.device,
            "net": net, "v7_net": v7_net, "adapter": adapter, "v8_reference": v8_ref,
            "paramsA": paramsA, "prov_inputs": prov}


def main():
    global DRAWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=DEV)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bootstrap-draws", type=int, default=DRAWS)
    args = ap.parse_args()
    DRAWS = args.bootstrap_draws
    run(setup_real(args))


if __name__ == "__main__":
    main()