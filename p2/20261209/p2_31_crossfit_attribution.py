#!/usr/bin/env python3
from __future__ import annotations

"""P2.31 — cross-fit pointwise 求解器独立确认与 2×2 机制归因（v10 候选）。

预注册 `prereg/P2_31_crossfit_attribution.md`（已冻结）。复用 p2_24/25/26/27v2/28
实现，不另写 DP/打分/校准。2×2 析因：train 池 {in-sample, cross-fit} × 温度网格
{original=p26.TEMPERATURES, extended=v9.TEMPERATURES_V2}。温度网格仅作用于
validation-only 校准，不改学生权重；故 in-sample 两臂共享权重、cross-fit 两臂共享权重。

臂：A insample_orig / B insample_ext / C crossfit_orig / D crossfit_ext(=v9 pointwise)。
新训练仅 in-sample 学生 ×3 种子 {2701,2702,2703}；cross-fit 学生复用 P2.27 v2 冻结
jointmlp_pointwise_seed*.pt；D 的 test150 直接复用 v9 冻结 predictions（不重评）。
A/B/C 全部训练+校准冻结写入 freeze_manifest.json 后 test150 每臂每种子恰评一次。

主端点：cross-fit 主效应 Δ_pool=mean(C,D)-mean(A,B)、grid 主效应 Δ_grid=mean(B,D)-mean(A,C)、
SOTA 确认 Δ_Dv8=D-v8，均逐序列配对 sequence-bootstrap 95% CI（2000 draws）。
pass 五条见预注册 §4。fail-closed：summary 已存在拒绝重跑；cache/split/freeze 签名
不匹配拒绝；encoder sha256 三方校验；CPU fallback 拒绝。

--smoke 在临时目录用 p28.make_synthetic 小合成数据（CPU）走完整同一管线并自检
fail-closed 闸；不写真实输出目录。纯分析/训练，不改 PPT/论文/图。
"""

import argparse
import hashlib
import json
import math
import random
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

BASE = p25.BASE
OUT = BASE / "results" / "P2_31_crossfit_attribution"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
V9_OUT = BASE / "results" / "P2_27_solver_v9_v2"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
K_POOL = 10
N_FOLDS = 3
GRID_ORIG = list(p26.TEMPERATURES)
GRID_EXT = list(v9.TEMPERATURES_V2)
ARMS = ["insample_orig", "insample_ext", "crossfit_orig", "crossfit_ext"]
ARM_POOL = {"insample_orig": "insample", "insample_ext": "insample",
            "crossfit_orig": "crossfit", "crossfit_ext": "crossfit"}
ARM_GRID = {"insample_orig": GRID_ORIG, "insample_ext": GRID_EXT,
            "crossfit_orig": GRID_ORIG, "crossfit_ext": GRID_EXT}
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_pool": 3101, "delta_grid": 3102, "delta_Dv8": 3103, "interaction": 3104}
V8_ARM = "v8_calibrated_frozen"
V9_POINTWISE = "pointwise_pool"


def sha256_file(path: Path) -> str:
    return p28.sha256_file(path)


def calibrate_grid(raw_val, bonus_val, val, pool_val, grid):
    """v9.calibrate with the temperature grid switched (validation-only)."""
    saved = v9.TEMPERATURES_V2
    v9.TEMPERATURES_V2 = list(grid)
    try:
        return v9.calibrate(raw_val, bonus_val, val, pool_val)
    finally:
        v9.TEMPERATURES_V2 = saved


def mean_sd(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "per_seed": [float(v) for v in values]}


def paired_ci(per_seq_delta, seed, draws):
    return v9.paired_bootstrap_ci(per_seq_delta, seed, draws)


def build_crossfit_pools(hidden_tr, trn, d, device, out, smoke):
    """3-fold cross-fitted train pools (v9 recipe). Real run reads frozen v9 pools."""
    if not smoke:
        doc = json.loads((V9_OUT / "candidate_pools.json").read_text())
        pools = [{tuple(p) for p in pool} for pool in doc["pools"]["train"]]
        if len(pools) != len(trn):
            raise RuntimeError("v9 cross-fit train pool count mismatch")
        if doc.get("fold_of_train") != [i % N_FOLDS for i in range(len(trn))]:
            raise RuntimeError("v9 cross-fit fold rule mismatch")
        return pools, {"source": "P2_27_v2 frozen candidate_pools.json",
                       "sha256": sha256_file(V9_OUT / "candidate_pools.json")}
    fold_of = [i % N_FOLDS for i in range(len(trn))]
    pools = [None] * len(trn)
    for k in range(N_FOLDS):
        fit = [i for i in range(len(trn)) if fold_of[i] != k]
        held = [i for i in range(len(trn)) if fold_of[i] == k]
        teacher, _ = v9.train_teacher([hidden_tr[i] for i in fit], [trn[i] for i in fit],
                                      d, device, v9.TEACHER_BASE_SEED + k, f"smoke_fold{k}")
        hp = v9.make_pools(teacher, [hidden_tr[i] for i in held], [trn[i] for i in held], device)
        for i, pool in zip(held, hp):
            pools[i] = pool
        del teacher
    if any(p is None for p in pools):
        raise RuntimeError("smoke cross-fit pools incomplete")
    return pools, {"source": "smoke synthetic cross-fit"}


def load_crossfit_students(d, device, out, smoke, hidden_tr, trn, pools_cf, hidden_val, val, pools_val):
    nets = {}
    infos = {}
    for seed in SEEDS:
        if not smoke:
            ckpt = V9_OUT / f"jointmlp_pointwise_seed{seed}.pt"
            if not ckpt.exists():
                raise RuntimeError(f"v9 frozen cross-fit student missing: {ckpt}")
            net = p25.JointMLP(d).to(device)
            net.load_state_dict(torch.load(ckpt, map_location=device))
            net.eval()
            nets[seed] = net
            infos[seed] = {"source": "P2_27_v2 frozen", "checkpoint_sha256": sha256_file(ckpt)}
        else:
            net, training = v9.train_arm(hidden_tr, trn, pools_cf, hidden_val, val, pools_val,
                                         "pointwise", d, device, seed, f"smoke_crossfit_seed{seed}")
            nets[seed] = net
            infos[seed] = {"source": "smoke synthetic", "training": training}
    return nets, infos


def run_pipeline(ctx):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json already exists; test150 evaluated once already. Use a fresh output directory.")
    records, hidden, device = ctx["records"], ctx["hidden"], ctx["device"]
    draws, smoke, guard = ctx["draws"], ctx["smoke"], ctx.get("guard")
    v7_net, v8_ref = ctx["v7_net"], ctx["v8_reference"]
    trn, val, te = records["train"], records["val"], records["test"]
    d = hidden["train"][0].shape[1]

    def alive():
        if guard is not None:
            guard.verify_cuda_alive()

    alive()
    pools_insample = v9.make_pools(v7_net, hidden["train"], trn, device)
    pools_cf, cf_prov = build_crossfit_pools(hidden["train"], trn, d, device, out, smoke)
    pools_val = v9.make_pools(v7_net, hidden["val"], val, device)
    pools_test = v9.make_pools(v7_net, hidden["test"], te, device)
    pools_by_type = {"insample": pools_insample, "crossfit": pools_cf}
    recalls = {t: v9.pool_recall(trn, p) for t, p in pools_by_type.items()}
    skips = {t: v9.no_true_counts(trn, p) for t, p in pools_by_type.items()}

    alive()
    insample_nets, insample_info = {}, {}
    for seed in SEEDS:
        net, training = v9.train_arm(hidden["train"], trn, pools_insample, hidden["val"], val, pools_val,
                                     "pointwise", d, device, seed, f"insample_seed{seed}")
        ckpt = out / f"jointmlp_insample_seed{seed}.pt"
        torch.save(net.state_dict(), ckpt)
        insample_nets[seed] = net
        insample_info[seed] = {"training": training, "checkpoint": ckpt.name, "checkpoint_sha256": sha256_file(ckpt)}
    crossfit_nets, crossfit_info = load_crossfit_students(d, device, out, smoke, hidden["train"], trn,
                                                          pools_cf, hidden["val"], val, pools_val)
    nets_by_type = {"insample": insample_nets, "crossfit": crossfit_nets}

    # validation-only calibration per (pool type, seed, grid)
    calib = {}
    raw_val_by_type = {}
    for ptype, nets in nets_by_type.items():
        for seed in SEEDS:
            alive()
            raw_val, bonus_val = v9.arm_scores(nets[seed], hidden["val"], val, device)
            raw_val_by_type[(ptype, seed)] = raw_val
            for grid_name, grid in (("orig", GRID_ORIG), ("ext", GRID_EXT)):
                params, val_metrics, curve, boundary = calibrate_grid(raw_val, bonus_val, val, pools_val, grid)
                calib[(ptype, seed, grid_name)] = {"params": params, "val_metrics": val_metrics,
                                                   "coordinate_descent": curve, "boundary": boundary}

    # freeze manifest before any test evaluation
    freeze = {
        "protocol": "P2.31",
        "seeds": SEEDS,
        "arms": ARMS,
        "grid_orig": GRID_ORIG,
        "grid_ext": GRID_EXT,
        "pool_signatures": {t: v9.pool_signature(p) for t, p in pools_by_type.items()},
        "val_pool_signature": v9.pool_signature(pools_val),
        "test_pool_signature": v9.pool_signature(pools_test),
        "calibration": {f"{ptype}_seed{seed}_{g}": calib[(ptype, seed, g)]["params"]
                        for ptype in nets_by_type for seed in SEEDS for g in ("orig", "ext")},
        "insample_checkpoints": {str(s): insample_info[s]["checkpoint_sha256"] for s in SEEDS},
        "crossfit_checkpoints": {str(s): crossfit_info[s].get("checkpoint_sha256") for s in SEEDS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = sha256_file(out / "freeze_manifest.json")

    # test150: A/B/C evaluated once; D reused from v9 frozen predictions (real) or computed (smoke)
    alive()
    raw_test_by_type, bonus_test = {}, []
    for ptype, nets in nets_by_type.items():
        for seed in SEEDS:
            raw, bonus = v9.arm_scores(nets[seed], hidden["test"], te, device)
            raw_test_by_type[(ptype, seed)] = raw
            if ptype == "insample" and seed == SEEDS[0]:
                bonus_test = bonus
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for arm in ARMS:
        ptype, grid_name = ARM_POOL[arm], ("orig" if arm.endswith("orig") else "ext")
        for seed in SEEDS:
            params = calib[(ptype, seed, grid_name)]["params"]
            if arm == "crossfit_ext":
                continue  # D handled separately: real=reuse v9 frozen, smoke=compute below
            raw = raw_test_by_type[(ptype, seed)]
            metrics = p26.evaluate(raw, bonus_test, te, pools_test, **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools_test, params, metrics)

    # D (crossfit_ext) reuse from v9 frozen predictions
    d_source = {}
    if not smoke:
        v9_rows = [json.loads(line) for line in (V9_OUT / "predictions.jsonl").read_text().splitlines()]
        v9_sum = json.loads((V9_OUT / "solver_v9_listwise_v2.json").read_text())
        for seed in SEEDS:
            rows = [r for r in v9_rows if r["split"] == "test" and r["arm"] == V9_POINTWISE and int(r["seed"]) == seed]
            rows.sort(key=lambda r: r["index"])
            if len(rows) != len(te):
                raise RuntimeError(f"v9 D prediction count mismatch seed {seed}")
            for idx, (row, rec) in enumerate(zip(rows, te)):
                if row["index"] != idx or row["ids"] != rec["ids"]:
                    raise RuntimeError(f"v9 D ids mismatch seed {seed} idx {idx}")
            for k in METRICS:
                per_seq["crossfit_ext"][seed][k] = [float(r[k]) for r in rows]
                test_metrics["crossfit_ext"][seed][k] = float(np.mean([float(r[k]) for r in rows]))
            stored = v9_sum["per_seed"][str(seed)][V9_POINTWISE]["test150"]["f1"]
            if abs(test_metrics["crossfit_ext"][seed]["f1"] - stored) > 1e-9:
                raise RuntimeError(f"v9 D mean F1 mismatch seed {seed}")
            pred_rows += [{"split": "test", "seed": seed, "arm": "crossfit_ext", "index": r["index"],
                           "n": r["n"], "ids": r["ids"], "true": r["true"], "pred": r["pred"],
                           "candidate": r["candidate"], "candidate_raw_scores": r["candidate_raw_scores"],
                           "f1": r["f1"], "precision": r["precision"], "recall": r["recall"],
                           "source": "P2_27_v2_frozen_reuse"} for r in rows]
        d_source = {"source": "P2_27_v2 predictions.jsonl (pointwise_pool)", "sha256": sha256_file(V9_OUT / "predictions.jsonl")}
    else:
        for seed in SEEDS:
            params = calib[("crossfit", seed, "ext")]["params"]
            raw = raw_test_by_type[("crossfit", seed)]
            metrics = p26.evaluate(raw, bonus_test, te, pools_test, **params)
            test_metrics["crossfit_ext"][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq["crossfit_ext"][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, "crossfit_ext", raw, te, pools_test, params, metrics)
        d_source = {"source": "smoke synthetic"}

    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    # aggregate across seeds (seed-mean per sequence, then mean/sd of per-seed means)
    agg = {}
    for arm in ARMS:
        agg[arm] = {}
        for k in METRICS:
            seed_means = [float(np.mean(per_seq[arm][s][k])) for s in SEEDS]
            agg[arm][k] = mean_sd(seed_means)
    # seed-mean per-sequence F1 for paired deltas
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    v8_f1_seq = v8_ref["per_sequence"]["f1"]

    def delta(a, b):
        return [seedmean_f1[a][i] - seedmean_f1[b][i] for i in range(len(te))]

    pool_delta = [0.5 * (seedmean_f1["crossfit_orig"][i] + seedmean_f1["crossfit_ext"][i])
                  - 0.5 * (seedmean_f1["insample_orig"][i] + seedmean_f1["insample_ext"][i]) for i in range(len(te))]
    grid_delta = [0.5 * (seedmean_f1["insample_ext"][i] + seedmean_f1["crossfit_ext"][i])
                  - 0.5 * (seedmean_f1["insample_orig"][i] + seedmean_f1["crossfit_orig"][i]) for i in range(len(te))]
    interaction = [(seedmean_f1["crossfit_ext"][i] - seedmean_f1["crossfit_orig"][i])
                   - (seedmean_f1["insample_ext"][i] - seedmean_f1["insample_orig"][i]) for i in range(len(te))]
    dv8 = [seedmean_f1["crossfit_ext"][i] - v8_f1_seq[i] for i in range(len(te))]
    paired = {
        "delta_pool": {"mean_delta": float(np.mean(pool_delta)), "ci95": paired_ci(pool_delta, CI_SEEDS["delta_pool"], draws)},
        "delta_grid": {"mean_delta": float(np.mean(grid_delta)), "ci95": paired_ci(grid_delta, CI_SEEDS["delta_grid"], draws)},
        "delta_Dv8": {"mean_delta": float(np.mean(dv8)), "ci95": paired_ci(dv8, CI_SEEDS["delta_Dv8"], draws)},
        "interaction": {"mean_delta": float(np.mean(interaction)), "ci95": paired_ci(interaction, CI_SEEDS["interaction"], draws)},
    }
    seed_wins_D_over_B = sum(1 for s in SEEDS if test_metrics["crossfit_ext"][s]["f1"] > test_metrics["insample_ext"][s]["f1"])
    D_f1 = agg["crossfit_ext"]["f1"]["mean"]
    gates = {
        "D_f1_ge_v8_plus_margin": bool(D_f1 >= v8_ref["f1"] + MARGIN),
        "delta_Dv8_ci_lower_gt_0": bool(paired["delta_Dv8"]["ci95"][0] > 0),
        "delta_pool_ci_lower_gt_0": bool(paired["delta_pool"]["ci95"][0] > 0),
        "D_precision_ge_v8_minus_margin": bool(agg["crossfit_ext"]["precision"]["mean"] >= v8_ref["precision"] - PR_MARGIN),
        "D_recall_ge_v8_minus_margin": bool(agg["crossfit_ext"]["recall"]["mean"] >= v8_ref["recall"] - PR_MARGIN),
        "seed_wins_D_over_B_ge_2of3": bool(seed_wins_D_over_B >= 2),
    }
    passed = all(gates.values())

    summary = {
        "protocol": "P2.31; 2x2 factorial pool{insample,crossfit} x grid{orig,ext}; pointwise BCE; validation-only calibration; freeze-before-test; test once for A/B/C; D reused from v9 frozen",
        "smoke": smoke,
        "seeds": SEEDS,
        "arms": ARMS,
        "grid_orig": GRID_ORIG,
        "grid_ext": GRID_EXT,
        "pools": {"recall_train": recalls, "no_true_in_pool_train": skips, "crossfit_provenance": cf_prov},
        "insample_students": insample_info,
        "crossfit_students": crossfit_info,
        "calibration": {f"{p}_seed{s}_{g}": calib[(p, s, g)] for p in nets_by_type for s in SEEDS for g in ("orig", "ext")},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
        "D_source": d_source,
        "paired_bootstrap_test150": paired,
        "seed_wins_D_over_B": seed_wins_D_over_B,
        "gates": gates,
        "pass": passed,
        "freeze_manifest_sha256": freeze_sha,
        "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "D_source": d_source,
                 "crossfit_pool_provenance": cf_prov, "pass": passed})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_31_DONE {json.dumps({'pass': passed, 'D_f1': D_f1, 'v8_f1': v8_ref['f1'], 'delta_pool': paired['delta_pool']['mean_delta'], 'delta_grid': paired['delta_grid']['mean_delta'], 'seed_wins_D_over_B': seed_wins_D_over_B})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.31 requires cuda:0; other devices forbidden")
    guard = v9.census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    required = [p25.BPRNA, p25.V7_DIR / "jointmlp_best.pt", p26.OUT / "solver_v8_calibration.json",
                P28_OUT / "summary.json", P28_OUT / "provenance.json", P28_OUT / "predictions.jsonl",
                P28_OUT / "freeze_manifest.json", P28_OUT / "hidden_cache" / "manifest.json",
                V9_OUT / "candidate_pools.json", V9_OUT / "predictions.jsonl", V9_OUT / "solver_v9_listwise_v2.json"]
    for seed in SEEDS:
        required.append(V9_OUT / f"jointmlp_pointwise_seed{seed}.pt")
    for path in required:
        if not path.exists():
            raise RuntimeError(f"required input missing: {path}")
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"unexpected split sizes: {len(trn)}/{len(val)}/{len(te)}")
    records = {"train": trn, "val": val, "test": te}
    ckpt_path = p28.encoder_ckpt_path(p25.WEIGHTS)
    weight_sha = sha256_file(ckpt_path)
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
    prov_inputs = {
        "data": {"path": str(p25.BPRNA), "sha256": sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "sha256": weight_sha, "note": "cache reuse; encoder never loaded"},
        "hidden_cache": {"dir": str(P28_OUT / "hidden_cache"), "manifest_sha256": sha256_file(P28_OUT / "hidden_cache" / "manifest.json"), "read_only": True},
        "frozen_inputs": {"v7_checkpoint_sha256": sha256_file(p25.V7_DIR / "jointmlp_best.pt"),
                          "p28_summary_sha256": sha256_file(P28_OUT / "summary.json"),
                          "v9_summary_sha256": sha256_file(V9_OUT / "solver_v9_listwise_v2.json")},
        "device": args.device, "torch_version": torch.__version__,
    }
    return {"out": args.out or OUT, "records": records, "hidden": hidden, "device": args.device,
            "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
            "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs}


def setup_smoke(args):
    out = args.out or Path.cwd() / "p2_31_smoke_out"
    if out.resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    device, d = "cpu", 16
    rng = random.Random(p28.SPLIT_SEED)
    np_rng = np.random.default_rng(p28.SPLIT_SEED)
    train_pool, hmap_tr = p28.make_synthetic(40, d, rng, np_rng)
    test_pool, hmap_te = p28.make_synthetic(8, d, rng, np_rng)
    hmap = {**hmap_tr, **hmap_te}
    trn, val, te = p28.build_split(train_pool, test_pool, n_total=30, n_val=6, n_test=6)
    records = {"train": trn, "val": val, "test": te}
    expected_layers = [2, 4, 6, 7]
    weight_sha, model_name = "synthetic-smoke", "synthetic-smoke-encoder"
    cache = out / "p28_synthetic_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": "P2.28", "model": model_name, "encoder_weight_sha256": weight_sha,
                "maxnt": p25.MAXNT, "layers": {"avg4": expected_layers, "l15": [7]},
                "splits": {n: [p28.record_signature(r) for r in recs] for n, recs in records.items()}}
    for name, recs in records.items():
        for idx, rec in enumerate(recs):
            path = cache / f"avg4_{name}_{idx:04d}.npy"
            if not path.exists():
                np.save(path, hmap[p28.record_signature(rec)])
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
    hidden, _ = v9.load_p28_hidden(cache, records, expected_layers, weight_sha, model_name)
    torch.manual_seed(p28.INIT_SEED)
    v7_net = p25.JointMLP(d).to(device)
    v7_net.eval()
    pools_te = v9.make_pools(v7_net, hidden["test"], te, device)
    raw_te, bonus_te = v9.arm_scores(v7_net, hidden["test"], te, device)
    v8_params = {"temperature": 1.0, "length_thresholds": [0.5] * 3, "distance_offsets": [0.0] * 3}
    v8_metrics = p26.evaluate(raw_te, bonus_te, te, pools_te, **v8_params)
    v8_ref = {"source": "synthetic-smoke frozen v8", "f1": v8_metrics["f1"], "precision": v8_metrics["precision"],
              "recall": v8_metrics["recall"], "per_sequence": v8_metrics["per_sequence"], "p2_26_registered_f1": None}
    prov_inputs = {"data": {"source": "synthetic-smoke"}, "encoder": {"name": model_name, "sha256": weight_sha},
                   "device": device, "torch_version": torch.__version__}
    return {"out": out, "records": records, "hidden": hidden, "device": device,
            "draws": min(args.bootstrap_draws, 200), "guard": None, "smoke": True,
            "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs}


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
        assert len(summary["arms"]) == 4
        for arm in ARMS:
            assert len(summary["per_seed_test150"][arm]) == len(SEEDS)
        rows = [json.loads(line) for line in (ctx["out"] / "predictions.jsonl").read_text().splitlines()]
        assert len(rows) == len(ARMS) * len(SEEDS) * len(ctx["records"]["test"])
        # fail-closed: rerun must refuse
        try:
            run_pipeline(ctx)
            raise AssertionError("rerun gate failed to refuse")
        except RuntimeError as exc:
            assert "already exists" in str(exc)
        print("P2_31_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()