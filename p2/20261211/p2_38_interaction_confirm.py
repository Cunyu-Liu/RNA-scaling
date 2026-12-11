#!/usr/bin/env python3
from __future__ import annotations

"""P2.38 — 自洽×K20 交互前瞻性确认（机制性，非 SOTA）。

预注册 `prereg/P2_38_interaction_confirm.md`（已冻结）。复用 p2_36 管线/实现。
新训练种子 {2704,2705,2706}（独立于 P2.36）；4 臂 2×2（rounds{1,2}×K{10,20}）同协议。
候选臂先验指定 R2K20（仅次要描述性 vs v10，不参与 pass）。
主端点＝交互对比 Δ_interaction=(R2K20−R1K20)−(R2K10−R1K10) 逐序列配对 CI。
pass 三条：交互 CI 下界>0、≥2/3 种子交互>0、R1K10 新种子 mean∈[0.6017,0.6217]。
freeze 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑；CPU fallback 拒绝。
"""

import argparse
import json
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
import p2_31_crossfit_attribution as p31  # noqa: E402
import p2_36_solver_v11 as p36  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_38_interaction_confirm"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2704, 2705, 2706]
ARMS = ["R1K10", "R2K10", "R1K20", "R2K20"]
ARM_K = {"R1K10": 10, "R2K10": 10, "R1K20": 20, "R2K20": 20}
CANDIDATE = "R2K20"
METRICS = ("f1", "precision", "recall")
DRAWS = 2000
CI_SEEDS = {"delta_interaction": 3801, "delta_self10": 3802, "delta_self20": 3803,
            "delta_K20": 3804, "delta_cand_v10": 3805}
GRID_EXT = list(v9.TEMPERATURES_V2)
V10_MEAN = 0.6117
V10_TOL = 0.01
make_pools_k = p36.make_pools_k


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
    teacher = {k: {n: make_pools_k(v7_net, hidden[n], records[n], device, k) for n in records} for k in (10, 20)}
    models = {}
    for seed in SEEDS:
        for arm in ("R1K10", "R1K20"):
            alive()
            k = ARM_K[arm]
            net, info = v9.train_arm(hidden["train"], trn, teacher[k]["train"], hidden["val"], val,
                                     teacher[k]["val"], "pointwise", d, device, seed, f"{arm}_seed{seed}")
            ck = out / f"jointmlp_{arm}_seed{seed}.pt"
            torch.save(net.state_dict(), ck)
            raw_val, bonus_val = v9.arm_scores(net, hidden["val"], val, device)
            params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, val, teacher[k]["val"], GRID_EXT)
            models[(seed, arm)] = {"net": net, "k": k, "training": info, "checkpoint": ck.name,
                                   "checkpoint_sha256": p28.sha256_file(ck), "selected_params": params,
                                   "val_metrics": val_metrics, "boundary": boundary,
                                   "train_pool": teacher[k]["train"], "cal_pool": teacher[k]["val"],
                                   "test_pool": teacher[k]["test"], "pool_source": "teacher_v7"}
        for arm in ("R2K10", "R2K20"):
            alive()
            k = ARM_K[arm]
            r1 = models[(seed, "R1K10" if k == 10 else "R1K20")]["net"]
            ptr = make_pools_k(r1, hidden["train"], trn, device, k)
            pval = make_pools_k(r1, hidden["val"], val, device, k)
            net, info = v9.train_arm(hidden["train"], trn, ptr, hidden["val"], val, pval,
                                     "pointwise", d, device, seed, f"{arm}_seed{seed}")
            ck = out / f"jointmlp_{arm}_seed{seed}.pt"
            torch.save(net.state_dict(), ck)
            cal_pool = make_pools_k(net, hidden["val"], val, device, k)
            test_pool = make_pools_k(net, hidden["test"], te, device, k)
            raw_val, bonus_val = v9.arm_scores(net, hidden["val"], val, device)
            params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, val, cal_pool, GRID_EXT)
            models[(seed, arm)] = {"net": net, "k": k, "training": info, "checkpoint": ck.name,
                                   "checkpoint_sha256": p28.sha256_file(ck), "selected_params": params,
                                   "val_metrics": val_metrics, "boundary": boundary,
                                   "train_pool": ptr, "cal_pool": cal_pool, "test_pool": test_pool,
                                   "pool_source": "self_round2"}

    freeze = {
        "protocol": "P2.38", "seeds": SEEDS, "arms": ARMS, "arm_k": ARM_K, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE,
        "checkpoints": {f"{arm}_seed{s}": models[(s, arm)]["checkpoint_sha256"] for s in SEEDS for arm in ARMS},
        "calibration": {f"{arm}_seed{s}": models[(s, arm)]["selected_params"] for s in SEEDS for arm in ARMS},
        "pool_signatures": {
            "teacher": {str(k): {n: v9.pool_signature(teacher[k][n]) for n in records} for k in (10, 20)},
            "test": {f"{arm}_seed{s}": v9.pool_signature(models[(s, arm)]["test_pool"]) for s in SEEDS for arm in ARMS},
        },
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    alive()
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            net = models[(seed, arm)]["net"]
            params = models[(seed, arm)]["selected_params"]
            raw, _ = v9.arm_scores(net, hidden["test"], te, device)
            metrics = p26.evaluate(raw, bonus_test, te, models[(seed, arm)]["test_pool"], **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, models[(seed, arm)]["test_pool"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    agg = {arm: {k: p31.mean_sd([float(np.mean(per_seq[arm][s][k])) for s in SEEDS]) for k in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)

    def delta(a, b):
        return [seedmean_f1[a][i] - seedmean_f1[b][i] for i in range(n)]

    self10 = delta("R2K10", "R1K10")
    self20 = delta("R2K20", "R1K20")
    interaction = [self20[i] - self10[i] for i in range(n)]
    paired = {
        "delta_interaction": {"mean_delta": float(np.mean(interaction)), "ci95": p31.paired_ci(interaction, CI_SEEDS["delta_interaction"], draws)},
        "delta_self10": {"mean_delta": float(np.mean(self10)), "ci95": p31.paired_ci(self10, CI_SEEDS["delta_self10"], draws)},
        "delta_self20": {"mean_delta": float(np.mean(self20)), "ci95": p31.paired_ci(self20, CI_SEEDS["delta_self20"], draws)},
        "delta_K20": {"mean_delta": float(np.mean(delta("R1K20", "R1K10"))), "ci95": p31.paired_ci(delta("R1K20", "R1K10"), CI_SEEDS["delta_K20"], draws)},
        "delta_cand_v10": {"mean_delta": float(np.mean(delta(CANDIDATE, "R1K10"))), "ci95": p31.paired_ci(delta(CANDIDATE, "R1K10"), CI_SEEDS["delta_cand_v10"], draws)},
    }
    seed_interaction = {s: float((test_metrics["R2K20"][s]["f1"] - test_metrics["R1K20"][s]["f1"])
                                 - (test_metrics["R2K10"][s]["f1"] - test_metrics["R1K10"][s]["f1"])) for s in SEEDS}
    seed_wins = sum(1 for s in SEEDS if seed_interaction[s] > 0)
    r1_mean = agg["R1K10"]["f1"]["mean"]
    gates = {
        "interaction_ci_lower_gt_0": bool(paired["delta_interaction"]["ci95"][0] > 0),
        "seed_interaction_wins_ge_2of3": bool(seed_wins >= 2),
        "R1K10_mean_within_v10_tol": bool(abs(r1_mean - V10_MEAN) <= V10_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.38; prospective confirmation of self-consistency x K20 interaction; new seeds 2704-2706; fixed avg4/seed17 split/pool-BCE/extended-grid validation-only calibration; candidate R2K20 prespecified (descriptive only); freeze-before-test; test once per arm per seed; mechanistic NOT SOTA",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "arm_k": ARM_K, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE,
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("k", "pool_source", "training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "paired_bootstrap_test150": paired,
        "seed_interaction": {str(s): seed_interaction[s] for s in SEEDS},
        "seed_interaction_wins": seed_wins,
        "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
        "v10_reference_mean": V10_MEAN,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_38_DONE {json.dumps({'pass': passed, 'interaction': paired['delta_interaction']['mean_delta'], 'interaction_ci': paired['delta_interaction']['ci95'], 'seed_wins': seed_wins, 'R1K10_mean': r1_mean, 'cand_v10': paired['delta_cand_v10']['mean_delta']})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.38 requires cuda:0")
    guard = v9.census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    required = [p25.BPRNA, p25.V7_DIR / "jointmlp_best.pt", p26.OUT / "solver_v8_calibration.json",
                P28_OUT / "summary.json", P28_OUT / "provenance.json", P28_OUT / "predictions.jsonl",
                P28_OUT / "freeze_manifest.json", P28_OUT / "hidden_cache" / "manifest.json"]
    for path in required:
        if not path.exists():
            raise RuntimeError(f"required input missing: {path}")
    train_pool, test_pool = p25.load_records()
    trn, val, te = p28.build_split(train_pool, test_pool)
    if len(trn) != 900 or len(val) != 100 or len(te) != 150:
        raise RuntimeError(f"unexpected split sizes: {len(trn)}/{len(val)}/{len(te)}")
    records = {"train": trn, "val": val, "test": te}
    ckpt_path = p28.encoder_ckpt_path(p25.WEIGHTS)
    weight_sha = p28.sha256_file(ckpt_path)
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
        "data": {"path": str(p25.BPRNA), "sha256": p28.sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "sha256": weight_sha, "note": "cache reuse; encoder never loaded"},
        "hidden_cache": {"dir": str(P28_OUT / "hidden_cache"), "manifest_sha256": p28.sha256_file(P28_OUT / "hidden_cache" / "manifest.json"), "read_only": True},
        "frozen_inputs": {"v7_checkpoint_sha256": p28.sha256_file(p25.V7_DIR / "jointmlp_best.pt"),
                          "p28_summary_sha256": p28.sha256_file(P28_OUT / "summary.json")},
        "device": args.device, "torch_version": torch.__version__,
    }
    return {"out": args.out or OUT, "records": records, "hidden": hidden, "device": args.device,
            "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
            "v7_net": v7_net, "v8_reference": v8_ref, "prov_inputs": prov_inputs}


def setup_smoke(args):
    out = args.out or Path.cwd() / "p2_38_smoke_out"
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
                "splits": {nm: [p28.record_signature(r) for r in recs] for nm, recs in records.items()}}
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
        try:
            run_pipeline(ctx)
            raise AssertionError("rerun gate failed to refuse")
        except RuntimeError as exc:
            assert "already exists" in str(exc)
        print("P2_38_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()