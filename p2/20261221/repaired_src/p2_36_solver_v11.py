#!/usr/bin/env python3
from __future__ import annotations

"""P2.36 — 求解器 v11：池自洽迭代 × 候选池扩容（2×2 析因）。

预注册 `prereg/P2_36_solver_v11.md`（已冻结）。复用 p2_24/25/26/27v2/28/31/32。
固定 avg4 表征（P2.28 缓存只读）、seed17 900/100/test150 划分、pool-BCE pointwise
目标、种子 {2701,2702,2703}、扩展网格 validation-only 校准、非交叉 DP。
臂：R1K10（v10 精确复现，老师 top-10 池全程）/ R1K20（老师 top-20 池全程）/
R2K10（round-1=R1K10 冻结 net 自产 top-10 池重训，校准/test 池由最终 net 自产）/
R2K20（同 R2K10 但 K=20，round-1=R1K20）。
候选臂按 3 种子平均 validation F1 在 {R2K10,R1K20,R2K20} 中选择，写入 freeze。
全臂冻结后 test150 每臂每种子恰评一次；次要描述性口径（自产/老师池交叉）各评一次。
pass 六条见预注册 §4。fail-closed：summary 已存在拒绝重跑；cache/split/encoder
签名三方校验；CPU fallback 拒绝。--smoke 小合成 CPU 走完整管线 + R1K10 确定性
重训复现自检（≤1e-9）+ 重跑拒绝闸。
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

BASE = p25.BASE
OUT = BASE / "results" / "P2_36_solver_v11"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
P32_OUT = BASE / "results" / "P2_32_objective_attribution"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["R1K10", "R2K10", "R1K20", "R2K20"]
CAND_ARMS = ["R2K10", "R1K20", "R2K20"]
ARM_K = {"R1K10": 10, "R2K10": 10, "R1K20": 20, "R2K20": 20}
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
REPRO_TOL = 0.001
DRAWS = 2000
CI_SEEDS = {"delta_self10": 3601, "delta_K20": 3602, "delta_self20": 3603, "delta_cand": 3604}
GRID_EXT = list(v9.TEMPERATURES_V2)


def make_pools_k(net, hidden, recs, device, k):
    pools = []
    net.eval()
    with torch.no_grad():
        for h, rec in zip(hidden, recs):
            scores = p25.score_all(net, torch.tensor(h, device=device), rec["ids"], 0.5)
            pools.append(p25.candidate_pool(scores, k))
    return pools


def run_pipeline(ctx):
    out = ctx["out"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("summary.json already exists; test150 evaluated once already. Use a fresh output directory.")
    records, hidden, device = ctx["records"], ctx["hidden"], ctx["device"]
    draws, smoke, guard = ctx["draws"], ctx["smoke"], ctx.get("guard")
    v7_net, v8_ref = ctx["v7_net"], ctx["v8_reference"]
    p32_ref = ctx["p32_reference"]
    trn, val, te = records["train"], records["val"], records["test"]
    d = hidden["train"][0].shape[1]

    def alive():
        if guard is not None:
            guard.verify_cuda_alive()

    alive()
    teacher = {k: {n: make_pools_k(v7_net, hidden[n], records[n], device, k) for n in records} for k in (10, 20)}

    models = {}
    repro_nets = {}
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
            if smoke and arm == "R1K10":
                net2, _ = v9.train_arm(hidden["train"], trn, teacher[k]["train"], hidden["val"], val,
                                       teacher[k]["val"], "pointwise", d, device, seed, f"repro_seed{seed}")
                repro_nets[seed] = net2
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

    val_f1 = {arm: float(np.mean([models[(s, arm)]["val_metrics"]["f1"] for s in SEEDS])) for arm in CAND_ARMS}
    candidate = max(CAND_ARMS, key=lambda a: val_f1[a])

    freeze = {
        "protocol": "P2.36", "seeds": SEEDS, "arms": ARMS, "arm_k": ARM_K, "grid_ext": GRID_EXT,
        "candidate_arm": candidate, "candidate_val_f1": val_f1,
        "checkpoints": {f"{arm}_seed{s}": models[(s, arm)]["checkpoint_sha256"] for s in SEEDS for arm in ARMS},
        "calibration": {f"{arm}_seed{s}": models[(s, arm)]["selected_params"] for s in SEEDS for arm in ARMS},
        "pool_signatures": {
            "teacher": {str(k): {n: v9.pool_signature(teacher[k][n]) for n in records} for k in (10, 20)},
            "train": {f"{arm}_seed{s}": v9.pool_signature(models[(s, arm)]["train_pool"]) for s in SEEDS for arm in ARMS},
            "calibration": {f"{arm}_seed{s}": v9.pool_signature(models[(s, arm)]["cal_pool"]) for s in SEEDS for arm in ARMS},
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
    raw_test = {}
    for arm in ARMS:
        for seed in SEEDS:
            net = models[(seed, arm)]["net"]
            params = models[(seed, arm)]["selected_params"]
            raw, _ = v9.arm_scores(net, hidden["test"], te, device)
            raw_test[(seed, arm)] = raw
            metrics = p26.evaluate(raw, bonus_test, te, models[(seed, arm)]["test_pool"], **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, models[(seed, arm)]["test_pool"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    secondary = {}
    for seed in SEEDS:
        net = models[(seed, "R1K10")]["net"]
        params = models[(seed, "R1K10")]["selected_params"]
        self_pool = make_pools_k(net, hidden["test"], te, device, 10)
        m = p26.evaluate(raw_test[(seed, "R1K10")], bonus_test, te, self_pool, **params)
        secondary.setdefault("R1K10_selfpool", {})[str(seed)] = {
            **{k: float(m[k]) for k in METRICS}, "per_sequence_f1": [float(x) for x in m["per_sequence"]["f1"]]}
        for arm in ("R2K10", "R2K20"):
            k = ARM_K[arm]
            m = p26.evaluate(raw_test[(seed, arm)], bonus_test, te, teacher[k]["test"],
                             **models[(seed, arm)]["selected_params"])
            secondary.setdefault(f"{arm}_teacherpool", {})[str(seed)] = {
                **{k: float(m[k]) for k in METRICS}, "per_sequence_f1": [float(x) for x in m["per_sequence"]["f1"]]}
        if smoke:
            m = p26.evaluate(raw_test[(seed, "R1K10")], bonus_test, te, teacher[10]["test"],
                             **models[(seed, "R1K10")]["selected_params"])
            repro_raw, _ = v9.arm_scores(repro_nets[seed], hidden["test"], te, device)
            m2 = p26.evaluate(repro_raw, bonus_test, te, teacher[10]["test"],
                              **models[(seed, "R1K10")]["selected_params"])
            if abs(m["f1"] - m2["f1"]) > 1e-9:
                raise RuntimeError(f"smoke determinism repro failed seed{seed}: {m['f1']} vs {m2['f1']}")

    if smoke:
        p32_ref = {s: test_metrics["R1K10"][s]["f1"] for s in SEEDS}

    agg = {}
    for arm in ARMS:
        agg[arm] = {}
        for k in METRICS:
            seed_means = [float(np.mean(per_seq[arm][s][k])) for s in SEEDS]
            agg[arm][k] = p31.mean_sd(seed_means)
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)

    def delta(a, b):
        return [seedmean_f1[a][i] - seedmean_f1[b][i] for i in range(n)]

    paired = {
        "delta_self10": {"mean_delta": float(np.mean(delta("R2K10", "R1K10"))),
                         "ci95": p31.paired_ci(delta("R2K10", "R1K10"), CI_SEEDS["delta_self10"], draws)},
        "delta_K20": {"mean_delta": float(np.mean(delta("R1K20", "R1K10"))),
                      "ci95": p31.paired_ci(delta("R1K20", "R1K10"), CI_SEEDS["delta_K20"], draws)},
        "delta_self20": {"mean_delta": float(np.mean(delta("R2K20", "R1K20"))),
                         "ci95": p31.paired_ci(delta("R2K20", "R1K20"), CI_SEEDS["delta_self20"], draws)},
        "delta_cand": {"mean_delta": float(np.mean(delta(candidate, "R1K10"))),
                       "ci95": p31.paired_ci(delta(candidate, "R1K10"), CI_SEEDS["delta_cand"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics[candidate][s]["f1"] > test_metrics["R1K10"][s]["f1"])
    repro = {str(s): {"p32": p32_ref[s], "reproduced": test_metrics["R1K10"][s]["f1"],
                      "abs_diff": abs(test_metrics["R1K10"][s]["f1"] - p32_ref[s])} for s in SEEDS}
    cand_f1 = agg[candidate]["f1"]["mean"]
    base_f1 = agg["R1K10"]["f1"]["mean"]
    gates = {
        "repro_R1K10_all_seeds": all(repro[str(s)]["abs_diff"] <= REPRO_TOL for s in SEEDS),
        "cand_f1_ge_R1K10_plus_margin": bool(cand_f1 >= base_f1 + MARGIN),
        "delta_cand_ci_lower_gt_0": bool(paired["delta_cand"]["ci95"][0] > 0),
        "cand_precision_ge_R1K10_minus_margin": bool(agg[candidate]["precision"]["mean"] >= agg["R1K10"]["precision"]["mean"] - PR_MARGIN),
        "cand_recall_ge_R1K10_minus_margin": bool(agg[candidate]["recall"]["mean"] >= agg["R1K10"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_cand_ge_2of3": bool(seed_wins >= 2),
    }
    passed = all(gates.values())

    pool_info = {}
    for arm in ARMS:
        pool_info[arm] = {
            "k": ARM_K[arm], "pool_source": models[(SEEDS[0], arm)]["pool_source"],
            "train_recall": v9.pool_recall(trn, models[(SEEDS[0], arm)]["train_pool"]),
            "test_recall": v9.pool_recall(te, models[(SEEDS[0], arm)]["test_pool"]),
            "test_no_true": v9.no_true_counts(te, models[(SEEDS[0], arm)]["test_pool"]),
        }
    summary = {
        "protocol": "P2.36; pool self-consistency x K expansion 2x2; fixed avg4/seed17 split/seeds/pool-BCE/extended-grid validation-only calibration; candidate selected by mean val F1; freeze-before-test; test once per arm per seed; deployment-pool primary protocol",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "arm_k": ARM_K, "grid_ext": GRID_EXT,
        "candidate_arm": candidate, "candidate_val_f1": val_f1,
        "pools": pool_info,
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("k", "pool_source", "training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "secondary_descriptive": secondary,
        "p32_reference": {"source": "P2.32 P arm per-seed test150 F1 (smoke: deterministic retrain)" if not smoke else "smoke deterministic retrain",
                          "per_seed": {str(s): p32_ref[s] for s in SEEDS}, "repro": repro},
        "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
        "paired_bootstrap_test150": paired,
        "seed_wins_cand_over_R1K10": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm": candidate})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_36_DONE {json.dumps({'pass': passed, 'candidate': candidate, 'cand_f1': cand_f1, 'R1K10_f1': base_f1, 'delta_cand': paired['delta_cand']['mean_delta'], 'seed_wins': seed_wins, 'repro_ok': gates['repro_R1K10_all_seeds']})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.36 requires cuda:0")
    guard = v9.census_mod.GPUGuard(args.device)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    required = [p25.BPRNA, p25.V7_DIR / "jointmlp_best.pt", p26.OUT / "solver_v8_calibration.json",
                P28_OUT / "summary.json", P28_OUT / "provenance.json", P28_OUT / "predictions.jsonl",
                P28_OUT / "freeze_manifest.json", P28_OUT / "hidden_cache" / "manifest.json",
                P32_OUT / "summary.json"]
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
    p32_summary = json.loads((P32_OUT / "summary.json").read_text())
    p32_ref = {s: float(p32_summary["per_seed_test150"]["poolaware"][str(s)]["f1"]) for s in SEEDS}
    prov_inputs = {
        "data": {"path": str(p25.BPRNA), "sha256": p28.sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "sha256": weight_sha, "note": "cache reuse; encoder never loaded"},
        "hidden_cache": {"dir": str(P28_OUT / "hidden_cache"), "manifest_sha256": p28.sha256_file(P28_OUT / "hidden_cache" / "manifest.json"), "read_only": True},
        "frozen_inputs": {"v7_checkpoint_sha256": p28.sha256_file(p25.V7_DIR / "jointmlp_best.pt"),
                          "p28_summary_sha256": p28.sha256_file(P28_OUT / "summary.json"),
                          "p32_summary_sha256": p28.sha256_file(P32_OUT / "summary.json")},
        "device": args.device, "torch_version": torch.__version__,
    }
    return {"out": args.out or OUT, "records": records, "hidden": hidden, "device": args.device,
            "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
            "v7_net": v7_net, "v8_reference": v8_ref, "p32_reference": p32_ref, "prov_inputs": prov_inputs}


def setup_smoke(args):
    out = args.out or Path.cwd() / "p2_36_smoke_out"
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
            "v7_net": v7_net, "v8_reference": v8_ref, "p32_reference": None, "prov_inputs": prov_inputs}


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
        assert summary["gates"]["repro_R1K10_all_seeds"]
        try:
            run_pipeline(ctx)
            raise AssertionError("rerun gate failed to refuse")
        except RuntimeError as exc:
            assert "already exists" in str(exc)
        print("P2_36_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()