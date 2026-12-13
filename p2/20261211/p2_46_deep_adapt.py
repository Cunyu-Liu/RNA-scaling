#!/usr/bin/env python3
from __future__ import annotations

"""P2.46 — 更深读出层适应（top-8 L20-27 vs top-4 L24-27，刷分杠杆⑤，v16 候选）。

预注册 `prereg/P2_46_deep_adapt.md`（已冻结，待 P2.45 裁决后部署）。
FT4=v14 复现（top-4 L24-27 + K10 + avg4_top）；FT8=top-8 L20-27 + K10 + avg8_top。
复用 p2_43 训练/打分函数，按臂切换 p43.TOP_LAYERS（表征均值层 + 可训层）。种子{2701,2702,2703}。
编码器状态管理：保存 base_top（L20-27），每臂训练前 reset + set_trainable；test 按 ckpt 恢复。
扩展网格 validation-only 校准，非交叉 DP，freeze 后 test 一次。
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
OUT = BASE / "results" / "P2_46_deep_adapt"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["FT4", "FT8"]
ARM_LAYERS = {"FT4": [24, 25, 26, 27], "FT8": [20, 21, 22, 23, 24, 25, 26, 27]}
ALL_LAYERS = [20, 21, 22, 23, 24, 25, 26, 27]
K = 10
CANDIDATE = "FT8"
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_FT8_FT4": 4601, "delta_FT8_v8": 4602}
GRID_EXT = list(v9.TEMPERATURES_V2)
V14_MEAN = 0.6413
V14_TOL = 0.01


def set_trainable(enc, layers):
    for p in enc.parameters():
        p.requires_grad = False
    for li in layers:
        for p in enc.blocks[li].parameters():
            p.requires_grad = True


def reset_top(enc, base_top, layers):
    for li in layers:
        enc.blocks[li].load_state_dict(base_top[li])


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
    pools = {"train": p36.make_pools_k(v7_net, hidden["train"], trn, device, K),
             "val": p36.make_pools_k(v7_net, hidden["val"], val, device, K),
             "test": p36.make_pools_k(v7_net, hidden["test"], te, device, K)}

    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            alive()
            layers = ARM_LAYERS[arm]
            p43.TOP_LAYERS = list(layers)
            reset_top(enc, base_top, ALL_LAYERS)
            set_trainable(enc, layers)
            torch.manual_seed(seed)
            head = p25.JointMLP(d).to(device)
            info = p43.train_ft(enc, head, trn, pools["train"], val, pools["val"], device, seed, f"{arm}_seed{seed}")
            info["top_layers"] = list(layers)
            ck = out / f"finetune_{arm}_seed{seed}.pt"
            torch.save({"head": head.state_dict(), "top": {li: enc.blocks[li].state_dict() for li in layers}}, ck)
            top_state = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in layers}
            head_state = {kk: vv.detach().clone() for kk, vv in head.state_dict().items()}
            raw_val, bonus_val = p43.arm_scores_ft(enc, head, val, device)
            params, vm, _, bnd = p31.calibrate_grid(raw_val, bonus_val, val, pools["val"], GRID_EXT)
            models[(seed, arm)] = {"training": info, "checkpoint": ck.name, "checkpoint_sha256": p28.sha256_file(ck),
                                   "selected_params": params, "val_metrics": vm, "boundary": bnd,
                                   "top_state": top_state, "head_state": head_state, "layers": list(layers)}

    freeze = {
        "protocol": "P2.46", "seeds": SEEDS, "arms": ARMS, "arm_layers": ARM_LAYERS, "k": K, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE,
        "pool_signatures": {n: v9.pool_signature(pools[n]) for n in records},
        "checkpoints": {f"{arm}_seed{s}": models[(s, arm)]["checkpoint_sha256"] for s in SEEDS for arm in ARMS},
        "calibration": {f"{arm}_seed{s}": models[(s, arm)]["selected_params"] for s in SEEDS for arm in ARMS},
    }
    (out / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = p28.sha256_file(out / "freeze_manifest.json")

    alive()
    bonus_test = [p26.bonus_matrix(rec["ids"]) for rec in te]
    per_seq = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    test_metrics = {arm: {s: {} for s in SEEDS} for arm in ARMS}
    pred_rows = []
    head = p25.JointMLP(d).to(device)
    for seed in SEEDS:
        for arm in ARMS:
            layers = ARM_LAYERS[arm]
            p43.TOP_LAYERS = list(layers)
            reset_top(enc, models[(seed, arm)]["top_state"], layers)
            head.load_state_dict(models[(seed, arm)]["head_state"])
            enc.eval(); head.eval()
            raw, _ = p43.arm_scores_ft(enc, head, te, device)
            params = models[(seed, arm)]["selected_params"]
            metrics = p26.evaluate(raw, bonus_test, te, pools["test"], **params)
            test_metrics[arm][seed] = {kk: float(metrics[kk]) for kk in METRICS}
            per_seq[arm][seed] = {kk: [float(x) for x in metrics["per_sequence"][kk]] for kk in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    agg = {arm: {kk: p31.mean_sd([float(np.mean(per_seq[arm][s][kk])) for s in SEEDS]) for kk in METRICS} for arm in ARMS}
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    n = len(te)
    d84 = [seedmean_f1["FT8"][i] - seedmean_f1["FT4"][i] for i in range(n)]
    v8seq = v8_ref["per_sequence"]["f1"]
    d8v8 = [seedmean_f1["FT8"][i] - v8seq[i] for i in range(n)]
    paired = {
        "delta_FT8_FT4": {"mean_delta": float(np.mean(d84)), "ci95": p31.paired_ci(d84, CI_SEEDS["delta_FT8_FT4"], draws)},
        "delta_FT8_v8": {"mean_delta": float(np.mean(d8v8)), "ci95": p31.paired_ci(d8v8, CI_SEEDS["delta_FT8_v8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics["FT8"][s]["f1"] > test_metrics["FT4"][s]["f1"])
    ft4_mean = agg["FT4"]["f1"]["mean"]; ft8_mean = agg["FT8"]["f1"]["mean"]
    gates = {
        "FT8_f1_ge_FT4_plus_margin": bool(ft8_mean >= ft4_mean + MARGIN),
        "delta_FT8_FT4_ci_lower_gt_0": bool(paired["delta_FT8_FT4"]["ci95"][0] > 0),
        "FT8_precision_ge_FT4_minus_margin": bool(agg["FT8"]["precision"]["mean"] >= agg["FT4"]["precision"]["mean"] - PR_MARGIN),
        "FT8_recall_ge_FT4_minus_margin": bool(agg["FT8"]["recall"]["mean"] >= agg["FT4"]["recall"]["mean"] - PR_MARGIN),
        "seed_wins_FT8_over_FT4_ge_2of3": bool(seed_wins >= 2),
        "FT4_mean_within_v14_tol": bool(abs(ft4_mean - V14_MEAN) <= V14_TOL),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.46; top-8 (L20-27) vs top-4 (L24-27) readout finetune + K10 pool; seeds 2701-2703; fixed teacher pool on frozen avg4; extended-grid validation-only calibration; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "arm_layers": ARM_LAYERS, "k": K, "grid_ext": GRID_EXT,
        "candidate_arm_prespecified": CANDIDATE,
        "pools": {"recall": {nm: v9.pool_recall(records[nm], pools[nm]) for nm in records},
                  "no_true_in_pool": {nm: v9.no_true_counts(records[nm], pools[nm]) for nm in records}},
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary", "layers")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {kk: v8_ref[kk] for kk in ("source", "f1", "precision", "recall")},
        "v14_reference_mean": V14_MEAN,
        "paired_bootstrap_test150": paired,
        "seed_wins_FT8_over_FT4": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed, "candidate_arm_prespecified": CANDIDATE})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_46_DONE {json.dumps({'pass': passed, 'FT8_f1': ft8_mean, 'FT4_f1': ft4_mean, 'delta_FT8_FT4': paired['delta_FT8_FT4']['mean_delta'], 'seed_wins': seed_wins})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.46 requires cuda:0")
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
    enc, _ = p43.load_frozen_encoder(args.device)
    base_top = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in ALL_LAYERS}
    prov_inputs = {
        "data": {"path": str(p25.BPRNA), "sha256": p28.sha256_file(p25.BPRNA)},
        "encoder": {"name": "RNA-Sc-650M_s17", "sha256": weight_sha, "note": "top-4/top-8 finetune; bottom frozen"},
        "hidden_cache": {"dir": str(P28_OUT / "hidden_cache"), "manifest_sha256": p28.sha256_file(P28_OUT / "hidden_cache" / "manifest.json"), "read_only": True},
        "frozen_inputs": {"v7_checkpoint_sha256": p28.sha256_file(p25.V7_DIR / "jointmlp_best.pt"),
                          "p28_summary_sha256": p28.sha256_file(P28_OUT / "summary.json")},
        "device": args.device, "torch_version": torch.__version__,
    }
    return {"out": args.out or OUT, "records": records, "hidden": hidden, "device": args.device,
            "draws": args.bootstrap_draws, "guard": guard, "smoke": False,
            "v7_net": v7_net, "v8_reference": v8_ref, "encoder": enc, "base_top": base_top, "prov_inputs": prov_inputs}


def setup_smoke(args):
    ctx = p43.setup_smoke(args)
    ctx["out"] = args.out or Path.cwd() / "p2_46_smoke_out"
    if ctx["out"].resolve() == OUT.resolve():
        raise RuntimeError("smoke refuses to write the real output directory")
    enc = ctx["encoder"]
    # synthetic TinyEnc has 4 blocks; map FT4->top2 [2,3], FT8->all4 [0,1,2,3]
    global ARM_LAYERS, ALL_LAYERS
    ARM_LAYERS = {"FT4": [2, 3], "FT8": [0, 1, 2, 3]}
    ALL_LAYERS = [0, 1, 2, 3]
    ctx["base_top"] = {li: {kk: vv.detach().clone() for kk, vv in enc.blocks[li].state_dict().items()} for li in ALL_LAYERS}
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
        print("P2_46_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()