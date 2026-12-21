#!/usr/bin/env python3
from __future__ import annotations

"""P2.32 — 求解器训练目标归因（mined-neg vs pool-aware，v10 候选确认）。

预注册 `prereg/P2_32_objective_attribution.md`（已冻结）。复用 p2_24/25/26/27v2/28/31。
固定 avg4 表征、seed17 900/100/test150 划分、in-sample 池（full v7 老师）、种子
{2701,2702,2703}、扩展网格 validation-only 校准；只变训练目标：
  M mined-neg：真配对+3 挖掘硬负例（p24.mine_negs）pair-BCE（v7 目标）；
  P pool-aware：full v7 老师 top-10 候选池逐配对真值标签 pool-BCE（v9.sequence_loss pointwise）。
两臂同配方（JointMLP 2d+9→512→128→1，AdamW lr1e-3/wd0.01，MAX_EPOCHS=60/patience=6/
IMPROVE_EPS=1e-5，val 早停），同种子初始权重逐位相同、epoch shuffle 严格配对
（mining 用独立 rng，不扰动 shuffle）。两臂冻结后 test150 每臂每种子恰评一次。

主端点：Δ_obj=P−M、Δ_Pv8=P−v8 逐序列配对 sequence-bootstrap 95% CI（2000 draws）。
pass 五条见预注册 §4。fail-closed：summary 已存在拒绝重跑；cache/split/freeze 签名
不匹配拒绝；encoder sha256 三方校验；CPU fallback 拒绝。--smoke 小合成 CPU 走完整管线。
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402
import p2_26_solver_v8_calibration as p26  # noqa: E402
import p2_28_solver_benchmark as p28  # noqa: E402
import p2_27_solver_v9_listwise_v2 as v9  # noqa: E402
import p2_31_crossfit_attribution as p31  # noqa: E402

BASE = p25.BASE
OUT = BASE / "results" / "P2_32_objective_attribution"
P28_OUT = BASE / "results" / "P2_28_solver_benchmark"
DEV = "cuda:0"
SEEDS = [2701, 2702, 2703]
ARMS = ["minedneg", "poolaware"]
MINEDNEG, POOLAWARE = ARMS
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
DRAWS = 2000
CI_SEEDS = {"delta_obj": 3201, "delta_Pv8": 3202}
MAX_EPOCHS = 60
PATIENCE = 6
IMPROVE_EPS = 1e-5
LR = 1e-3
WD = 0.01
GRID_EXT = list(v9.TEMPERATURES_V2)


def train_minedneg(hidden_tr, recs_tr, hidden_val, recs_val, d, device, seed, tag):
    """v7-style objective: BCE on true pairs + 3 mined hard negatives; v9 early-stop recipe."""
    torch.manual_seed(seed)
    net = p25.JointMLP(d).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    rng_shuffle = random.Random(seed)
    rng_mine = random.Random(seed + 10000)
    curve = []
    best_loss = float("inf")
    best_epoch = -1
    best_state = None

    def seq_loss(h, rec):
        pos = rec["pairs"]
        if not pos:
            return None
        negs = v9.p24.mine_negs(rec, rng_mine, 3)
        feats = p25.pair_features(h, rec["ids"], pos + negs)
        labels = torch.cat([torch.ones(len(pos)), torch.zeros(len(negs))]).to(device)
        logits = net(feats).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite minedneg logits {tag}")
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite minedneg loss {tag}")
        return loss

    skipped_train = sum(1 for r in recs_tr if not r["pairs"])
    skipped_val = sum(1 for r in recs_val if not r["pairs"])
    for epoch in range(MAX_EPOCHS):
        order = list(range(len(recs_tr)))
        rng_shuffle.shuffle(order)
        net.train()
        total = 0.0
        count = 0
        for si in order:
            loss = seq_loss(torch.tensor(hidden_tr[si], device=device), recs_tr[si])
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        net.eval()
        vtotal = 0.0
        vcount = 0
        with torch.no_grad():
            for h, rec in zip(hidden_val, recs_val):
                loss = seq_loss(torch.tensor(h, device=device), rec)
                if loss is None:
                    continue
                vtotal += float(loss)
                vcount += 1
        train_loss = total / max(1, count)
        val_loss = vtotal / max(1, vcount)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite epoch loss {tag} ep{epoch}")
        if count != len(recs_tr) - skipped_train or vcount != len(recs_val) - skipped_val:
            raise RuntimeError(f"skip-count inconsistency {tag} ep{epoch}")
        curve.append({"epoch": epoch, "train": train_loss, "val": val_loss})
        print(f"p2_32 {tag} ep{epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - IMPROVE_EPS:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"no valid checkpoint {tag}")
    net.load_state_dict(best_state)
    net.eval()
    return net, {"objective": "minedneg", "init_seed": seed, "best_epoch": best_epoch,
                 "best_val_loss": best_loss, "skipped_no_true": {"train": skipped_train, "val": skipped_val},
                 "curve": curve}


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
    pools_train = v9.make_pools(v7_net, hidden["train"], trn, device)
    pools_val = v9.make_pools(v7_net, hidden["val"], val, device)
    pools_test = v9.make_pools(v7_net, hidden["test"], te, device)
    pools = {"train": pools_train, "val": pools_val, "test": pools_test}
    recalls = {n: v9.pool_recall(recs, pools[n]) for n, recs in records.items()}
    skips = {n: v9.no_true_counts(recs, pools[n]) for n, recs in records.items()}

    models = {}
    for seed in SEEDS:
        alive()
        netM, infoM = train_minedneg(hidden["train"], trn, hidden["val"], val, d, device, seed, f"minedneg_seed{seed}")
        ckM = out / f"jointmlp_minedneg_seed{seed}.pt"
        torch.save(netM.state_dict(), ckM)
        alive()
        netP, infoP = v9.train_arm(hidden["train"], trn, pools["train"], hidden["val"], val, pools["val"],
                                   "pointwise", d, device, seed, f"poolaware_seed{seed}")
        ckP = out / f"jointmlp_poolaware_seed{seed}.pt"
        torch.save(netP.state_dict(), ckP)
        for arm, net, info, ck in ((MINEDNEG, netM, infoM, ckM), (POOLAWARE, netP, infoP, ckP)):
            raw_val, bonus_val = v9.arm_scores(net, hidden["val"], val, device)
            params, val_metrics, curve, boundary = p31.calibrate_grid(raw_val, bonus_val, val, pools["val"], GRID_EXT)
            models[(seed, arm)] = {"net": net, "training": info, "checkpoint": ck.name,
                                   "checkpoint_sha256": p28.sha256_file(ck), "selected_params": params,
                                   "val_metrics": val_metrics, "boundary": boundary}

    freeze = {
        "protocol": "P2.32", "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT,
        "pool_signatures": {n: v9.pool_signature(pools[n]) for n in records},
        "calibration": {f"{arm}_seed{s}": models[(s, arm)]["selected_params"] for s in SEEDS for arm in ARMS},
        "checkpoints": {f"{arm}_seed{s}": models[(s, arm)]["checkpoint_sha256"] for s in SEEDS for arm in ARMS},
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
            metrics = p26.evaluate(raw, bonus_test, te, pools["test"], **params)
            test_metrics[arm][seed] = {k: float(metrics[k]) for k in METRICS}
            per_seq[arm][seed] = {k: [float(x) for x in metrics["per_sequence"][k]] for k in METRICS}
            pred_rows += v9.prediction_rows("test", seed, arm, raw, te, pools["test"], params, metrics)
    v9.write_predictions(out / "predictions.jsonl", pred_rows)

    agg = {}
    for arm in ARMS:
        agg[arm] = {}
        for k in METRICS:
            seed_means = [float(np.mean(per_seq[arm][s][k])) for s in SEEDS]
            agg[arm][k] = p31.mean_sd(seed_means)
    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(len(te))] for arm in ARMS}
    v8_f1_seq = v8_ref["per_sequence"]["f1"]
    n = len(te)
    obj_delta = [seedmean_f1[POOLAWARE][i] - seedmean_f1[MINEDNEG][i] for i in range(n)]
    pv8_delta = [seedmean_f1[POOLAWARE][i] - v8_f1_seq[i] for i in range(n)]
    paired = {
        "delta_obj": {"mean_delta": float(np.mean(obj_delta)), "ci95": p31.paired_ci(obj_delta, CI_SEEDS["delta_obj"], draws)},
        "delta_Pv8": {"mean_delta": float(np.mean(pv8_delta)), "ci95": p31.paired_ci(pv8_delta, CI_SEEDS["delta_Pv8"], draws)},
    }
    seed_wins = sum(1 for s in SEEDS if test_metrics[POOLAWARE][s]["f1"] > test_metrics[MINEDNEG][s]["f1"])
    P_f1 = agg[POOLAWARE]["f1"]["mean"]
    gates = {
        "P_f1_ge_v8_plus_margin": bool(P_f1 >= v8_ref["f1"] + MARGIN),
        "delta_Pv8_ci_lower_gt_0": bool(paired["delta_Pv8"]["ci95"][0] > 0),
        "delta_obj_ci_lower_gt_0": bool(paired["delta_obj"]["ci95"][0] > 0),
        "P_precision_ge_v8_minus_margin": bool(agg[POOLAWARE]["precision"]["mean"] >= v8_ref["precision"] - PR_MARGIN),
        "P_recall_ge_v8_minus_margin": bool(agg[POOLAWARE]["recall"]["mean"] >= v8_ref["recall"] - PR_MARGIN),
        "seed_wins_P_over_M_ge_2of3": bool(seed_wins >= 2),
    }
    passed = all(gates.values())
    summary = {
        "protocol": "P2.32; objective attribution mined-neg vs pool-aware; fixed avg4/seed17/in-sample pool/seeds; validation-only extended-grid calibration; freeze-before-test; test once per arm per seed",
        "smoke": smoke, "seeds": SEEDS, "arms": ARMS, "grid_ext": GRID_EXT,
        "pools": {"recall": recalls, "no_true_in_pool": skips},
        "models": {f"{arm}_seed{s}": {kk: models[(s, arm)][kk] for kk in ("training", "checkpoint", "checkpoint_sha256", "selected_params", "val_metrics", "boundary")} for s in SEEDS for arm in ARMS},
        "aggregate_test150": agg,
        "per_seed_test150": {arm: {str(s): test_metrics[arm][s] for s in SEEDS} for arm in ARMS},
        "v8_reference": {k: v8_ref[k] for k in ("source", "f1", "precision", "recall")},
        "paired_bootstrap_test150": paired,
        "seed_wins_P_over_M": seed_wins,
        "gates": gates, "pass": passed,
        "freeze_manifest_sha256": freeze_sha, "draws": draws,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    prov = dict(ctx["prov_inputs"])
    prov.update({"freeze_manifest_sha256": freeze_sha, "pass": passed})
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"P2_32_DONE {json.dumps({'pass': passed, 'P_f1': P_f1, 'M_f1': agg[MINEDNEG]['f1']['mean'], 'v8_f1': v8_ref['f1'], 'delta_obj': paired['delta_obj']['mean_delta'], 'seed_wins_P_over_M': seed_wins})}", flush=True)
    return summary


def setup_real(args):
    if args.device != "cuda:0":
        raise RuntimeError("P2.32 requires cuda:0")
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
    out = args.out or Path.cwd() / "p2_32_smoke_out"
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
        print("P2_32_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()