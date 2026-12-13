#!/usr/bin/env python3
from __future__ import annotations

"""P2.62 独立校验器：只读冻结产物，本地 numpy-only。
校验协议旗标、freeze 一致性（FTavg4Fstack→P2.45 FT20F ckpt / FTlwFstack→本run FTlwF ckpt sha、池签名、
校准/w_base per-arm、layer_weights）、val 曲线选择一致性、逐行指标重算、聚合重算、
主端点 Δ_FTlwFstack−FTavg4Fstack 与次要 Δ_FTlwFstack−v8 的 Δ/CI 固定种子重算（v8 逐序列读 P2.28）、
FTavg4Fstack 协议一致性（mean∈[0.6541,0.6741]，P2.58 复现）、pred⊆候选池、六闸重算。n_fail>0 退出 2。
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_62_layerweight_stack"
P28 = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark"
P45 = ROOT / "补证_P2_20261125/results/P2_45_focal_k20"
SEEDS = [2701, 2702, 2703]
ARMS = ["FTavg4Fstack", "FTlwFstack"]
CANDIDATE = "FTlwFstack"
BASELINE = "FTavg4Fstack"
METRICS = ("f1", "precision", "recall")
CI_SEEDS = {"delta_FTlwFstack_FTavg4Fstack": 6201, "delta_FTlwFstack_v8": 6202}
GATE_NAMES = ["FTlwFstack_f1_ge_FTavg4Fstack_plus_margin", "delta_FTlwFstack_FTavg4Fstack_ci_lower_gt_0", "FTlwFstack_precision_ge_FTavg4Fstack_minus_margin",
              "FTlwFstack_recall_ge_FTavg4Fstack_minus_margin", "seed_wins_FTlwFstack_over_FTavg4Fstack_ge_2of3", "FTavg4Fstack_mean_within_focal20_tol"]
FOCAL20_MEAN, FOCAL20_TOL = 0.6641, 0.01
TOP_LAYERS = [24, 25, 26, 27]
W_BASE_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
FOCAL_GAMMA, FOCAL_ALPHA = 2.0, 0.5
TOL = 1e-6


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def prf(pred, true):
    tp = len(pred & true)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(true) if true else 0.0
    f = 2 * tp / (len(pred) + len(true)) if pred or true else 0.0
    return f, p, r


def paired_ci(deltas, seed, draws):
    rng = np.random.default_rng(seed)
    arr = np.asarray(deltas, dtype=float)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    est = arr[idx].mean(axis=1)
    return [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def pool_signature(pools):
    return hashlib.sha256(json.dumps([sorted(pool) for pool in pools]).encode()).hexdigest()


def v8_per_sequence():
    rows = [json.loads(l) for l in (P28 / "predictions.jsonl").read_text().splitlines() if l.strip()]
    v8 = [r for r in rows if r["arm"] == "v8_calibrated_frozen"]
    v8.sort(key=lambda r: r["index"])
    return [r["f1"] for r in v8]


def main():
    checks = []

    def ck(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:200]})

    summary = json.loads((SRC / "summary.json").read_text())
    prov = json.loads((SRC / "provenance.json").read_text())
    freeze = json.loads((SRC / "freeze_manifest.json").read_text())
    rows = [json.loads(l) for l in (SRC / "predictions.jsonl").read_text().splitlines() if l.strip()]

    ck("smoke_false", summary.get("smoke") is False)
    ck("seeds", summary.get("seeds") == SEEDS)
    ck("arms", summary.get("arms") == ARMS)
    ck("candidate_prespecified", summary.get("candidate_arm_prespecified") == CANDIDATE)
    ck("prov_candidate", prov.get("candidate_arm_prespecified") == CANDIDATE)
    ck("top_layers", summary.get("top_layers") == TOP_LAYERS)
    ck("w_base_grid", summary.get("w_base_grid") == W_BASE_GRID)
    ck("focal_gamma", summary.get("focal_gamma") == FOCAL_GAMMA)
    ck("focal_alpha", summary.get("focal_alpha") == FOCAL_ALPHA)
    ck("grid_ext", summary.get("grid_ext") == [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0])
    ck("freeze_sha", prov.get("freeze_manifest_sha256") == sha256_file(SRC / "freeze_manifest.json"))
    ck("prov_pass", prov.get("pass") == summary.get("pass"))

    for s in SEEDS:
        m = summary["models"][f"seed{s}"]
        ck20 = P45 / f"finetune_FT20F_seed{s}.pt"
        ckL = SRC / f"finetune_FTlwF_seed{s}.pt"
        ck(f"ckpt_ft20f_exists_{s}", ck20.exists())
        ck(f"ckpt_lw_exists_{s}", ckL.exists())
        if ck20.exists():
            ck(f"ckpt_ft20f_sha_{s}", freeze["checkpoints"].get(f"FTavg4Fstack_seed{s}") == sha256_file(ck20))
        if ckL.exists():
            ck(f"ckpt_lw_sha_{s}", freeze["checkpoints"].get(f"FTlwFstack_seed{s}") == sha256_file(ckL))
        ck(f"calib_ft20f_freeze_{s}", freeze["calibration"].get(f"FTavg4Fstack_seed{s}") == m["params_ft20f"])
        ck(f"calib_lw_freeze_{s}", freeze["calibration"].get(f"FTlwFstack_seed{s}") == m["params_lw"])
        ck(f"w_base_ft20f_freeze_{s}", freeze["w_base_selected"].get(f"FTavg4Fstack_{s}") == m["w_base_ft20f"])
        ck(f"w_base_lw_freeze_{s}", freeze["w_base_selected"].get(f"FTlwFstack_{s}") == m["w_base_lw"])
        ck(f"w_base_ft20f_in_grid_{s}", m["w_base_ft20f"] in W_BASE_GRID)
        ck(f"w_base_lw_in_grid_{s}", m["w_base_lw"] in W_BASE_GRID)
        lw = m["training_lw"]["layer_weights"]
        ck(f"layer_weights_freeze_{s}", freeze["layer_weights"].get(str(s)) == lw)
        ck(f"layer_weights_sum_{s}", abs(sum(lw) - 1.0) <= 1e-3 and len(lw) == 4)
        for arm, ck_key, w_key in (("ft20f", "w_base_val_curve_ft20f", "w_base_ft20f"), ("lw", "w_base_val_curve_lw", "w_base_lw")):
            curve = m[ck_key]
            ck(f"curve_len_{arm}_{s}", len(curve) == len(W_BASE_GRID))
            sel = [c for c in curve if c["w_base"] == m[w_key]]
            ck(f"val_argmax_{arm}_{s}", bool(sel) and abs(sel[0]["val_f1"] - max(c["val_f1"] for c in curve)) <= TOL)

    ck("n_rows", len(rows) == len(ARMS) * len(SEEDS) * 150, len(rows))
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["seed"]), {})[r["index"]] = r
    ids_ref = None
    for arm in ARMS:
        for s in SEEDS:
            cell = by.get((arm, s), {})
            ck(f"cell_150_{arm}_{s}", len(cell) == 150 and set(cell) == set(range(150)))
            for i, r in cell.items():
                true = {tuple(p) for p in r["true"]}
                pred = {tuple(p) for p in r["pred"]}
                pool = {tuple(p) for p in r["candidate"]}
                f, p, rc = prf(pred, true)
                for k, v in (("f1", f), ("precision", p), ("recall", rc)):
                    ck(f"row_{arm}_{s}_{i}_{k}", abs(r[k] - v) <= 1e-4)
                ck(f"pred_subset_pool_{arm}_{s}_{i}", pred <= pool)
                if arm == BASELINE and s == SEEDS[0] and ids_ref is None:
                    ids_ref = {i2: (tuple(r2["ids"]), tuple(sorted(map(tuple, r2["true"])))) for i2, r2 in cell.items()}
                if ids_ref is not None:
                    ck(f"ids_true_consistent_{arm}_{s}_{i}",
                       (tuple(r["ids"]), tuple(sorted(map(tuple, r["true"])))) == ids_ref[i])

    per_seq = {arm: {s: {k: [by[(arm, s)][i][k] for i in range(150)] for k in METRICS} for s in SEEDS} for arm in ARMS}
    for arm in ARMS:
        for s in SEEDS:
            for k in METRICS:
                reg = summary["per_seed_test150"][arm][str(s)][k]
                ck(f"per_seed_mean_{arm}_{s}_{k}", abs(reg - float(np.mean(per_seq[arm][s][k]))) <= TOL)
        for k in METRICS:
            seed_means = [float(np.mean(per_seq[arm][s][k])) for s in SEEDS]
            agg = summary["aggregate_test150"][arm][k]
            ck(f"agg_mean_{arm}_{k}", abs(agg["mean"] - float(np.mean(seed_means))) <= TOL)
            ck(f"agg_sd_{arm}_{k}", abs(agg["sd"] - float(np.std(seed_means, ddof=1))) <= TOL)

    seedmean = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(150)] for arm in ARMS}
    d_L = [seedmean["FTlwFstack"][i] - seedmean["FTavg4Fstack"][i] for i in range(150)]
    v8seq = v8_per_sequence()
    ck("v8_seq_len", len(v8seq) == 150, len(v8seq))
    d_v8 = [seedmean["FTlwFstack"][i] - v8seq[i] for i in range(150)]
    for name, deltas in (("delta_FTlwFstack_FTavg4Fstack", d_L), ("delta_FTlwFstack_v8", d_v8)):
        reg = summary["paired_bootstrap_test150"][name]
        ck(f"delta_mean_{name}", abs(reg["mean_delta"] - float(np.mean(deltas))) <= TOL)
        ci = paired_ci(deltas, CI_SEEDS[name], summary["draws"])
        ck(f"delta_ci_{name}", all(abs(x - y) <= 1e-9 for x, y in zip(reg["ci95"], ci)), f"{reg['ci95']} vs {ci}")
        ck(f"ci_finite_{name}", all(math.isfinite(x) and -1 <= x <= 1 for x in reg["ci95"]) and reg["ci95"][0] <= reg["ci95"][1])

    f20_mean = summary["aggregate_test150"]["FTavg4Fstack"]["f1"]["mean"]
    lw_mean = summary["aggregate_test150"]["FTlwFstack"]["f1"]["mean"]
    ck("FTavg4Fstack_protocol_consistency", abs(f20_mean - FOCAL20_MEAN) <= FOCAL20_TOL, f"{f20_mean} vs {FOCAL20_MEAN}")
    ck("p28_summary_sha", prov["frozen_inputs"]["p28_summary_sha256"] == sha256_file(P28 / "summary.json"))

    for arm in ARMS:
        for s in SEEDS:
            pools = [{tuple(p) for p in by[(arm, s)][i]["candidate"]} for i in range(150)]
            ck(f"test_pool_sig_{arm}_{s}", freeze["pool_signatures"]["test"] == pool_signature(pools))

    wins = sum(1 for s in SEEDS if summary["per_seed_test150"]["FTlwFstack"][str(s)]["f1"] > summary["per_seed_test150"]["FTavg4Fstack"][str(s)]["f1"])
    gates = {
        "FTlwFstack_f1_ge_FTavg4Fstack_plus_margin": lw_mean >= f20_mean + 0.01,
        "delta_FTlwFstack_FTavg4Fstack_ci_lower_gt_0": summary["paired_bootstrap_test150"]["delta_FTlwFstack_FTavg4Fstack"]["ci95"][0] > 0,
        "FTlwFstack_precision_ge_FTavg4Fstack_minus_margin": summary["aggregate_test150"]["FTlwFstack"]["precision"]["mean"] >= summary["aggregate_test150"]["FTavg4Fstack"]["precision"]["mean"] - 0.02,
        "FTlwFstack_recall_ge_FTavg4Fstack_minus_margin": summary["aggregate_test150"]["FTlwFstack"]["recall"]["mean"] >= summary["aggregate_test150"]["FTavg4Fstack"]["recall"]["mean"] - 0.02,
        "seed_wins_FTlwFstack_over_FTavg4Fstack_ge_2of3": wins >= 2,
        "FTavg4Fstack_mean_within_focal20_tol": abs(f20_mean - FOCAL20_MEAN) <= FOCAL20_TOL,
    }
    ck("gate_set", set(summary["gates"]) == set(GATE_NAMES))
    for g in GATE_NAMES:
        ck(f"gate_recompute_{g}", summary["gates"][g] == gates[g])
    ck("pass_recompute", summary["pass"] == all(gates.values()))
    ck("seed_wins_register", summary["seed_wins_FTlwFstack_over_FTavg4Fstack"] == wins)

    n_fail = sum(1 for c in checks if not c["ok"])
    report = {"pass": n_fail == 0 and summary["pass"] is True, "verification_pass": n_fail == 0,
              "prereg_pass": summary["pass"], "n_checks": len(checks), "n_fail": n_fail,
              "aggregate_test150": summary["aggregate_test150"],
              "paired_bootstrap_test150": summary["paired_bootstrap_test150"], "gates": gates, "checks": checks}
    (SRC / "p2_62_report.json").write_text(json.dumps(report, indent=1))
    d = summary["paired_bootstrap_test150"]["delta_FTlwFstack_FTavg4Fstack"]
    lines = ["# P2.62 独立校验报告", "",
             f"- pass = **{report['pass']}**（verification_pass={report['verification_pass']}, prereg_pass={report['prereg_pass']}）",
             f"- checks: {len(checks)}, fail: {n_fail}",
             f"- FTlwFstack test150 F1: {lw_mean:.4f}±{summary['aggregate_test150']['FTlwFstack']['f1']['sd']:.4f}",
             f"- FTavg4Fstack test150 F1: {f20_mean:.4f}（P2.58 登记 {FOCAL20_MEAN}）",
             f"- 主端点 Δ_FTlwFstack−FTavg4Fstack: {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]",
             f"- 逐种子 FTlwFstack>FTavg4Fstack: {wins}/3",
             f"- layer_weights per-seed: {[freeze['layer_weights'][str(s)] for s in SEEDS]}",
             "", "## gates", ""]
    for g in GATE_NAMES:
        lines.append(f"- {g}: {gates[g]}")
    if n_fail:
        lines += ["", "## failures", ""] + [f"- {c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    (SRC / "p2_62_report.md").write_text("\n".join(lines) + "\n")
    print(f"P2_62_REPORT n_checks={len(checks)} n_fail={n_fail} verification_pass={n_fail == 0} prereg_pass={summary['pass']}")
    if n_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()