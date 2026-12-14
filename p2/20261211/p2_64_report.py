#!/usr/bin/env python3
from __future__ import annotations

"""P2.64 独立校验器：只读冻结产物，本地 numpy-only。
校验协议旗标、freeze 一致性（FT_insample/FT_crossfit ckpt sha、校准 per-arm、w_base∈网格）、
逐行指标重算、pred⊆候选池、ids/true 跨臂一致、聚合重算、主端点 Δ_crossfit−insample 与次要 Δ_crossfit−v8
的 Δ/CI 固定种子重算（v8 逐序列读 P2.28）、insample 协议一致性（mean∈v14±0.01）、test 池跨臂一致、六闸重算。
n_fail>0 退出 2。
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_64_crossfit_pool"
P28 = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark"
SEEDS = [2701, 2702, 2703]
ARMS = ["FT_insample", "FT_crossfit"]
CANDIDATE = "FT_crossfit"
BASELINE = "FT_insample"
METRICS = ("f1", "precision", "recall")
CI_SEEDS = {"delta_crossfit_insample": 6401, "delta_crossfit_v8": 6402}
GATE_NAMES = ["crossfit_f1_ge_insample_plus_margin", "delta_crossfit_insample_ci_lower_gt_0",
              "crossfit_precision_ge_insample_minus_margin", "crossfit_recall_ge_insample_minus_margin",
              "seed_wins_crossfit_ge_2of3", "insample_mean_within_v14_tol"]
V14_MEAN, V14_TOL = 0.6413, 0.01
TOP_LAYERS = [24, 25, 26, 27]
W_BASE_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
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
    ck("grid_ext", summary.get("grid_ext") == [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0])
    ck("freeze_sha", prov.get("freeze_manifest_sha256") == sha256_file(SRC / "freeze_manifest.json"))
    ck("prov_pass", prov.get("pass") == summary.get("pass"))

    for s in SEEDS:
        for arm in ARMS:
            m = summary["models"][f"{arm}_seed{s}"]
            ckpt = SRC / f"finetune_{arm}_seed{s}.pt"
            ck(f"ckpt_exists_{arm}_{s}", ckpt.exists())
            if ckpt.exists():
                ck(f"ckpt_sha_{arm}_{s}", freeze["checkpoints"].get(f"{arm}_seed{s}") == sha256_file(ckpt))
            ck(f"calib_freeze_{arm}_{s}", freeze["calibration"].get(f"{arm}_seed{s}") == m["selected_params"])
            ck(f"w_base_in_grid_{arm}_{s}", m["w_base"] in W_BASE_GRID)

    ck("n_rows", len(rows) == len(ARMS) * len(SEEDS) * 150, len(rows))
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["seed"]), {})[r["index"]] = r
    ids_ref = None
    test_pool_sig_ref = None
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
                if ids_ref is None:
                    ids_ref = {i2: (tuple(r2["ids"]), tuple(sorted(map(tuple, r2["true"])))) for i2, r2 in cell.items()}
                ck(f"ids_true_consistent_{arm}_{s}_{i}",
                   (tuple(r["ids"]), tuple(sorted(map(tuple, r["true"])))) == ids_ref[i])
            pools = [{tuple(p) for p in cell[i]["candidate"]} for i in range(150)]
            sig = pool_signature(pools)
            if test_pool_sig_ref is None:
                test_pool_sig_ref = sig
            ck(f"test_pool_consistent_{arm}_{s}", sig == test_pool_sig_ref)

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
    d_cf = [seedmean["FT_crossfit"][i] - seedmean["FT_insample"][i] for i in range(150)]
    v8seq = v8_per_sequence()
    ck("v8_seq_len", len(v8seq) == 150, len(v8seq))
    d_v8 = [seedmean["FT_crossfit"][i] - v8seq[i] for i in range(150)]
    for name, deltas in (("delta_crossfit_insample", d_cf), ("delta_crossfit_v8", d_v8)):
        reg = summary["paired_bootstrap_test150"][name]
        ck(f"delta_mean_{name}", abs(reg["mean_delta"] - float(np.mean(deltas))) <= TOL)
        ci = paired_ci(deltas, CI_SEEDS[name], summary["draws"])
        ck(f"delta_ci_{name}", all(abs(x - y) <= 1e-9 for x, y in zip(reg["ci95"], ci)), f"{reg['ci95']} vs {ci}")
        ck(f"ci_finite_{name}", all(math.isfinite(x) and -1 <= x <= 1 for x in reg["ci95"]) and reg["ci95"][0] <= reg["ci95"][1])

    ins_mean = summary["aggregate_test150"]["FT_insample"]["f1"]["mean"]
    cf_mean = summary["aggregate_test150"]["FT_crossfit"]["f1"]["mean"]
    ck("insample_protocol_consistency", abs(ins_mean - V14_MEAN) <= V14_TOL, f"{ins_mean} vs {V14_MEAN}")

    wins = sum(1 for s in SEEDS if summary["per_seed_test150"]["FT_crossfit"][str(s)]["f1"] > summary["per_seed_test150"]["FT_insample"][str(s)]["f1"])
    gates = {
        "crossfit_f1_ge_insample_plus_margin": cf_mean >= ins_mean + 0.01,
        "delta_crossfit_insample_ci_lower_gt_0": summary["paired_bootstrap_test150"]["delta_crossfit_insample"]["ci95"][0] > 0,
        "crossfit_precision_ge_insample_minus_margin": summary["aggregate_test150"]["FT_crossfit"]["precision"]["mean"] >= summary["aggregate_test150"]["FT_insample"]["precision"]["mean"] - 0.02,
        "crossfit_recall_ge_insample_minus_margin": summary["aggregate_test150"]["FT_crossfit"]["recall"]["mean"] >= summary["aggregate_test150"]["FT_insample"]["recall"]["mean"] - 0.02,
        "seed_wins_crossfit_ge_2of3": wins >= 2,
        "insample_mean_within_v14_tol": abs(ins_mean - V14_MEAN) <= V14_TOL,
    }
    ck("gate_set", set(summary["gates"]) == set(GATE_NAMES))
    for g in GATE_NAMES:
        ck(f"gate_recompute_{g}", summary["gates"][g] == gates[g])
    ck("pass_recompute", summary["pass"] == all(gates.values()))
    ck("seed_wins_register", summary["seed_wins_crossfit_over_insample"] == wins)

    n_fail = sum(1 for c in checks if not c["ok"])
    report = {"pass": n_fail == 0 and summary["pass"] is True, "verification_pass": n_fail == 0,
              "prereg_pass": summary["pass"], "n_checks": len(checks), "n_fail": n_fail,
              "aggregate_test150": summary["aggregate_test150"], "aggregate_test150_stack": summary.get("aggregate_test150_stack"),
              "paired_bootstrap_test150": summary["paired_bootstrap_test150"], "gates": gates, "checks": checks}
    (SRC / "p2_64_report.json").write_text(json.dumps(report, indent=1))
    d = summary["paired_bootstrap_test150"]["delta_crossfit_insample"]
    lines = ["# P2.64 独立校验报告", "",
             f"- pass = **{report['pass']}**（verification_pass={report['verification_pass']}, prereg_pass={report['prereg_pass']}）",
             f"- checks: {len(checks)}, fail: {n_fail}",
             f"- FT_crossfit test150 F1: {cf_mean:.4f}±{summary['aggregate_test150']['FT_crossfit']['f1']['sd']:.4f}",
             f"- FT_insample test150 F1: {ins_mean:.4f}（v14 登记 {V14_MEAN}）",
             f"- 主端点 Δ_crossfit−insample: {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]",
             f"- 逐种子 crossfit>insample: {wins}/3",
             f"- crossfit+堆叠 F1: {summary['aggregate_test150_stack']['FT_crossfit']['f1']['mean']:.4f}（insample+堆叠 {summary['aggregate_test150_stack']['FT_insample']['f1']['mean']:.4f}）",
             "", "## gates", ""]
    for g in GATE_NAMES:
        lines.append(f"- {g}: {gates[g]}")
    if n_fail:
        lines += ["", "## failures", ""] + [f"- {c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    (SRC / "p2_64_report.md").write_text("\n".join(lines) + "\n")
    print(f"P2_64_REPORT n_checks={len(checks)} n_fail={n_fail} verification_pass={n_fail == 0} prereg_pass={summary['pass']}")
    if n_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()