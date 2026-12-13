#!/usr/bin/env python3
from __future__ import annotations

"""P2.47 独立校验器：只读冻结产物，本地 numpy-only。
校验协议旗标、freeze 一致性（成员 ckpt sha/池签名/校准）、逐行指标重算、ensemble 聚合重算、
主端点 Δ_ens−v14seedmean 与次要 Δ_ens−v8 的 Δ/CI 固定种子重算（v14 逐序列读 P2.43、v8 读 P2.28）、
pred⊆候选池、六闸重算。n_fail>0 退出 2。
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_47_ensemble"
P28 = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark"
P43 = ROOT / "补证_P2_20261125/results/P2_43_top_finetune"
SEEDS = [2701, 2702, 2703]
METRICS = ("f1", "precision", "recall")
CI_SEEDS = {"delta_ens_v14": 4701, "delta_ens_v8": 4702}
GATE_NAMES = ["ens_f1_ge_v14_plus_margin", "delta_ens_v14_ci_lower_gt_0", "ens_precision_ge_v14_minus_margin",
              "ens_recall_ge_v14_minus_margin", "ens_f1_ge_v14_best_minus_tol", "v14_mean_within_tol"]
V14_MEAN, V14_TOL, V14_BEST = 0.6413, 0.01, 0.6572
TOP_LAYERS = [24, 25, 26, 27]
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


def v14_seedmean_perseq():
    rows = [json.loads(l) for l in (P43 / "predictions.jsonl").read_text().splitlines() if l.strip()]
    ft = [r for r in rows if r["arm"] == "FT"]
    by = {s: {} for s in SEEDS}
    for r in ft:
        by[r["seed"]][r["index"]] = r["f1"]
    n = len(by[SEEDS[0]])
    return [float(np.mean([by[s][i] for s in SEEDS])) for i in range(n)]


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
    ck("top_layers", summary.get("top_layers") == TOP_LAYERS)
    ck("grid_ext", summary.get("grid_ext") == [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0])
    ck("members", summary.get("member_checkpoints") == [f"finetune_FT_seed{s}.pt" for s in SEEDS])
    ck("freeze_sha", prov.get("freeze_manifest_sha256") == sha256_file(SRC / "freeze_manifest.json"))
    ck("prov_pass", prov.get("pass") == summary.get("pass"))
    for s in SEEDS:
        name = f"finetune_FT_seed{s}.pt"
        ck(f"member_sha_{s}", freeze["member_checkpoints"].get(name) == sha256_file(P43 / name))
    ck("calib_freeze", freeze["calibration"] == summary["selected_params"])

    ck("n_rows", len(rows) == 150, len(rows))
    by = {r["index"]: r for r in rows}
    ck("cell_150", len(by) == 150 and set(by) == set(range(150)))
    ck("arm_ENS", all(r["arm"] == "ENS" for r in rows))
    for i, r in by.items():
        true = {tuple(p) for p in r["true"]}
        pred = {tuple(p) for p in r["pred"]}
        pool = {tuple(p) for p in r["candidate"]}
        f, p, rc = prf(pred, true)
        for k, v in (("f1", f), ("precision", p), ("recall", rc)):
            ck(f"row_{i}_{k}", abs(r[k] - v) <= 1e-4)
        ck(f"pred_subset_pool_{i}", pred <= pool)

    for k in METRICS:
        seq = [by[i][k] for i in range(150)]
        ck(f"perseq_register_{k}", all(abs(summary["ensemble_per_sequence"][k][i] - seq[i]) <= TOL for i in range(150)))
        ck(f"agg_mean_{k}", abs(summary["ensemble_test150"][k] - float(np.mean(seq))) <= TOL)

    ens_f1 = [by[i]["f1"] for i in range(150)]
    v14seq = v14_seedmean_perseq()
    ck("v14_seq_len", len(v14seq) == 150, len(v14seq))
    v8seq = v8_per_sequence()
    ck("v8_seq_len", len(v8seq) == 150, len(v8seq))
    d_v14 = [ens_f1[i] - v14seq[i] for i in range(150)]
    d_v8 = [ens_f1[i] - v8seq[i] for i in range(150)]
    for name, deltas in (("delta_ens_v14", d_v14), ("delta_ens_v8", d_v8)):
        reg = summary["paired_bootstrap_test150"][name]
        ck(f"delta_mean_{name}", abs(reg["mean_delta"] - float(np.mean(deltas))) <= TOL)
        ci = paired_ci(deltas, CI_SEEDS[name], summary["draws"])
        ck(f"delta_ci_{name}", all(abs(x - y) <= 1e-9 for x, y in zip(reg["ci95"], ci)), f"{reg['ci95']} vs {ci}")
        ck(f"ci_finite_{name}", all(math.isfinite(x) and -1 <= x <= 1 for x in reg["ci95"]) and reg["ci95"][0] <= reg["ci95"][1])

    v14_mean = float(np.mean(v14seq))
    ck("v14_ref_mean", abs(summary["v14_reference"]["mean"] - v14_mean) <= TOL)
    ck("p28_summary_sha", prov["frozen_inputs"]["p28_summary_sha256"] == sha256_file(P28 / "summary.json"))
    pools = [{tuple(p) for p in by[i]["candidate"]} for i in range(150)]
    ck("test_pool_sig", freeze["pool_signatures"]["test"] == pool_signature(pools))

    ens = summary["ensemble_test150"]
    gates = {
        "ens_f1_ge_v14_plus_margin": ens["f1"] >= v14_mean + 0.01,
        "delta_ens_v14_ci_lower_gt_0": summary["paired_bootstrap_test150"]["delta_ens_v14"]["ci95"][0] > 0,
        "ens_precision_ge_v14_minus_margin": ens["precision"] >= summary["v14_reference"]["precision"] - 0.02,
        "ens_recall_ge_v14_minus_margin": ens["recall"] >= summary["v14_reference"]["recall"] - 0.02,
        "ens_f1_ge_v14_best_minus_tol": ens["f1"] >= V14_BEST - 0.005,
        "v14_mean_within_tol": abs(v14_mean - V14_MEAN) <= V14_TOL,
    }
    ck("gate_set", set(summary["gates"]) == set(GATE_NAMES))
    for g in GATE_NAMES:
        ck(f"gate_recompute_{g}", summary["gates"][g] == gates[g])
    ck("pass_recompute", summary["pass"] == all(gates.values()))

    n_fail = sum(1 for c in checks if not c["ok"])
    report = {"pass": n_fail == 0 and summary["pass"] is True, "verification_pass": n_fail == 0,
              "prereg_pass": summary["pass"], "n_checks": len(checks), "n_fail": n_fail,
              "ensemble_test150": ens, "paired_bootstrap_test150": summary["paired_bootstrap_test150"],
              "gates": gates, "checks": checks}
    (SRC / "p2_47_report.json").write_text(json.dumps(report, indent=1))
    d = summary["paired_bootstrap_test150"]["delta_ens_v14"]
    lines = ["# P2.47 独立校验报告", "",
             f"- pass = **{report['pass']}**（verification_pass={report['verification_pass']}, prereg_pass={report['prereg_pass']}）",
             f"- checks: {len(checks)}, fail: {n_fail}",
             f"- ENS test150 F1: {ens['f1']:.4f}（P {ens['precision']:.4f}/R {ens['recall']:.4f}）",
             f"- v14 seedmean F1: {v14_mean:.4f}（登记 {V14_MEAN}，最佳单种子 {V14_BEST}）",
             f"- 主端点 Δ_ens−v14: {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]", "", "## gates", ""]
    for g in GATE_NAMES:
        lines.append(f"- {g}: {gates[g]}")
    if n_fail:
        lines += ["", "## failures", ""] + [f"- {c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    (SRC / "p2_47_report.md").write_text("\n".join(lines) + "\n")
    print(f"P2_47_REPORT n_checks={len(checks)} n_fail={n_fail} verification_pass={n_fail == 0} prereg_pass={summary['pass']}")
    if n_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()