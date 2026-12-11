#!/usr/bin/env python3
from __future__ import annotations

"""P2.38 独立校验器：只读冻结产物，本地可运行（numpy/json/hashlib）。
校验协议旗标、freeze 一致性、先验候选 R2K20、逐行指标重算、聚合重算、
交互主端点与次要对比的 Δ/CI 固定种子重算、R1K10 协议一致性（mean∈[0.6017,0.6217]）、
pred⊆候选池、池签名、三闸重算。输出 p2_38_report.json/md。n_fail>0 退出 2。
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_38_interaction_confirm"
P28 = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark/summary.json"
SEEDS = [2704, 2705, 2706]
ARMS = ["R1K10", "R2K10", "R1K20", "R2K20"]
ARM_K = {"R1K10": 10, "R2K10": 10, "R1K20": 20, "R2K20": 20}
CANDIDATE = "R2K20"
METRICS = ("f1", "precision", "recall")
CI_SEEDS = {"delta_interaction": 3801, "delta_self10": 3802, "delta_self20": 3803,
            "delta_K20": 3804, "delta_cand_v10": 3805}
GATE_NAMES = ["interaction_ci_lower_gt_0", "seed_interaction_wins_ge_2of3", "R1K10_mean_within_v10_tol"]
V10_MEAN, V10_TOL = 0.6117, 0.01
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
    ck("arm_k", summary.get("arm_k") == ARM_K)
    ck("grid_ext", summary.get("grid_ext") == [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0])
    ck("candidate_prespecified", summary.get("candidate_arm_prespecified") == CANDIDATE)
    ck("freeze_sha", prov.get("freeze_manifest_sha256") == sha256_file(SRC / "freeze_manifest.json"))
    ck("freeze_candidate", freeze.get("candidate_arm_prespecified") == CANDIDATE)
    ck("prov_pass", prov.get("pass") == summary.get("pass"))
    ck("prov_candidate", prov.get("candidate_arm_prespecified") == CANDIDATE)

    for arm in ARMS:
        for s in SEEDS:
            key = f"{arm}_seed{s}"
            ckpt = SRC / f"jointmlp_{arm}_seed{s}.pt"
            ck(f"ckpt_exists_{key}", ckpt.exists())
            if ckpt.exists():
                ck(f"ckpt_sha_{key}", freeze["checkpoints"].get(key) == sha256_file(ckpt))
            m = summary["models"][key]
            ck(f"calib_freeze_{key}", freeze["calibration"].get(key) == m["selected_params"])
            ck(f"pool_source_{key}", m["pool_source"] == ("teacher_v7" if arm.startswith("R1") else "self_round2"))
            ck(f"k_{key}", m["k"] == ARM_K[arm])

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
                    ck(f"row_{arm}_{s}_{i}_{k}", abs(r[k] - v) <= 1e-4, f"{r[k]} vs {v:.6f}")
                ck(f"pred_subset_pool_{arm}_{s}_{i}", pred <= pool)
                if arm == "R1K10" and s == SEEDS[0] and ids_ref is None:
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
    n = 150

    def delta(a, b):
        return [seedmean[a][i] - seedmean[b][i] for i in range(n)]

    self10 = delta("R2K10", "R1K10")
    self20 = delta("R2K20", "R1K20")
    interaction = [self20[i] - self10[i] for i in range(n)]
    contrasts = {"delta_interaction": interaction, "delta_self10": self10, "delta_self20": self20,
                 "delta_K20": delta("R1K20", "R1K10"), "delta_cand_v10": delta(CANDIDATE, "R1K10")}
    for name, deltas in contrasts.items():
        reg = summary["paired_bootstrap_test150"][name]
        ck(f"delta_mean_{name}", abs(reg["mean_delta"] - float(np.mean(deltas))) <= TOL)
        ci = paired_ci(deltas, CI_SEEDS[name], summary["draws"])
        ck(f"delta_ci_{name}", all(abs(x - y) <= 1e-9 for x, y in zip(reg["ci95"], ci)), f"{reg['ci95']} vs {ci}")
        ck(f"ci_finite_{name}", all(math.isfinite(x) and -1 <= x <= 1 for x in reg["ci95"]) and reg["ci95"][0] <= reg["ci95"][1])

    r1_mean = summary["aggregate_test150"]["R1K10"]["f1"]["mean"]
    ck("R1K10_protocol_consistency", abs(r1_mean - V10_MEAN) <= V10_TOL, f"{r1_mean} vs {V10_MEAN}")
    ck("p28_summary_sha", prov["frozen_inputs"]["p28_summary_sha256"] == sha256_file(P28))

    for arm in ARMS:
        for s in SEEDS:
            pools = [{tuple(p) for p in by[(arm, s)][i]["candidate"]} for i in range(150)]
            ck(f"test_pool_sig_{arm}_{s}", freeze["pool_signatures"]["test"][f"{arm}_seed{s}"] == pool_signature(pools))

    seed_interaction = {s: (summary["per_seed_test150"]["R2K20"][str(s)]["f1"] - summary["per_seed_test150"]["R1K20"][str(s)]["f1"])
                        - (summary["per_seed_test150"]["R2K10"][str(s)]["f1"] - summary["per_seed_test150"]["R1K10"][str(s)]["f1"]) for s in SEEDS}
    wins = sum(1 for s in SEEDS if seed_interaction[s] > 0)
    for s in SEEDS:
        ck(f"seed_interaction_register_{s}", abs(summary["seed_interaction"][str(s)] - seed_interaction[s]) <= TOL)
    gates = {
        "interaction_ci_lower_gt_0": summary["paired_bootstrap_test150"]["delta_interaction"]["ci95"][0] > 0,
        "seed_interaction_wins_ge_2of3": wins >= 2,
        "R1K10_mean_within_v10_tol": abs(r1_mean - V10_MEAN) <= V10_TOL,
    }
    ck("gate_set", set(summary["gates"]) == set(GATE_NAMES))
    for g in GATE_NAMES:
        ck(f"gate_recompute_{g}", summary["gates"][g] == gates[g], f"{summary['gates'][g]} vs {gates[g]}")
    ck("pass_recompute", summary["pass"] == all(gates.values()))
    ck("seed_wins_register", summary["seed_interaction_wins"] == wins)

    n_fail = sum(1 for c in checks if not c["ok"])
    report = {
        "pass": n_fail == 0 and summary["pass"] is True,
        "verification_pass": n_fail == 0,
        "prereg_pass": summary["pass"],
        "n_checks": len(checks), "n_fail": n_fail,
        "candidate_arm_prespecified": CANDIDATE,
        "aggregate_test150": summary["aggregate_test150"],
        "paired_bootstrap_test150": summary["paired_bootstrap_test150"],
        "gates": gates, "checks": checks,
    }
    (SRC / "p2_38_report.json").write_text(json.dumps(report, indent=1))
    di = summary["paired_bootstrap_test150"]["delta_interaction"]
    lines = ["# P2.38 独立校验报告", "",
             f"- pass = **{report['pass']}**（verification_pass={report['verification_pass']}, prereg_pass={report['prereg_pass']}）",
             f"- checks: {len(checks)}, fail: {n_fail}",
             f"- 主端点 Δ_interaction: {di['mean_delta']:+.4f} CI[{di['ci95'][0]:+.4f},{di['ci95'][1]:+.4f}]",
             f"- R1K10 新种子 mean: {r1_mean:.4f}（v10 登记 {V10_MEAN}）",
             f"- 逐种子交互>0: {wins}/3", "", "## gates", ""]
    for g in GATE_NAMES:
        lines.append(f"- {g}: {gates[g]}")
    if n_fail:
        lines += ["", "## failures", ""] + [f"- {c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    (SRC / "p2_38_report.md").write_text("\n".join(lines) + "\n")
    print(f"P2_38_REPORT n_checks={len(checks)} n_fail={n_fail} verification_pass={n_fail == 0} prereg_pass={summary['pass']}")
    if n_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()