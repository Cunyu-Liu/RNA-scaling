#!/usr/bin/env python3
from __future__ import annotations

"""P2.31 独立校验报告（只读冻结产物，fail-closed）。

消费 results/P2_31_crossfit_attribution/ 的 summary.json / predictions.jsonl /
freeze_manifest.json / provenance.json，以及 P2.27 v2 冻结 predictions（D 参照）
与 P2.28 v8 参照。不重训、不改参数、不改 summary 数值。

校验：4 臂 ×3 种子 ×150 test 逐序列齐全；跨臂 ids/true 一致；逐行 prf 重算一致；
D 与 v9 冻结 pointwise predictions 逐序列一致；summary=predictions 逐序列均值；
跨 seed mean±SD(ddof=1) 重算；Δ_pool/Δ_grid/Δ_Dv8/交互 配对 bootstrap CI 重算；
十项…六项 pass 闸逐条重算比对；freeze 哈希与 provenance 一致。
全部通过才写 p2_31_report.md/json；任何失败非零退出且不写输出。
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "results" / "P2_31_crossfit_attribution"
DEFAULT_V9 = HERE.parent / "results" / "P2_27_solver_v9_v2"
DEFAULT_P28 = HERE.parent / "results" / "P2_28_solver_benchmark"
SEEDS = [2701, 2702, 2703]
ARMS = ["insample_orig", "insample_ext", "crossfit_orig", "crossfit_ext"]
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
CI_SEEDS = {"delta_pool": 3101, "delta_grid": 3102, "delta_Dv8": 3103, "interaction": 3104}
TOL = 1e-9


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prf(pred, true):
    tp = len(pred & true)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(true) if true else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return f, p, r


def bootstrap_ci(values, seed, draws):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    means = arr[rng.integers(0, n, size=(draws, n))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def mean_sd(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    def close(self, name, a, b, tol=TOL):
        return self.add(name, abs(float(a) - float(b)) <= tol, f"{a} vs {b}")

    def failures(self):
        return [c for c in self.items if not c["ok"]]


def analyze(out_dir, v9_dir, p28_dir):
    checks = Checks()
    summary = json.loads((out_dir / "summary.json").read_text())
    freeze = json.loads((out_dir / "freeze_manifest.json").read_text())
    prov = json.loads((out_dir / "provenance.json").read_text())
    rows = [json.loads(line) for line in (out_dir / "predictions.jsonl").read_text().splitlines()]
    checks.add("not_smoke", summary.get("smoke") is False)
    checks.add("freeze_sha_provenance", prov.get("freeze_manifest_sha256") == sha256_file(out_dir / "freeze_manifest.json"))
    checks.add("freeze_sha_summary", summary.get("freeze_manifest_sha256") == sha256_file(out_dir / "freeze_manifest.json"))

    groups = {}
    for r in rows:
        if r["split"] != "test":
            continue
        groups.setdefault((r["arm"], int(r["seed"])), {})[int(r["index"])] = r
    n_test = None
    for arm in ARMS:
        for seed in SEEDS:
            g = groups.get((arm, seed), {})
            checks.add(f"rows_{arm}_{seed}", len(g) == 150, f"n={len(g)}")
            if n_test is None:
                n_test = len(g)
    # cross-arm ids/true consistency + per-row prf
    base = groups[(ARMS[0], SEEDS[0])]
    n_test = len(base)
    if n_test != 150:
        print(json.dumps({"status": "FAIL", "reason": f"expected test150, got {n_test} (smoke or incomplete output refused)"}, ensure_ascii=False))
        raise SystemExit(2)
    for arm in ARMS:
        for seed in SEEDS:
            for idx, r in groups[(arm, seed)].items():
                b = base[idx]
                if r["ids"] != b["ids"] or r["true"] != b["true"]:
                    checks.add(f"ids_true_{arm}_{seed}_{idx}", False)
                pred = {tuple(p) for p in r["pred"]}
                true = {tuple(p) for p in r["true"]}
                f, p, rc = prf(pred, true)
                checks.close(f"prf_{arm}_{seed}_{idx}_f1", f, r["f1"], 1e-6)
    checks.add("cross_arm_ids_true_consistent", not any(c["check"].startswith("ids_true_") and not c["ok"] for c in checks.items))

    # per-sequence metric arrays
    per_seq = {arm: {s: {k: [float(groups[(arm, s)][i][k]) for i in range(150)] for k in METRICS} for s in SEEDS} for arm in ARMS}
    # D vs v9 frozen
    v9_rows = [json.loads(line) for line in (v9_dir / "predictions.jsonl").read_text().splitlines()]
    for seed in SEEDS:
        v9 = sorted([r for r in v9_rows if r["split"] == "test" and r["arm"] == "pointwise_pool" and int(r["seed"]) == seed], key=lambda r: r["index"])
        d = groups[("crossfit_ext", seed)]
        ok = len(v9) == 150 and all(v9[i]["pred"] == d[i]["pred"] and v9[i]["ids"] == d[i]["ids"] for i in range(150))
        checks.add(f"D_matches_v9_seed{seed}", ok)

    # aggregate recompute
    agg = {}
    for arm in ARMS:
        agg[arm] = {}
        for k in METRICS:
            seed_means = [float(np.mean(per_seq[arm][s][k])) for s in SEEDS]
            agg[arm][k] = mean_sd(seed_means)
            checks.close(f"agg_{arm}_{k}_mean", agg[arm][k]["mean"], summary["aggregate_test150"][arm][k]["mean"], 1e-6)
            checks.close(f"agg_{arm}_{k}_sd", agg[arm][k]["sd"], summary["aggregate_test150"][arm][k]["sd"], 1e-6)

    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(150)] for arm in ARMS}
    v8_rows = [json.loads(line) for line in (p28_dir / "predictions.jsonl").read_text().splitlines()]
    v8 = sorted([r for r in v8_rows if r["arm"] == "v8_calibrated_frozen"], key=lambda r: r["index"])
    v8_f1 = [float(r["f1"]) for r in v8]
    checks.add("v8_rows_150", len(v8) == 150)

    pool_delta = [0.5 * (seedmean_f1["crossfit_orig"][i] + seedmean_f1["crossfit_ext"][i]) - 0.5 * (seedmean_f1["insample_orig"][i] + seedmean_f1["insample_ext"][i]) for i in range(150)]
    grid_delta = [0.5 * (seedmean_f1["insample_ext"][i] + seedmean_f1["crossfit_ext"][i]) - 0.5 * (seedmean_f1["insample_orig"][i] + seedmean_f1["crossfit_orig"][i]) for i in range(150)]
    interaction = [(seedmean_f1["crossfit_ext"][i] - seedmean_f1["crossfit_orig"][i]) - (seedmean_f1["insample_ext"][i] - seedmean_f1["insample_orig"][i]) for i in range(150)]
    dv8 = [seedmean_f1["crossfit_ext"][i] - v8_f1[i] for i in range(150)]
    draws = int(summary.get("draws", 2000))
    paired = {
        "delta_pool": {"mean_delta": float(np.mean(pool_delta)), "ci95": bootstrap_ci(pool_delta, CI_SEEDS["delta_pool"], draws)},
        "delta_grid": {"mean_delta": float(np.mean(grid_delta)), "ci95": bootstrap_ci(grid_delta, CI_SEEDS["delta_grid"], draws)},
        "delta_Dv8": {"mean_delta": float(np.mean(dv8)), "ci95": bootstrap_ci(dv8, CI_SEEDS["delta_Dv8"], draws)},
        "interaction": {"mean_delta": float(np.mean(interaction)), "ci95": bootstrap_ci(interaction, CI_SEEDS["interaction"], draws)},
    }
    for name, p in paired.items():
        checks.close(f"paired_{name}_mean", p["mean_delta"], summary["paired_bootstrap_test150"][name]["mean_delta"], 1e-6)
        checks.close(f"paired_{name}_ci_lo", p["ci95"][0], summary["paired_bootstrap_test150"][name]["ci95"][0], 1e-6)
        checks.close(f"paired_{name}_ci_hi", p["ci95"][1], summary["paired_bootstrap_test150"][name]["ci95"][1], 1e-6)

    v8_ref = summary["v8_reference"]
    D_f1 = agg["crossfit_ext"]["f1"]["mean"]
    seed_wins = sum(1 for s in SEEDS if np.mean(per_seq["crossfit_ext"][s]["f1"]) > np.mean(per_seq["insample_ext"][s]["f1"]))
    gates = {
        "D_f1_ge_v8_plus_margin": bool(D_f1 >= v8_ref["f1"] + MARGIN),
        "delta_Dv8_ci_lower_gt_0": bool(paired["delta_Dv8"]["ci95"][0] > 0),
        "delta_pool_ci_lower_gt_0": bool(paired["delta_pool"]["ci95"][0] > 0),
        "D_precision_ge_v8_minus_margin": bool(agg["crossfit_ext"]["precision"]["mean"] >= v8_ref["precision"] - PR_MARGIN),
        "D_recall_ge_v8_minus_margin": bool(agg["crossfit_ext"]["recall"]["mean"] >= v8_ref["recall"] - PR_MARGIN),
        "seed_wins_D_over_B_ge_2of3": bool(seed_wins >= 2),
    }
    for name, ok in gates.items():
        checks.add(f"gate_{name}_matches_summary", ok == summary["gates"][name], f"{ok} vs {summary['gates'][name]}")
    passed = all(gates.values())
    checks.add("pass_matches_summary", passed == summary["pass"])

    report = {
        "integrity_checks": checks.items,
        "n_checks": len(checks.items),
        "n_fail": len(checks.failures()),
        "aggregate_test150": agg,
        "paired_bootstrap_test150": paired,
        "seed_wins_D_over_B": seed_wins,
        "gates": gates,
        "pass": passed,
        "v8_reference": v8_ref,
    }
    if checks.failures():
        print(json.dumps({"status": "FAIL", "failures": checks.failures()[:20]}, ensure_ascii=False))
        raise SystemExit(2)
    (out_dir / "p2_31_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    write_md(out_dir / "p2_31_report.md", report, summary)
    print(json.dumps({"status": "PASS", "n_checks": len(checks.items()), "pass": passed,
                      "D_f1": D_f1, "delta_pool": paired["delta_pool"]["mean_delta"],
                      "delta_grid": paired["delta_grid"]["mean_delta"]}, ensure_ascii=False))
    return report


def write_md(path, report, summary):
    agg = report["aggregate_test150"]
    paired = report["paired_bootstrap_test150"]
    lines = ["# P2.31 cross-fit pointwise 独立确认与 2×2 机制归因报告", "",
             f"> 只读冻结产物，独立重算 {report['n_checks']} 项校验全过；不重训、不改参数。", "",
             "## test150 主表（mean±SD，3 种子）", "",
             "| 臂 | 池 | 网格 | pair-F1 | precision | recall |", "|---|---|---|---:|---:|---:|"]
    pool_label = {"insample_orig": "in-sample", "insample_ext": "in-sample", "crossfit_orig": "cross-fit", "crossfit_ext": "cross-fit"}
    grid_label = {"insample_orig": "original", "insample_ext": "extended", "crossfit_orig": "original", "crossfit_ext": "extended"}
    for arm in ARMS:
        a = agg[arm]
        lines.append(f"| {arm} | {pool_label[arm]} | {grid_label[arm]} | {a['f1']['mean']:.4f}±{a['f1']['sd']:.4f} | {a['precision']['mean']:.4f} | {a['recall']['mean']:.4f} |")
    lines.append(f"| v8（P2.28 参照） | in-sample | original | {report['v8_reference']['f1']:.4f} | {report['v8_reference']['precision']:.4f} | {report['v8_reference']['recall']:.4f} |")
    lines += ["", "## 析因效应（配对 sequence-bootstrap 95% CI）", "",
              "| 效应 | 均值差 | 95% CI |", "|---|---:|---|"]
    labels = {"delta_pool": "cross-fit 主效应 Δ_pool=mean(C,D)−mean(A,B)", "delta_grid": "grid 主效应 Δ_grid=mean(B,D)−mean(A,C)",
              "delta_Dv8": "SOTA 确认 Δ_Dv8=D−v8", "interaction": "交互 (D−C)−(B−A)"}
    for name, label in labels.items():
        p = paired[name]
        lines.append(f"| {label} | {p['mean_delta']:+.4f} | [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] |")
    lines += ["", "## pass 闸（逐条重算）", "", "| 闸 | 结果 |", "|---|---|"]
    for name, ok in report["gates"].items():
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")
    lines += ["", f"种子胜 D>B：{report['seed_wins_D_over_B']}/3", "",
              f"## 裁决：预注册 pass = **{report['pass']}**", ""]
    if report["pass"]:
        lines.append("cross-fit pointwise（v10 候选）确认为协议内 SOTA，且增益归因于 cross-fitting（Δ_pool CI 下界>0）。"
                     "回扣机制：清除 train 池硬负例的老师 in-sample 偏置改善决策层——部分读出墙是求解器训练协议伪影。"
                     "限冻结 650M s17+test150 协议，非通用结构预测 SOTA。")
    else:
        lines.append("未通过预注册：只登记机制诊断，不更新 SOTA。需检查 Δ_pool/Δ_grid 归因与逐种子稳定性。")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--v9", type=Path, default=DEFAULT_V9)
    ap.add_argument("--p28", type=Path, default=DEFAULT_P28)
    args = ap.parse_args()
    analyze(args.dir, args.v9, args.p28)


if __name__ == "__main__":
    main()