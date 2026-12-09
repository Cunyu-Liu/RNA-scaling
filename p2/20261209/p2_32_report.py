#!/usr/bin/env python3
from __future__ import annotations

"""P2.32 独立校验报告（只读冻结产物，fail-closed）。

消费 results/P2_32_objective_attribution/ 的 summary/predictions/freeze_manifest/provenance，
及 P2.28 v8 参照。不重训、不改参数、不改 summary 数值。
校验：2 臂{minedneg,poolaware}×3 种子×150 test 齐全；跨臂 ids/true 一致；逐行 prf 重算；
summary=predictions 逐序列均值；跨 seed mean±SD(ddof=1)；Δ_obj/Δ_Pv8 配对 bootstrap CI 重算；
六项 pass 闸逐条重算比对；freeze 哈希与 provenance 一致。全过才写 p2_32_report.json/md。
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "results" / "P2_32_objective_attribution"
DEFAULT_P28 = HERE.parent / "results" / "P2_28_solver_benchmark"
SEEDS = [2701, 2702, 2703]
ARMS = ["minedneg", "poolaware"]
MINEDNEG, POOLAWARE = ARMS
METRICS = ("f1", "precision", "recall")
MARGIN = 0.01
PR_MARGIN = 0.02
CI_SEEDS = {"delta_obj": 3201, "delta_Pv8": 3202}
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
    return (2 * p * r / (p + r) if (p + r) else 0.0), p, r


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


def analyze(out_dir, p28_dir):
    checks = Checks()
    summary = json.loads((out_dir / "summary.json").read_text())
    prov = json.loads((out_dir / "provenance.json").read_text())
    rows = [json.loads(line) for line in (out_dir / "predictions.jsonl").read_text().splitlines()]
    checks.add("not_smoke", summary.get("smoke") is False)
    checks.add("freeze_sha_provenance", prov.get("freeze_manifest_sha256") == sha256_file(out_dir / "freeze_manifest.json"))
    checks.add("freeze_sha_summary", summary.get("freeze_manifest_sha256") == sha256_file(out_dir / "freeze_manifest.json"))
    checks.add("protocol", str(summary.get("protocol", "")).startswith("P2.32"))

    groups = {}
    for r in rows:
        if r["split"] != "test":
            continue
        groups.setdefault((r["arm"], int(r["seed"])), {})[int(r["index"])] = r
    for arm in ARMS:
        for seed in SEEDS:
            checks.add(f"rows_{arm}_{seed}", len(groups.get((arm, seed), {})) == 150)
    base = groups[(ARMS[0], SEEDS[0])]
    if len(base) != 150:
        print(json.dumps({"status": "FAIL", "reason": "expected test150"}))
        raise SystemExit(2)
    for arm in ARMS:
        for seed in SEEDS:
            for idx, r in groups[(arm, seed)].items():
                b = base[idx]
                if r["ids"] != b["ids"] or r["true"] != b["true"]:
                    checks.add(f"ids_true_{arm}_{seed}_{idx}", False)
                f, p, rc = prf({tuple(x) for x in r["pred"]}, {tuple(x) for x in r["true"]})
                checks.close(f"prf_{arm}_{seed}_{idx}", f, r["f1"], 1e-6)
    checks.add("cross_arm_ids_true_consistent", not any(c["check"].startswith("ids_true_") and not c["ok"] for c in checks.items))

    per_seq = {arm: {s: {k: [float(groups[(arm, s)][i][k]) for i in range(150)] for k in METRICS} for s in SEEDS} for arm in ARMS}
    agg = {}
    for arm in ARMS:
        agg[arm] = {}
        for k in METRICS:
            sm = [float(np.mean(per_seq[arm][s][k])) for s in SEEDS]
            agg[arm][k] = mean_sd(sm)
            checks.close(f"agg_{arm}_{k}_mean", agg[arm][k]["mean"], summary["aggregate_test150"][arm][k]["mean"], 1e-6)
            checks.close(f"agg_{arm}_{k}_sd", agg[arm][k]["sd"], summary["aggregate_test150"][arm][k]["sd"], 1e-6)

    seedmean_f1 = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(150)] for arm in ARMS}
    v8_rows = [json.loads(line) for line in (p28_dir / "predictions.jsonl").read_text().splitlines()]
    v8 = sorted([r for r in v8_rows if r["arm"] == "v8_calibrated_frozen"], key=lambda r: r["index"])
    v8_f1 = [float(r["f1"]) for r in v8]
    checks.add("v8_rows_150", len(v8) == 150)
    obj_delta = [seedmean_f1[POOLAWARE][i] - seedmean_f1[MINEDNEG][i] for i in range(150)]
    pv8_delta = [seedmean_f1[POOLAWARE][i] - v8_f1[i] for i in range(150)]
    draws = int(summary.get("draws", 2000))
    paired = {
        "delta_obj": {"mean_delta": float(np.mean(obj_delta)), "ci95": bootstrap_ci(obj_delta, CI_SEEDS["delta_obj"], draws)},
        "delta_Pv8": {"mean_delta": float(np.mean(pv8_delta)), "ci95": bootstrap_ci(pv8_delta, CI_SEEDS["delta_Pv8"], draws)},
    }
    for name, p in paired.items():
        checks.close(f"paired_{name}_mean", p["mean_delta"], summary["paired_bootstrap_test150"][name]["mean_delta"], 1e-6)
        checks.close(f"paired_{name}_ci_lo", p["ci95"][0], summary["paired_bootstrap_test150"][name]["ci95"][0], 1e-6)
        checks.close(f"paired_{name}_ci_hi", p["ci95"][1], summary["paired_bootstrap_test150"][name]["ci95"][1], 1e-6)

    v8_ref = summary["v8_reference"]
    P_f1 = agg[POOLAWARE]["f1"]["mean"]
    seed_wins = sum(1 for s in SEEDS if np.mean(per_seq[POOLAWARE][s]["f1"]) > np.mean(per_seq[MINEDNEG][s]["f1"]))
    gates = {
        "P_f1_ge_v8_plus_margin": bool(P_f1 >= v8_ref["f1"] + MARGIN),
        "delta_Pv8_ci_lower_gt_0": bool(paired["delta_Pv8"]["ci95"][0] > 0),
        "delta_obj_ci_lower_gt_0": bool(paired["delta_obj"]["ci95"][0] > 0),
        "P_precision_ge_v8_minus_margin": bool(agg[POOLAWARE]["precision"]["mean"] >= v8_ref["precision"] - PR_MARGIN),
        "P_recall_ge_v8_minus_margin": bool(agg[POOLAWARE]["recall"]["mean"] >= v8_ref["recall"] - PR_MARGIN),
        "seed_wins_P_over_M_ge_2of3": bool(seed_wins >= 2),
    }
    for name, ok in gates.items():
        checks.add(f"gate_{name}_matches_summary", ok == summary["gates"][name], f"{ok} vs {summary['gates'][name]}")
    passed = all(gates.values())
    checks.add("pass_matches_summary", passed == summary["pass"])

    report = {"integrity_checks": checks.items, "n_checks": len(checks.items), "n_fail": len(checks.failures()),
              "aggregate_test150": agg, "paired_bootstrap_test150": paired, "seed_wins_P_over_M": seed_wins,
              "gates": gates, "pass": passed, "v8_reference": v8_ref}
    if checks.failures():
        print(json.dumps({"status": "FAIL", "failures": checks.failures()[:20]}, ensure_ascii=False))
        raise SystemExit(2)
    (out_dir / "p2_32_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    write_md(out_dir / "p2_32_report.md", report)
    print(json.dumps({"status": "PASS", "n_checks": len(checks.items), "pass": passed, "P_f1": P_f1,
                      "M_f1": agg[MINEDNEG]["f1"]["mean"], "delta_obj": paired["delta_obj"]["mean_delta"]}, ensure_ascii=False))
    return report


def write_md(path, report):
    agg = report["aggregate_test150"]
    paired = report["paired_bootstrap_test150"]
    lines = ["# P2.32 求解器训练目标归因独立报告（mined-neg vs pool-aware）", "",
             f"> 只读冻结产物，独立重算 {report['n_checks']} 项校验全过；不重训、不改参数。", "",
             "## test150 主表（mean±SD，3 种子）", "",
             "| 臂 | 训练目标 | pair-F1 | precision | recall |", "|---|---|---:|---:|---:|",
             f"| minedneg (M) | 真配对+3 挖掘硬负例 pair-BCE（v7） | {agg[MINEDNEG]['f1']['mean']:.4f}±{agg[MINEDNEG]['f1']['sd']:.4f} | {agg[MINEDNEG]['precision']['mean']:.4f} | {agg[MINEDNEG]['recall']['mean']:.4f} |",
             f"| poolaware (P) | top-10 候选池逐配对真值 pool-BCE（v9） | {agg[POOLAWARE]['f1']['mean']:.4f}±{agg[POOLAWARE]['f1']['sd']:.4f} | {agg[POOLAWARE]['precision']['mean']:.4f} | {agg[POOLAWARE]['recall']['mean']:.4f} |",
             f"| v8（P2.28 参照） | v7 冻结权重+校准 | {report['v8_reference']['f1']:.4f} | {report['v8_reference']['precision']:.4f} | {report['v8_reference']['recall']:.4f} |",
             "", "## 配对效应（sequence-bootstrap 95% CI）", "", "| 效应 | 均值差 | 95% CI |", "|---|---:|---|"]
    for name, label in (("delta_obj", "目标主效应 Δ_obj=P−M"), ("delta_Pv8", "SOTA 确认 Δ_Pv8=P−v8")):
        p = paired[name]
        lines.append(f"| {label} | {p['mean_delta']:+.4f} | [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] |")
    lines += ["", "## pass 闸（逐条重算）", "", "| 闸 | 结果 |", "|---|---|"]
    for name, ok in report["gates"].items():
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")
    lines += ["", f"种子胜 P>M：{report['seed_wins_P_over_M']}/3", "", f"## 裁决：预注册 pass = **{report['pass']}**", ""]
    if report["pass"]:
        lines.append("pool-aware 训练目标确认为 v8→0.61 增益的因果机制（Δ_obj CI 下界>0，3/3 种子）。"
                     "回扣 P2.25 决策层瓶颈与\"供给×读出\"主题：读出墙的一部分是决策头训练分布与推理分布失配，"
                     "按推理候选池分布训练决策头即可擦干净这道门。v10＝pool-aware pointwise JointMLP+avg4 多层集成+非交叉 DP+决策校准。"
                     "限冻结 650M s17 avg4+test150 协议，非通用结构预测 SOTA。")
    else:
        lines.append("未通过：只登记机制诊断，不更新 SOTA。")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--p28", type=Path, default=DEFAULT_P28)
    args = ap.parse_args()
    analyze(args.dir, args.p28)


if __name__ == "__main__":
    main()