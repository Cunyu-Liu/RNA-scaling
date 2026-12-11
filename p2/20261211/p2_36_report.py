#!/usr/bin/env python3
from __future__ import annotations

"""P2.36 独立校验器：只读冻结产物（summary/predictions/freeze/provenance/checkpoints），
不重训、不改参数、不改摘要数值。本地可运行（仅 numpy/json/hashlib，不 import pyarrow/torch）。
校验协议旗标、freeze 一致性、候选臂 validation 选择、逐行指标重算、聚合重算、
配对 Δ 与 CI 重算（固定种子）、复现闸对照 P2.32 登记值、pred⊆候选池、门重算。
输出 p2_36_report.json / p2_36_report.md（pass = **True/False**）。任何失败 n_fail>0。
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_36_solver_v11"
P32 = ROOT / "补证_P2_20261125/results/P2_32_objective_attribution/summary.json"
P28 = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark/summary.json"
SEEDS = [2701, 2702, 2703]
ARMS = ["R1K10", "R2K10", "R1K20", "R2K20"]
CAND_ARMS = ["R2K10", "R1K20", "R2K20"]
ARM_K = {"R1K10": 10, "R2K10": 10, "R1K20": 20, "R2K20": 20}
METRICS = ("f1", "precision", "recall")
CI_SEEDS = {"delta_self10": 3601, "delta_K20": 3602, "delta_self20": 3603, "delta_cand": 3604}
CONTRASTS = {"delta_self10": ("R2K10", "R1K10"), "delta_K20": ("R1K20", "R1K10"),
             "delta_self20": ("R2K20", "R1K20")}
GATE_NAMES = ["repro_R1K10_all_seeds", "cand_f1_ge_R1K10_plus_margin", "delta_cand_ci_lower_gt_0",
              "cand_precision_ge_R1K10_minus_margin", "cand_recall_ge_R1K10_minus_margin",
              "seed_wins_cand_ge_2of3"]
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
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def pool_signature(pools):
    payload = json.dumps([sorted(pool) for pool in pools]).encode()
    return hashlib.sha256(payload).hexdigest()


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
    cand = summary.get("candidate_arm")
    ck("candidate_in_cand_arms", cand in CAND_ARMS, cand)
    ck("freeze_sha", prov.get("freeze_manifest_sha256") == sha256_file(SRC / "freeze_manifest.json"))
    ck("freeze_candidate", freeze.get("candidate_arm") == cand)
    ck("prov_pass", prov.get("pass") == summary.get("pass"))
    ck("prov_candidate", prov.get("candidate_arm") == cand)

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

    val_f1 = {a: float(np.mean([summary["models"][f"{a}_seed{s}"]["val_metrics"]["f1"] for s in SEEDS])) for a in CAND_ARMS}
    expected_cand = max(CAND_ARMS, key=lambda a: val_f1[a])
    ck("candidate_by_val", cand == expected_cand, f"{cand} vs {expected_cand}")
    for a in CAND_ARMS:
        ck(f"val_f1_register_{a}", abs(summary["candidate_val_f1"][a] - val_f1[a]) <= TOL)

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
                if arm == "R1K10" and s == SEEDS[0]:
                    if ids_ref is None:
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
            ck(f"agg_per_seed_{arm}_{k}", all(abs(a - b) <= TOL for a, b in zip(agg["per_seed"], seed_means)))

    seedmean = {arm: [float(np.mean([per_seq[arm][s]["f1"][i] for s in SEEDS])) for i in range(150)] for arm in ARMS}
    contrasts = dict(CONTRASTS)
    contrasts["delta_cand"] = (cand, "R1K10")
    for name, (a, b) in contrasts.items():
        deltas = [seedmean[a][i] - seedmean[b][i] for i in range(150)]
        reg = summary["paired_bootstrap_test150"][name]
        ck(f"delta_mean_{name}", abs(reg["mean_delta"] - float(np.mean(deltas))) <= TOL)
        ci = paired_ci(deltas, CI_SEEDS[name], summary["draws"])
        ck(f"delta_ci_{name}", all(abs(x - y) <= 1e-9 for x, y in zip(reg["ci95"], ci)), f"{reg['ci95']} vs {ci}")
        ck(f"ci_finite_{name}", all(math.isfinite(x) and -1 <= x <= 1 for x in reg["ci95"]) and reg["ci95"][0] <= reg["ci95"][1])

    p32 = json.loads(P32.read_text())
    for s in SEEDS:
        ref = p32["per_seed_test150"]["poolaware"][str(s)]["f1"]
        got = summary["per_seed_test150"]["R1K10"][str(s)]["f1"]
        ck(f"repro_p32_seed{s}", abs(ref - got) <= 0.001, f"{got} vs {ref}")
        ck(f"repro_register_seed{s}", abs(summary["p32_reference"]["per_seed"][str(s)] - ref) <= TOL)
    p28_sha = sha256_file(P28)
    ck("p28_summary_sha", prov["frozen_inputs"]["p28_summary_sha256"] == p28_sha)
    ck("p32_summary_sha", prov["frozen_inputs"]["p32_summary_sha256"] == sha256_file(P32))

    for arm in ARMS:
        for s in SEEDS:
            pools = [{tuple(p) for p in by[(arm, s)][i]["candidate"]} for i in range(150)]
            ck(f"test_pool_sig_{arm}_{s}", freeze["pool_signatures"]["test"][f"{arm}_seed{s}"] == pool_signature(pools))

    sec = summary.get("secondary_descriptive", {})
    for key in ("R1K10_selfpool", "R2K10_teacherpool", "R2K20_teacherpool"):
        ck(f"secondary_{key}", key in sec and len(sec[key]) == 3)

    gates = {}
    base = summary["aggregate_test150"]["R1K10"]
    ca = summary["aggregate_test150"][cand]
    gates["repro_R1K10_all_seeds"] = all(abs(summary["per_seed_test150"]["R1K10"][str(s)]["f1"] - p32["per_seed_test150"]["poolaware"][str(s)]["f1"]) <= 0.001 for s in SEEDS)
    gates["cand_f1_ge_R1K10_plus_margin"] = ca["f1"]["mean"] >= base["f1"]["mean"] + 0.01
    gates["delta_cand_ci_lower_gt_0"] = summary["paired_bootstrap_test150"]["delta_cand"]["ci95"][0] > 0
    gates["cand_precision_ge_R1K10_minus_margin"] = ca["precision"]["mean"] >= base["precision"]["mean"] - 0.02
    gates["cand_recall_ge_R1K10_minus_margin"] = ca["recall"]["mean"] >= base["recall"]["mean"] - 0.02
    wins = sum(1 for s in SEEDS if summary["per_seed_test150"][cand][str(s)]["f1"] > summary["per_seed_test150"]["R1K10"][str(s)]["f1"])
    gates["seed_wins_cand_ge_2of3"] = wins >= 2
    ck("gate_set", set(summary["gates"]) == set(GATE_NAMES))
    for g in GATE_NAMES:
        ck(f"gate_recompute_{g}", summary["gates"][g] == gates[g], f"{summary['gates'][g]} vs {gates[g]}")
    ck("pass_recompute", summary["pass"] == all(gates.values()))
    ck("seed_wins_register", summary["seed_wins_cand_over_R1K10"] == wins)

    n_fail = sum(1 for c in checks if not c["ok"])
    report = {
        "pass": n_fail == 0 and summary["pass"] is True,
        "verification_pass": n_fail == 0,
        "prereg_pass": summary["pass"],
        "n_checks": len(checks), "n_fail": n_fail,
        "candidate_arm": cand,
        "aggregate_test150": summary["aggregate_test150"],
        "paired_bootstrap_test150": summary["paired_bootstrap_test150"],
        "v8_reference": summary["v8_reference"],
        "gates": gates,
        "checks": checks,
    }
    (SRC / "p2_36_report.json").write_text(json.dumps(report, indent=1))
    lines = ["# P2.36 独立校验报告", "",
             f"- pass = **{report['pass']}**（verification_pass={report['verification_pass']}, prereg_pass={report['prereg_pass']}）",
             f"- checks: {len(checks)}, fail: {n_fail}",
             f"- candidate arm: {cand}（validation 选择）",
             f"- R1K10 (v10 复现): {summary['aggregate_test150']['R1K10']['f1']['mean']:.4f}",
             f"- candidate test150 F1: {ca['f1']['mean']:.4f}±{ca['f1']['sd']:.4f}", ""]
    for name in contrasts:
        p = summary["paired_bootstrap_test150"][name]
        lines.append(f"- {name}: {p['mean_delta']:+.4f} CI[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}]")
    lines += ["", "## gates", ""]
    for g in GATE_NAMES:
        lines.append(f"- {g}: {gates[g]}")
    if n_fail:
        lines += ["", "## failures", ""]
        lines += [f"- {c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    (SRC / "p2_36_report.md").write_text("\n".join(lines) + "\n")
    print(f"P2_36_REPORT n_checks={len(checks)} n_fail={n_fail} verification_pass={n_fail == 0} prereg_pass={summary['pass']}")
    if n_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()