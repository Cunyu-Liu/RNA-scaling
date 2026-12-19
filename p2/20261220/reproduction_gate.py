#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results_reproduction_gate"
P258 = ROOT / "p2/20261211/results_p258_focal_stack"
GIGA_CACHE = OUT / "giga_solver_cache"
GIGA_SUMMARY = OUT / "giga_summary"
SEEDS = (2701, 2702, 2703)
ARMS = ("FTv15", "FT20Fstack")
DATASETS = (
    "archiveii",
    "testsetb",
    "rfam_temporal",
    "bprna_ts0",
    "pdb_ts1",
    "pdb_ts2",
    "pdb_ts3",
    "pdb_ts_hard",
)
GIGA_ARMS = (
    "baseline_frozen",
    "K10+GC",
    "K20+GC",
    "K20+GC+MEA",
    "K20_MFE_no_stack",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def pair_metrics(true, pred):
    t = {tuple(x) for x in true}
    p = {tuple(x) for x in pred}
    tp = len(t & p)
    fp = len(p - t)
    fn = len(t - p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f1, precision, recall


def macro_metrics(rows):
    vals = np.asarray([pair_metrics(r["true"], r["pred"]) for r in rows], dtype=float)
    return {
        "f1": float(vals[:, 0].mean()),
        "precision": float(vals[:, 1].mean()),
        "recall": float(vals[:, 2].mean()),
    }


def bootstrap_ci(values, draws=2000, seed=20261220):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def close(a, b, tol=1e-12):
    return math.isfinite(float(a)) and abs(float(a) - float(b)) <= tol


def audit_p258():
    summary_path = P258 / "summary.json"
    pred_path = P258 / "predictions.jsonl"
    summary = load_json(summary_path)
    rows = [json.loads(line) for line in pred_path.read_text().splitlines() if line.strip()]
    checks = []
    per_arm_seed = {}
    sequence_f1 = {}

    for arm in ARMS:
        per_arm_seed[arm] = {}
        sequence_f1[arm] = {}
        for seed in SEEDS:
            rs = [r for r in rows if r["arm"] == arm and int(r["seed"]) == seed]
            indices = [int(r["index"]) for r in rs]
            checks.append((f"p258:{arm}:{seed}:n150", len(rs) == 150))
            checks.append((f"p258:{arm}:{seed}:unique150", sorted(indices) == list(range(150))))
            got = macro_metrics(rs)
            stored = summary["per_seed_test150"][arm][str(seed)]
            for metric in ("f1", "precision", "recall"):
                checks.append((f"p258:{arm}:{seed}:{metric}", close(got[metric], stored[metric])))
            per_arm_seed[arm][seed] = got
            sequence_f1[arm][seed] = np.asarray(
                [pair_metrics(r["true"], r["pred"])[0] for r in sorted(rs, key=lambda z: int(z["index"]))],
                dtype=float,
            )

    for arm in ARMS:
        for metric in ("f1", "precision", "recall"):
            vals = [per_arm_seed[arm][s][metric] for s in SEEDS]
            stored = summary["aggregate_test150"][arm][metric]
            checks.append((f"p258:{arm}:mean:{metric}", close(float(np.mean(vals)), stored["mean"])))
            checks.append((f"p258:{arm}:sd:{metric}", close(float(np.std(vals, ddof=1)), stored["sd"])))

    truth_by_index = {}
    for r in rows:
        key = int(r["index"])
        truth = sorted(tuple(x) for x in r["true"])
        if key in truth_by_index:
            checks.append((f"p258:truth_consistency:{key}", truth_by_index[key] == truth))
        else:
            truth_by_index[key] = truth

    deltas = []
    for seed in SEEDS:
        deltas.append(sequence_f1["FT20Fstack"][seed] - sequence_f1["FTv15"][seed])
    paired = np.concatenate(deltas)
    stored_delta = summary["paired_bootstrap_test150"]["delta_FT20Fstack_FTv15"]
    checks.append(("p258:paired_delta_mean", close(float(paired.mean()), stored_delta["mean_delta"])))
    paired_ci = bootstrap_ci(paired)

    return {
        "input_sha256": {str(summary_path.relative_to(ROOT)): sha256(summary_path), str(pred_path.relative_to(ROOT)): sha256(pred_path)},
        "n_rows": len(rows),
        "per_arm_seed": per_arm_seed,
        "paired_delta_v16_minus_v15": {
            "mean": float(paired.mean()),
            "ci95_reproduced": paired_ci,
            "ci95_stored": stored_delta["ci95"],
            "n_pairs": int(len(paired)),
            "bootstrap_draws": 2000,
            "bootstrap_seed": 20261220,
        },
        "checks": checks,
    }


def audit_giga():
    summary = load_json(GIGA_SUMMARY / "summary.json")
    checks = []
    per_dataset = {}
    macro = {}

    for ds in DATASETS:
        cache_path = GIGA_CACHE / f"{ds}.json"
        summary_path = GIGA_SUMMARY / f"{ds}.json"
        cache = load_json(cache_path)
        ds_summary = load_json(summary_path)
        n = int(ds_summary["n_records"])
        per_dataset[ds] = {}
        for arm in GIGA_ARMS:
            c = cache[arm]
            seed_means = []
            for seed in SEEDS:
                vals = np.asarray(c["per_sequence_f1"][str(seed)], dtype=float)
                seed_means.append(float(vals.mean()))
                checks.append((f"giga:{ds}:{arm}:{seed}:n", len(vals) == n))
                checks.append((f"giga:{ds}:{arm}:{seed}:finite", bool(np.isfinite(vals).all())))
                checks.append((f"giga:{ds}:{arm}:{seed}:range", bool(((vals >= 0) & (vals <= 1)).all())))
                stored_seed = ds_summary["solvers"][arm]["per_seed"][str(seed)]["f1"]
                checks.append((f"giga:{ds}:{arm}:{seed}:mean", close(float(vals.mean()), stored_seed)))
            mean = float(np.mean(seed_means))
            sd = float(np.std(seed_means, ddof=1))
            checks.append((f"giga:{ds}:{arm}:cache_mean", close(mean, c["mean"])))
            checks.append((f"giga:{ds}:{arm}:cache_sd", close(sd, c["sd"])))
            stored_solver = summary["datasets"][ds][arm]["S2_bilinear_DP"]["solver_mean"]
            checks.append((f"giga:{ds}:{arm}:summary_solver_mean", close(mean, stored_solver)))
            per_dataset[ds][arm] = {"mean": mean, "sd": sd, "n": n}

    for arm in GIGA_ARMS:
        vals = [per_dataset[ds][arm]["mean"] for ds in DATASETS]
        macro[arm] = float(np.mean(vals))

    k20 = np.asarray([per_dataset[ds]["K20+GC"]["mean"] for ds in DATASETS])
    baseline = np.asarray([per_dataset[ds]["baseline_frozen"]["mean"] for ds in DATASETS])
    mea = np.asarray([per_dataset[ds]["K20+GC+MEA"]["mean"] for ds in DATASETS])
    macro_delta_ci = bootstrap_ci(k20 - baseline)
    mea_delta_ci = bootstrap_ci(mea - baseline)

    return {
        "input_sha256": {
            str((GIGA_SUMMARY / "summary.json").relative_to(ROOT)): sha256(GIGA_SUMMARY / "summary.json"),
            **{str((GIGA_CACHE / f"{ds}.json").relative_to(ROOT)): sha256(GIGA_CACHE / f"{ds}.json") for ds in DATASETS},
        },
        "datasets": per_dataset,
        "macro_mean": macro,
        "macro_delta_k20_gc_minus_baseline": {
            "mean": float((k20 - baseline).mean()),
            "ci95_reproduced": macro_delta_ci,
            "n_datasets": len(DATASETS),
            "bootstrap_draws": 2000,
            "bootstrap_seed": 20261220,
        },
        "macro_delta_mea_minus_baseline": {
            "mean": float((mea - baseline).mean()),
            "ci95_reproduced": mea_delta_ci,
            "n_datasets": len(DATASETS),
            "bootstrap_draws": 2000,
            "bootstrap_seed": 20261220,
        },
        "checks": checks,
    }


def write_report(report):
    all_checks = report["p258"]["checks"] + report["giga"]["checks"]
    failed = [name for name, ok in all_checks if not ok]
    report["summary"] = {
        "n_checks": len(all_checks),
        "n_pass": len(all_checks) - len(failed),
        "n_fail": len(failed),
        "failed": failed,
        "pass": not failed,
        "scope": "Frozen-artifact metric reproduction; no retraining, no re-encoding, no test-set parameter selection.",
        "not_independently_recomputed": [
            "Sequence-level zero overlap between bpRNA test150 and bpRNA-TS0; the frozen aggregates used here do not retain sequence IDs.",
            "Validation-only calibration sensitivity to val[:25] versus full validation; calibration predictions are not part of the frozen aggregates used here.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reproduction_gate.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    p = report["p258"]["paired_delta_v16_minus_v15"]
    g = report["giga"]
    lines = [
        "# Test150 / corrected-giga reproduction gate",
        "",
        f"- Status: {'PASS' if report['summary']['pass'] else 'FAIL'}",
        f"- Checks: {report['summary']['n_pass']}/{report['summary']['n_checks']}",
        "- Scope: frozen predictions and frozen per-sequence F1 caches only; no retraining or re-encoding.",
        "",
        "## RNA-Sc v15/v16",
        "",
        f"- v15 macro-F1: {np.mean([report['p258']['per_arm_seed']['FTv15'][s]['f1'] for s in SEEDS]):.10f}",
        f"- v16 macro-F1: {np.mean([report['p258']['per_arm_seed']['FT20Fstack'][s]['f1'] for s in SEEDS]):.10f}",
        f"- v16−v15 paired Δ: {p['mean']:+.10f}, reproduced 95% CI [{p['ci95_reproduced'][0]:+.10f}, {p['ci95_reproduced'][1]:+.10f}]",
        f"- Stored CI: [{p['ci95_stored'][0]:+.10f}, {p['ci95_stored'][1]:+.10f}]",
        "",
        "## Corrected RiNALMo-giga, eight datasets",
        "",
        f"- K20+GC macro-F1: {g['macro_mean']['K20+GC']:.10f}",
        f"- Baseline macro-F1: {g['macro_mean']['baseline_frozen']:.10f}",
        f"- K20+GC−baseline: {g['macro_delta_k20_gc_minus_baseline']['mean']:+.10f}, reproduced 95% CI [{g['macro_delta_k20_gc_minus_baseline']['ci95_reproduced'][0]:+.10f}, {g['macro_delta_k20_gc_minus_baseline']['ci95_reproduced'][1]:+.10f}]",
        f"- MEA−baseline: {g['macro_delta_mea_minus_baseline']['mean']:+.10f}, reproduced 95% CI [{g['macro_delta_mea_minus_baseline']['ci95_reproduced'][0]:+.10f}, {g['macro_delta_mea_minus_baseline']['ci95_reproduced'][1]:+.10f}]",
        "",
        "## Remaining gates",
        "",
        "- Sequence-ID zero-overlap check requires the original parsed records and split manifest.",
        "- val[:25] versus full-validation calibration sensitivity requires frozen calibration predictions.",
    ]
    (OUT / "reproduction_gate.md").write_text("\n".join(lines) + "\n")
    if failed:
        raise SystemExit(f"reproduction gate failed: {failed}")


def main():
    report = {"p258": audit_p258(), "giga": audit_giga()}
    write_report(report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
