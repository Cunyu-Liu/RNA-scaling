#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

COMP = {0: {3}, 3: {0, 1}, 1: {2, 3}, 2: {1}}
ARMS = ("pointwise_pool", "listwise_pool_v9")
LENGTH_EDGES = (80, 160)
DISTANCE_EDGES = (11, 31)


def bootstrap_ci(values: list[float], seed: int = 2701, draws: int = 5000) -> list[float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(draws, array.size))
    estimates = array[indices].mean(axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def prf(pred: set[tuple[int, int]], true: set[tuple[int, int]]) -> tuple[float, float, float]:
    tp = len(pred & true)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * tp / (len(pred) + len(true)) if pred or true else 0.0
    return f1, precision, recall


def length_bin(n: int) -> int:
    return int(n >= LENGTH_EDGES[0]) + int(n >= LENGTH_EDGES[1])


def distance_bin(pair: tuple[int, int]) -> int:
    distance = abs(pair[1] - pair[0])
    return int(distance >= DISTANCE_EDGES[0]) + int(distance >= DISTANCE_EDGES[1])


def complementary(ids: list[int], pair: tuple[int, int]) -> bool:
    i, j = pair
    return ids[j] in COMP.get(ids[i], set())


def load_predictions(path: Path) -> dict[str, dict[int, dict]]:
    groups: dict[str, dict[int, dict]] = {arm: {} for arm in ARMS}
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            arm = row.get("arm")
            if arm not in groups:
                raise ValueError(f"unknown arm at line {line_number}: {arm}")
            idx = int(row["index"])
            if idx in groups[arm]:
                raise ValueError(f"duplicate {arm} index {idx}")
            for field in ("ids", "true", "pred", "candidate", "candidate_raw_scores", "f1", "precision", "recall"):
                if field not in row:
                    raise ValueError(f"missing {field} at line {line_number}")
            groups[arm][idx] = row
    for arm in ARMS:
        if not groups[arm]:
            raise ValueError(f"no rows for {arm}")
    return groups


def align(groups: dict[str, dict[int, dict]]) -> list[dict]:
    indices = sorted(groups[ARMS[0]])
    if any(sorted(groups[arm]) != indices for arm in ARMS):
        raise ValueError("arm indices differ")
    aligned = []
    for idx in indices:
        rows = {arm: groups[arm][idx] for arm in ARMS}
        reference = rows[ARMS[0]]
        for arm in ARMS[1:]:
            other = rows[arm]
            if other["ids"] != reference["ids"]:
                raise ValueError(f"ids differ at index {idx}")
            if other["true"] != reference["true"]:
                raise ValueError(f"truth differs at index {idx}")
            if other["candidate"] != reference["candidate"]:
                raise ValueError(f"candidate pool differs at index {idx}")
        aligned.append(rows)
    return aligned


def overall(rows: list[dict]) -> dict:
    result = {}
    for arm in ARMS:
        values = [row[arm] for row in rows]
        result[arm] = {
            "f1": float(np.mean([row["f1"] for row in values])),
            "precision": float(np.mean([row["precision"] for row in values])),
            "recall": float(np.mean([row["recall"] for row in values])),
        }
    return result


def paired_delta(rows: list[dict]) -> dict:
    delta = [row["listwise_pool_v9"]["f1"] - row["pointwise_pool"]["f1"] for row in rows]
    return {
        "mean": float(np.mean(delta)),
        "ci95": bootstrap_ci(delta, 2701),
        "positive_fraction": float(np.mean([value > 0 for value in delta])),
        "per_sequence": delta,
    }


def length_strata(rows: list[dict]) -> dict:
    output = {}
    for b, label in enumerate(("<80", "80-159", ">=160")):
        subset = [row for row in rows if length_bin(len(row["pointwise_pool"]["ids"])) == b]
        if not subset:
            continue
        arm_metrics = overall(subset)
        delta = [row["listwise_pool_v9"]["f1"] - row["pointwise_pool"]["f1"] for row in subset]
        output[label] = {
            "n": len(subset),
            "pointwise_f1": arm_metrics["pointwise_pool"]["f1"],
            "listwise_f1": arm_metrics["listwise_pool_v9"]["f1"],
            "delta": float(np.mean(delta)),
            "delta_ci95": bootstrap_ci(delta, 2710 + b),
        }
    return output


def micro_metrics(rows: list[dict], arm: str, pair_filter) -> dict:
    tp = pred_count = true_count = 0
    for row in rows:
        data = row[arm]
        ids = data["ids"]
        pred = {tuple(pair) for pair in data["pred"] if pair_filter(ids, tuple(pair))}
        true = {tuple(pair) for pair in data["true"] if pair_filter(ids, tuple(pair))}
        tp += len(pred & true)
        pred_count += len(pred)
        true_count += len(true)
    precision = tp / pred_count if pred_count else 0.0
    recall = tp / true_count if true_count else 0.0
    f1 = 2 * tp / (pred_count + true_count) if pred_count + true_count else 0.0
    return {"tp": tp, "pred": pred_count, "true": true_count, "precision": precision, "recall": recall, "f1": f1}


def distance_strata(rows: list[dict]) -> dict:
    output = {}
    for b, label in enumerate(("4-10", "11-30", ">30")):
        subset = [row for row in rows if any(distance_bin(tuple(pair)) == b for pair in row["pointwise_pool"]["true"] + row["pointwise_pool"]["pred"])]
        if not subset:
            continue
        pointwise = micro_metrics(subset, "pointwise_pool", lambda ids, pair: distance_bin(pair) == b)
        listwise = micro_metrics(subset, "listwise_pool_v9", lambda ids, pair: distance_bin(pair) == b)
        output[label] = {"n_sequences": len(subset), "pointwise": pointwise, "listwise": listwise, "delta_f1": listwise["f1"] - pointwise["f1"]}
    return output


def complementarity_strata(rows: list[dict]) -> dict:
    output = {}
    for label, flag in (("complementary", True), ("noncomplementary", False)):
        pointwise = micro_metrics(rows, "pointwise_pool", lambda ids, pair: complementary(ids, pair) == flag)
        listwise = micro_metrics(rows, "listwise_pool_v9", lambda ids, pair: complementary(ids, pair) == flag)
        output[label] = {"pointwise": pointwise, "listwise": listwise, "delta_f1": listwise["f1"] - pointwise["f1"]}
    return output


def candidate_diagnostics(rows: list[dict]) -> dict:
    output = {}
    for arm in ARMS:
        true_in_pool = total_true = 0
        true_percentiles = []
        pred_percentiles = []
        oracle_f1s = []
        for row in rows:
            data = row[arm]
            true = {tuple(pair) for pair in data["true"]}
            candidate = {tuple(pair) for pair in data["candidate"]}
            scores = {tuple(map(int, key.split(","))): float(value) for key, value in data["candidate_raw_scores"].items()}
            true_in_pool += len(true & candidate)
            total_true += len(true)
            oracle_f1s.append(prf(candidate, true)[0])
            if scores:
                ordered = sorted(scores.values(), reverse=True)
                for pair in true & candidate:
                    rank = 1 + sum(value > scores[pair] for value in ordered)
                    true_percentiles.append(1.0 - (rank - 1) / max(1, len(ordered) - 1))
                for pair in {tuple(pair) for pair in data["pred"]} & candidate:
                    rank = 1 + sum(value > scores[pair] for value in ordered)
                    pred_percentiles.append(1.0 - (rank - 1) / max(1, len(ordered) - 1))
        output[arm] = {
            "candidate_recall": true_in_pool / total_true if total_true else 0.0,
            "candidate_set_oracle_f1": float(np.mean(oracle_f1s)),
            "true_candidate_score_percentile": float(np.mean(true_percentiles)) if true_percentiles else float("nan"),
            "pred_candidate_score_percentile": float(np.mean(pred_percentiles)) if pred_percentiles else float("nan"),
        }
    return output


def cross_check_summary(path: Path, metrics: dict) -> None:
    if not path.exists():
        return
    summary = json.loads(path.read_text())
    for arm in ARMS:
        reported = summary["arms"][arm]["test150_k10"]
        for field in ("f1", "precision", "recall"):
            if not math.isclose(metrics[arm][field], reported[field], abs_tol=1e-9):
                raise ValueError(f"summary mismatch for {arm} {field}: {metrics[arm][field]} vs {reported[field]}")


def write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# P2.27 v9 结构化决策分析",
        "",
        "> 本报告只消费冻结后的 `solver_v9_listwise.json` 与 `predictions.jsonl`，不重新训练、不改参数。",
        "",
        "## 总体与配对效应",
        "",
        "| 指标 | pointwise-pool | listwise-pool v9 |",
        "|---|---:|---:|",
    ]
    for field, label in (("f1", "pair-F1"), ("precision", "precision"), ("recall", "recall")):
        lines.append(f"| {label} | {report['overall']['pointwise_pool'][field]:.4f} | {report['overall']['listwise_pool_v9'][field]:.4f} |")
    paired = report["paired_delta"]
    lines += [
        "",
        f"listwise − pointwise 配对 ΔF1 = **{paired['mean']:+.4f}**，95% bootstrap CI [{paired['ci95'][0]:+.4f}, {paired['ci95'][1]:+.4f}]，正效应序列比例 {paired['positive_fraction']:.3f}。",
        "",
        "## 长度分层",
        "",
        "| 长度 | n | pointwise F1 | listwise F1 | ΔF1 | 95% CI |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for label, value in report["length_strata"].items():
        lines.append(f"| {label} | {value['n']} | {value['pointwise_f1']:.4f} | {value['listwise_f1']:.4f} | {value['delta']:+.4f} | [{value['delta_ci95'][0]:+.4f}, {value['delta_ci95'][1]:+.4f}] |")
    lines += [
        "",
        "## 距离分层（micro）",
        "",
        "| 距离 | pointwise F1 | listwise F1 | ΔF1 |",
        "|---|---:|---:|---:|",
    ]
    for label, value in report["distance_strata"].items():
        lines.append(f"| {label} | {value['pointwise']['f1']:.4f} | {value['listwise']['f1']:.4f} | {value['delta_f1']:+.4f} |")
    lines += [
        "",
        "## 互补性分层（micro）",
        "",
        "| 类型 | pointwise F1 | listwise F1 | ΔF1 |",
        "|---|---:|---:|---:|",
    ]
    for label, value in report["complementarity_strata"].items():
        lines.append(f"| {label} | {value['pointwise']['f1']:.4f} | {value['listwise']['f1']:.4f} | {value['delta_f1']:+.4f} |")
    lines += [
        "",
        "## 候选与排序诊断",
        "",
        "| 指标 | pointwise-pool | listwise-pool v9 |",
        "|---|---:|---:|",
    ]
    diagnostics = report["candidate_diagnostics"]
    for field, label in (
        ("candidate_recall", "candidate recall"),
        ("candidate_set_oracle_f1", "candidate-set Oracle F1"),
        ("true_candidate_score_percentile", "true-pair score percentile"),
        ("pred_candidate_score_percentile", "pred-pair score percentile"),
    ):
        lines.append(f"| {label} | {diagnostics['pointwise_pool'][field]:.4f} | {diagnostics['listwise_pool_v9'][field]:.4f} |")
    lines += ["", "## 裁决", "", f"预注册 pass = **{report['pass']}**。", ""]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_27_solver_v9"))
    args = parser.parse_args()
    predictions_path = args.dir / "predictions.jsonl"
    summary_path = args.dir / "solver_v9_listwise.json"
    if not predictions_path.exists() or not summary_path.exists():
        raise FileNotFoundError("P2.27 outputs are incomplete; analysis refused")
    groups = load_predictions(predictions_path)
    rows = align(groups)
    metrics = overall(rows)
    cross_check_summary(summary_path, metrics)
    summary = json.loads(summary_path.read_text())
    report = {
        "protocol": "P2.27 frozen-output paired error analysis; no retraining or parameter changes",
        "n_sequences": len(rows),
        "overall": metrics,
        "paired_delta": paired_delta(rows),
        "length_strata": length_strata(rows),
        "distance_strata": distance_strata(rows),
        "complementarity_strata": complementarity_strata(rows),
        "candidate_diagnostics": candidate_diagnostics(rows),
        "pass": summary.get("pass"),
    }
    (args.dir / "p2_27_analysis.json").write_text(json.dumps(report, indent=1))
    write_markdown(args.dir / "p2_27_analysis.md", report)
    print(json.dumps({"n": len(rows), "overall": metrics, "paired_delta": report["paired_delta"]["mean"], "pass": report["pass"]}, indent=1))


if __name__ == "__main__":
    main()
