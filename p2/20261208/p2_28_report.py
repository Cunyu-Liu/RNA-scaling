#!/usr/bin/env python3
from __future__ import annotations

"""P2.28 result consumer: fail-closed validation + report.

Consumes only the frozen outputs of p2_28_solver_benchmark.py
(summary.json / provenance.json / predictions.jsonl / freeze_manifest.json).
Never trains, never touches the GPU, never re-evaluates test, never edits the
summary numbers. Metric functions are exact local replicas of
p2_25/p2_15/p2_28 so this script runs on CPU without importing the remote
torch modules. Any failed gate raises before any report file is written.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
DEFAULT_DIR = BASE / "results" / "P2_28_solver_benchmark"

ARM_ORDER = [
    "S0_linear_position_probe",
    "S1_bilinear_greedy",
    "S2_bilinear_DP",
    "v2_xattn_hardcomp_DP",
    "v3_full",
    "v3_minus_softcomp",
    "v3_minus_multilayer_L15",
    "v3_minus_distance",
    "v3_minus_threshold0",
    "v7_jointmlp_armB_frozen",
    "v8_calibrated_frozen",
]
METRICS = ("f1", "precision", "recall", "paired_position_f1", "pos_f1_macro")
FROZEN_ARMS = ("v7_jointmlp_armB_frozen", "v8_calibrated_frozen")
SHARED_BILINEAR_ARMS = (
    "S1_bilinear_greedy",
    "S2_bilinear_DP",
    "v3_full",
    "v3_minus_softcomp",
    "v3_minus_threshold0",
)
ABLATION_ARMS = (
    "v3_minus_softcomp",
    "v3_minus_multilayer_L15",
    "v3_minus_distance",
    "v3_minus_threshold0",
)
SPLIT_SEED = 17
INIT_SEED = 2801
EPOCHS = 3
N_TRAIN, N_VAL, N_TEST = 900, 100, 150
K_POOL = 10
V7_TOL = 0.01
TOL = 1e-9
DELTA_SEED = 2828
DELTA_DRAWS = 2000


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_pairs(pairs) -> set[tuple[int, int]]:
    return {tuple(sorted((int(i), int(j)))) for i, j in pairs if i != j}


def prf(pred: set[tuple[int, int]], true: set[tuple[int, int]]) -> tuple[float, float, float]:
    tp = len(pred & true)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * tp / (len(pred) + len(true)) if pred or true else 0.0
    return f1, precision, recall


def paired_position_f1(pred: set[tuple[int, int]], n: int, true: set[tuple[int, int]]) -> float:
    pp = np.zeros(n, dtype=bool)
    tt = np.zeros(n, dtype=bool)
    for i, j in pred:
        pp[i] = True
        pp[j] = True
    for i, j in true:
        tt[i] = True
        tt[j] = True
    tp = int((pp & tt).sum())
    fp = int((pp & ~tt).sum())
    fn = int((~pp & tt).sum())
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def pos_f1_macro(pred: set[tuple[int, int]], n: int, true: set[tuple[int, int]]) -> float:
    pp = np.zeros(n)
    tt = np.zeros(n)
    for i, j in pred:
        pp[i] = 1
        pp[j] = 1
    for i, j in true:
        tt[i] = 1
        tt[j] = 1
    tp = ((pp == 1) & (tt == 1)).sum()
    fp = ((pp == 1) & (tt == 0)).sum()
    fn = ((pp == 0) & (tt == 1)).sum()
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    tn = ((pp == 0) & (tt == 0)).sum()
    fpn = ((pp == 0) & (tt == 1)).sum()
    fnn = ((pp == 1) & (tt == 0)).sum()
    f1n = 2 * tn / (2 * tn + fpn + fnn) if (2 * tn + fpn + fnn) else 0.0
    return float((f1p + f1n) / 2)


def row_metrics(pred: set[tuple[int, int]], n: int, true: set[tuple[int, int]]) -> dict[str, float]:
    f1, precision, recall = prf(pred, true)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "paired_position_f1": paired_position_f1(pred, n, true),
        "pos_f1_macro": pos_f1_macro(pred, n, true),
    }


def bootstrap_ci(values: list[float], seed: int, draws: int = DELTA_DRAWS) -> list[float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(array), size=(draws, len(array)))
    estimates = array[indices].mean(axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def load_json(path: Path) -> dict:
    require(path.exists(), f"required input missing: {path}")
    return json.loads(path.read_text())


def load_predictions(path: Path, n_test: int) -> dict[str, dict[int, dict]]:
    require(path.exists(), f"required input missing: {path}")
    groups: dict[str, dict[int, dict]] = {arm: {} for arm in ARM_ORDER}
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            arm = row.get("arm")
            require(arm in groups, f"unknown arm at line {line_number}: {arm}")
            idx = row["index"]
            require(isinstance(idx, int) and 0 <= idx < n_test, f"index out of range at line {line_number}: {idx}")
            require(idx not in groups[arm], f"duplicate {arm} index {idx}")
            for field in ("n", "ids", "true", "pred", *METRICS):
                require(field in row, f"missing {field} at line {line_number}")
            groups[arm][idx] = row
    for arm in ARM_ORDER:
        require(sorted(groups[arm]) == list(range(n_test)), f"{arm}: expected exactly {n_test} sequences 0..{n_test - 1}, got {len(groups[arm])}")
    return groups


def check_rows(groups: dict[str, dict[int, dict]], n_test: int) -> dict[str, dict[str, list[float]]]:
    per_seq: dict[str, dict[str, list[float]]] = {arm: {key: [] for key in METRICS} for arm in ARM_ORDER}
    for idx in range(n_test):
        reference = groups[ARM_ORDER[0]][idx]
        for arm in ARM_ORDER:
            row = groups[arm][idx]
            require(row["ids"] == reference["ids"], f"ids differ across arms at index {idx} ({arm})")
            require(row["true"] == reference["true"], f"truth differs across arms at index {idx} ({arm})")
            n = row["n"]
            require(n == len(row["ids"]), f"{arm} index {idx}: n != len(ids)")
            true = normalize_pairs(row["true"])
            pred = normalize_pairs(row["pred"])
            require(len(pred) == len(row["pred"]), f"{arm} index {idx}: duplicate/unnormalized pred pairs")
            for i, j in pred:
                require(0 <= i < j < n and j - i >= 4, f"{arm} index {idx}: illegal pred pair {(i, j)}")
            if arm == "v8_calibrated_frozen":
                require("candidate" in row, f"v8 index {idx}: missing K10 candidate pool")
                pool = normalize_pairs(row["candidate"])
                require(pred <= pool, f"v8 index {idx}: pred not subset of K10 candidate pool")
                for i, j in pool:
                    require(0 <= i < j < n and j - i >= 4, f"v8 index {idx}: illegal candidate pair {(i, j)}")
            else:
                require("candidate" not in row, f"{arm} index {idx}: unexpected candidate field (K10 pool is v8-only)")
            recomputed = row_metrics(pred, n, true)
            for key in METRICS:
                require(math.isfinite(row[key]), f"{arm} index {idx}: non-finite stored {key}")
                require(math.isclose(recomputed[key], row[key], abs_tol=TOL), f"{arm} index {idx}: stored {key}={row[key]} != recomputed {recomputed[key]}")
                per_seq[arm][key].append(recomputed[key])
    return per_seq


def check_ci(block: dict, where: str) -> None:
    for key in METRICS:
        require(key in block, f"{where}: missing metric {key}")
        value = block[key]
        require(math.isfinite(value) and 0.0 <= value <= 1.0, f"{where}: {key}={value} not finite in [0,1]")
        ci = block.get(key + "_ci95")
        require(isinstance(ci, list) and len(ci) == 2, f"{where}: missing {key}_ci95")
        lo, hi = ci
        require(math.isfinite(lo) and math.isfinite(hi), f"{where}: non-finite CI for {key}: {ci}")
        require(0.0 <= lo <= hi <= 1.0, f"{where}: CI out of order/bounds for {key}: {ci}")


def check_summary_against_predictions(summary: dict, per_seq: dict[str, dict[str, list[float]]]) -> None:
    for arm in ARM_ORDER:
        block = summary["arms"][arm]["test150"]
        for key in METRICS:
            mean = float(np.mean(per_seq[arm][key]))
            require(math.isclose(mean, block[key], abs_tol=TOL), f"{arm}: summary test150 {key}={block[key]} != predictions mean {mean}")


def check_freeze(summary: dict, provenance: dict, freeze: dict, freeze_path: Path, smoke: bool) -> None:
    require(freeze.get("protocol") == "P2.28", "freeze manifest protocol != P2.28")
    require(freeze.get("split_seed") == SPLIT_SEED, "freeze split_seed != 17")
    require(freeze.get("init_seed") == INIT_SEED, "freeze init_seed != 2801")
    require(freeze.get("epochs") == EPOCHS, "freeze epochs != 3")
    require(freeze.get("thr_grid") == summary["training_protocol"]["thr_grid"], "freeze thr_grid != summary thr_grid")
    require(sorted(freeze.get("arms", {})) == sorted(ARM_ORDER), "freeze manifest arms != 11-arm set")
    prov_sha = provenance.get("freeze_manifest_sha256")
    require(prov_sha == sha256_file(freeze_path), "provenance freeze_manifest_sha256 does not match freeze_manifest.json bytes")
    sizes = {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}
    if not smoke:
        for split, sig in provenance["split"]["signatures"].items():
            require(sig["n"] == sizes[split], f"provenance split {split} n={sig['n']} != {sizes[split]}")
    for split, sig in freeze["splits"].items():
        require(sig == provenance["split"]["signatures"][split]["sha256"], f"freeze split signature mismatch for {split}")
    for arm in ARM_ORDER:
        spec = summary["arms"][arm]
        frozen_arm = freeze["arms"][arm]
        prov_arm = provenance["arms"][arm]
        decision = spec["decision"]
        for field in ("decoder", "threshold", "params"):
            require(frozen_arm[field] == decision[field], f"{arm}: freeze {field} != summary decision {field}")
        for field in ("threshold", "params"):
            require(prov_arm[field] == decision[field], f"{arm}: provenance {field} != summary decision {field}")
        best_epoch = spec["training"].get("best_epoch") if spec["training"] else None
        require(frozen_arm["best_epoch"] == best_epoch, f"{arm}: freeze best_epoch != summary best_epoch")
        require(prov_arm["best_epoch"] == best_epoch, f"{arm}: provenance best_epoch != summary best_epoch")


def check_provenance(summary: dict, provenance: dict, smoke: bool) -> None:
    require(provenance.get("protocol") == "P2.28", "provenance protocol != P2.28")
    require(provenance.get("smoke") == summary.get("smoke"), "provenance smoke flag != summary smoke flag")
    require(provenance["representation"]["encoder_weight_sha256"] == summary["representation"]["encoder_weight_sha256"], "encoder weight sha mismatch between provenance and summary")
    require(provenance["split"]["seed"] == SPLIT_SEED, "provenance split seed != 17")
    checkpoints = {}
    for arm in ARM_ORDER:
        sha = provenance["arms"][arm]["checkpoint_sha256"]
        if arm in FROZEN_ARMS:
            require(sha is None, f"{arm}: frozen reuse arm must not carry a new checkpoint sha")
        else:
            require(isinstance(sha, str) and len(sha) == 64, f"{arm}: missing newly trained checkpoint sha256")
            checkpoints[arm] = sha
    shared = {checkpoints[arm] for arm in SHARED_BILINEAR_ARMS}
    require(len(shared) == 1, "S1/S2/v3_full/v3_minus_softcomp/v3_minus_threshold0 must share one bilinear_avg4 checkpoint")
    others = [checkpoints[a] for a in ("S0_linear_position_probe", "v2_xattn_hardcomp_DP", "v3_minus_multilayer_L15", "v3_minus_distance")]
    require(len(set(others)) == 4 and not (set(others) & shared), "distinct scorers must have distinct checkpoint hashes")
    if not smoke:
        for key in ("v7_checkpoint", "v7_json", "v8_json"):
            entry = provenance["frozen_inputs"][key]
            require(isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64, f"frozen input {key} missing sha256")


def check_categories_and_ranking(summary: dict) -> list[str]:
    for arm in ARM_ORDER:
        spec = summary["arms"][arm]
        if arm == "S0_linear_position_probe":
            require(spec["category"] == "constructive_lower_bound" and spec["deployable"] is False, "S0 must be a constructive lower bound, not deployable")
        else:
            require(spec["category"] == "deployable" and spec["deployable"] is True, f"{arm} must be deployable")
        if arm in FROZEN_ARMS:
            require("frozen_from" in (spec["training"] or {}), f"{arm}: frozen reuse arm missing frozen_from")
            require(str(spec["decision"]["selected_on"]).startswith("frozen"), f"{arm}: selection must be frozen, not validation")
    require("P2_24" in summary["arms"]["v7_jointmlp_armB_frozen"]["training"]["frozen_from"], "v7 frozen_from must point at P2.24")
    require("P2_26" in summary["arms"]["v8_calibrated_frozen"]["training"]["frozen_from"], "v8 frozen_from must point at P2.26")
    v8 = summary["arms"]["v8_calibrated_frozen"]["decision"]
    require(v8["decoder"] == "dp_nomask" and v8["threshold"] is None and isinstance(v8["params"], dict), "v8 must be the frozen calibrated dp_nomask decision")
    expected = sorted(
        [arm for arm in ARM_ORDER if summary["arms"][arm]["deployable"]],
        key=lambda arm: (summary["arms"][arm]["test150"]["f1"], summary["arms"][arm]["test150"]["precision"]),
        reverse=True,
    )
    ranking = summary["deployable_ranking"]
    require(ranking == expected, f"deployable_ranking mismatch: {ranking} vs recomputed {expected}")
    require("S0_linear_position_probe" not in ranking, "S0 must not appear in the deployable ranking")
    oracle = summary["oracle_by_construction"]
    for key in ("pair_f1", "precision", "recall"):
        require(oracle[key] == 1.0, f"oracle_by_construction {key} != 1.0")
    return ranking


def check_equivalence(summary: dict, groups: dict[str, dict[int, dict]], n_test: int) -> None:
    for idx in range(n_test):
        a = groups["S2_bilinear_DP"][idx]
        b = groups["v3_minus_softcomp"][idx]
        require(normalize_pairs(a["pred"]) == normalize_pairs(b["pred"]), f"S2 vs v3_minus_softcomp predictions differ at index {idx}")
    for key in METRICS:
        require(math.isclose(summary["arms"]["S2_bilinear_DP"]["test150"][key], summary["arms"]["v3_minus_softcomp"]["test150"][key], abs_tol=TOL), f"S2 vs v3_minus_softcomp test150 {key} differs")
    require(summary["arms"]["S2_bilinear_DP"]["decision"]["threshold"] == summary["arms"]["v3_minus_softcomp"]["decision"]["threshold"], "S2 vs v3_minus_softcomp threshold differs")


def check_v7_reproduction(summary: dict, smoke: bool) -> dict | None:
    repro = summary.get("v7_reproduction")
    if smoke:
        require(repro is None, "smoke summary must not carry a v7 reproduction gate")
        return None
    require(isinstance(repro, dict), "real run summary missing v7_reproduction gate")
    stored, reproduced, delta = float(repro["stored_f1"]), float(repro["reproduced_f1"]), float(repro["delta"])
    require(math.isfinite(stored) and math.isfinite(reproduced) and math.isfinite(delta), "v7 reproduction values non-finite")
    require(math.isclose(delta, reproduced - stored, abs_tol=TOL), "v7 reproduction delta inconsistent")
    require(math.isclose(reproduced, summary["arms"]["v7_jointmlp_armB_frozen"]["test150"]["f1"], abs_tol=TOL), "v7 reproduced f1 != summary v7 test150 f1")
    require(abs(delta) <= V7_TOL, f"v7 reproduction gate failed: |delta|={abs(delta)} > {V7_TOL}")
    return repro


def check_protocol_flags(summary: dict, smoke: bool) -> None:
    require(summary.get("smoke") is smoke, f"summary smoke flag {summary.get('smoke')} != expected {smoke}")
    split = summary["split"]
    require(split["seed"] == SPLIT_SEED, "summary split seed != 17")
    if not smoke:
        require((split["n_train"], split["n_val"], split["n_test"]) == (N_TRAIN, N_VAL, N_TEST), f"summary split sizes != 900/100/150: {split}")
    protocol = summary["training_protocol"]
    require(protocol["init_seed"] == INIT_SEED and protocol["epochs"] == EPOCHS, "summary training protocol seeds/epochs mismatch")
    gates = summary["gates"]
    for key in ("validation_only_selection", "freeze_before_test", "test_evaluated_once"):
        require(gates[key] is True, f"summary gate {key} is not True")
    require(gates["gpu_required"] is (not smoke), "summary gpu_required flag inconsistent with smoke flag")


def ablation_deltas(per_seq: dict[str, dict[str, list[float]]]) -> list[dict]:
    base = per_seq["v3_full"]["f1"]
    rows = []
    for offset, arm in enumerate(ABLATION_ARMS):
        delta = [a - b for a, b in zip(per_seq[arm]["f1"], base)]
        rows.append({"arm": arm, "delta_f1": float(np.mean(delta)), "ci95": bootstrap_ci(delta, DELTA_SEED + offset)})
    return rows


def write_csv(path: Path, summary: dict, ranking: list[str], n_test: int) -> None:
    header = [
        "arm", "category", "deployable", "arm_kind", "decoder", "threshold", "best_epoch",
        "val_f1", "test_f1", "test_f1_ci95_lo", "test_f1_ci95_hi",
        "test_precision", "test_recall", "test_paired_position_f1", "test_pos_f1_macro",
        "deployable_rank", "n_test",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for arm in ARM_ORDER:
            spec = summary["arms"][arm]
            if arm == "S0_linear_position_probe":
                kind = "constructive_lower_bound"
            elif arm in FROZEN_ARMS:
                kind = "frozen_reuse"
            else:
                kind = "newly_trained"
            test = spec["test150"]
            writer.writerow([
                arm, spec["category"], spec["deployable"], kind,
                spec["decision"]["decoder"],
                "" if spec["decision"]["threshold"] is None else spec["decision"]["threshold"],
                "" if not spec["training"] or spec["training"].get("best_epoch") is None else spec["training"]["best_epoch"],
                spec["validation"]["f1"], test["f1"], test["f1_ci95"][0], test["f1_ci95"][1],
                test["precision"], test["recall"], test["paired_position_f1"], test["pos_f1_macro"],
                ranking.index(arm) + 1 if arm in ranking else "",
                n_test,
            ])
        oracle = summary["oracle_by_construction"]
        writer.writerow(["Oracle_by_construction", "oracle_upper_bound", False, "oracle", "", "", "", "", oracle["pair_f1"], "", "", oracle["precision"], oracle["recall"], "", "", "", n_test])


def arm_kind_label(arm: str) -> str:
    if arm == "S0_linear_position_probe":
        return "构造性下界"
    if arm == "v7_jointmlp_armB_frozen":
        return "冻结复用（P2.24）"
    if arm == "v8_calibrated_frozen":
        return "冻结复用（P2.26，K10）"
    return "新训练"


def write_markdown(path: Path, summary: dict, provenance: dict, ranking: list[str], gates: list[str], repro: dict | None, deltas: list[dict], n_test: int, smoke: bool) -> None:
    arms = summary["arms"]
    lines = [
        "# P2.28 统一 solver 基准：结果校验与报告",
        "",
        "> 本报告只消费冻结后的 `summary.json` / `provenance.json` / `predictions.jsonl` / `freeze_manifest.json`，不重新训练、不改参数、不改摘要数值。所有校验门通过后才产出本文件。",
        "",
        "## 协议",
        "",
        f"- 划分：seed {SPLIT_SEED}，{summary['split']['n_train']} train / {summary['split']['n_val']} validation / test[:{n_test}]；新训练臂共享 init seed {INIT_SEED}、{EPOCHS} epochs、validation-BCE 选 epoch、只在 validation 上选阈值。",
        f"- 表征：{summary['representation']['model']}，encoder sha256 `{summary['representation']['encoder_weight_sha256'][:16]}…`（完整值见 provenance.json）。",
        f"- 阈值网格 {summary['training_protocol']['thr_grid']}；tie-break：{summary['training_protocol']['tie_break']}。",
        f"- freeze_manifest sha256 `{provenance['freeze_manifest_sha256'][:16]}…`，与 provenance 记录一致。",
    ]
    if smoke:
        lines += ["", "**注意：这是 --smoke 合成数据输出，仅供管线自检，不是科学结果。**"]
    lines += [
        "",
        "## 校验门（fail-closed，全部通过）",
        "",
        "| 校验 | 结果 |",
        "|---|---|",
    ]
    for name in gates:
        lines.append(f"| {name} | PASS |")
    lines += [
        "",
        f"## test{n_test} 主表（按可部署排名排序）",
        "",
        f"| 排名 | 臂 | 类型 | pair-F1 | F1 95% CI | precision | recall | paired-pos F1 | pos-F1 macro |",
        "|---:|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for rank, arm in enumerate(ranking, 1):
        test = arms[arm]["test150"]
        ci = test["f1_ci95"]
        lines.append(f"| {rank} | {arm} | {arm_kind_label(arm)} | {test['f1']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {test['precision']:.4f} | {test['recall']:.4f} | {test['paired_position_f1']:.4f} | {test['pos_f1_macro']:.4f} |")
    s0 = arms["S0_linear_position_probe"]["test150"]
    ci = s0["f1_ci95"]
    lines += [
        f"| — | S0_linear_position_probe | **构造性下界**（不参与排名） | {s0['f1']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {s0['precision']:.4f} | {s0['recall']:.4f} | {s0['paired_position_f1']:.4f} | {s0['pos_f1_macro']:.4f} |",
        "",
        "S0 为线性位置探针枚举全部合法配对（允许交叉），是构造性下界，不是可部署结构预测器。",
        "",
        "## Oracle（单列，构造上界）",
        "",
        f"- Oracle：pred=true 构造得到，pair-F1 = precision = recall = **1.0000**；不是可部署方法，不参与排名，也不作为训练臂。",
        "",
        "## 冻结复用臂（不计入新训练臂）",
        "",
    ]
    v7 = arms["v7_jointmlp_armB_frozen"]
    lines.append(f"- **v7_jointmlp_armB_frozen**：复用 P2.24 冻结 JointMLP armB（raw + 0.5 soft bonus，mask(>thr={v7['decision']['threshold']}) + DP），test{n_test} pair-F1 = {v7['test150']['f1']:.4f}。")
    if repro is not None:
        lines.append(f"  - 复现门：stored {repro['stored_f1']:.4f} → reproduced {repro['reproduced_f1']:.4f}，Δ = {repro['delta']:+.4f}，|Δ| ≤ {V7_TOL} 通过。")
    v8 = arms["v8_calibrated_frozen"]
    params = v8["decision"]["params"]
    lines.append(f"- **v8_calibrated_frozen**：复用 P2.26 冻结校准（temperature={params.get('temperature')}，长度阈值 {params.get('length_thresholds')}，距离偏移 {params.get('distance_offsets')}），作用于 v7-armB **top-{K_POOL} 候选池（K10 协议）** + 无 mask DP；test{n_test} pair-F1 = {v8['test150']['f1']:.4f}。predictions 中逐序列校验 pred ⊆ K10 候选池。")
    lines += [
        "- v7/v8 在本基准中只做冻结复测，用于协议对齐与复现校验，**不作为新训练臂**计入训练结论。",
        "",
        "## 等价性与消融",
        "",
        "- **S2_bilinear_DP ≡ v3_minus_softcomp**：统一协议下共享 scorer、阈值与 readout，逐序列预测完全一致（已校验），二者等价由构造保证。",
        "",
        f"消融 ΔF1（相对 v3_full，由 predictions.jsonl 逐序列配对重算的派生量，非摘要数值；95% bootstrap CI，seed {DELTA_SEED}+，draws {DELTA_DRAWS}）：",
        "",
        "| 消融臂 | ΔF1 vs v3_full | 95% CI |",
        "|---|---:|---|",
    ]
    for row in deltas:
        lines.append(f"| {row['arm']} | {row['delta_f1']:+.4f} | [{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}] |")
    lines += [
        "",
        "## 边界",
        "",
        f"- 这是冻结 {summary['representation']['model']} 表征、bpRNA test{n_test} 协议下的 solver 比较，不是通用结构预测 SOTA。",
        "- 所有选择只在 validation 上完成；test 只评估一次；本报告未改动任何摘要数值。",
        "- 与 Oracle 1.0 的差距是构造上界差距，不代表可部署方法可达。",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="P2.28 fail-closed result validation and report (CPU only, consumes frozen outputs)")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="directory holding summary.json/provenance.json/predictions.jsonl/freeze_manifest.json")
    parser.add_argument("--out", type=Path, default=None, help="output directory for p2_28_report.md and p2_28_summary.csv (default: --dir)")
    parser.add_argument("--smoke", action="store_true", help="validate a --smoke synthetic run (sizes from summary, no v7 gate); never the default")
    args = parser.parse_args()
    src = args.dir
    out = args.out or src

    summary = load_json(src / "summary.json")
    provenance = load_json(src / "provenance.json")
    freeze_path = src / "freeze_manifest.json"
    freeze = load_json(freeze_path)
    gates: list[str] = []

    check_protocol_flags(summary, args.smoke)
    gates.append("协议旗标（seed17/2801、3 epochs、validation-only、freeze-before-test、test-once）")
    n_test = summary["split"]["n_test"]
    if not args.smoke:
        require(n_test == N_TEST, f"expected 150 test sequences, summary says {n_test}")
    require(sorted(summary["arms"]) == sorted(ARM_ORDER), "summary arms != 11-arm set")
    gates.append("11 臂齐全（summary）")

    groups = load_predictions(src / "predictions.jsonl", n_test)
    gates.append(f"每臂恰好 {n_test} 序列、索引无缺无重")
    per_seq = check_rows(groups, n_test)
    gates.append("跨臂 ids/true 一致；逐行五指标重算一致；v8 pred ⊆ K10 候选池")
    for arm in ARM_ORDER:
        check_ci(summary["arms"][arm]["test150"], f"{arm} test150")
        check_ci(summary["arms"][arm]["validation"], f"{arm} validation")
    gates.append("全部 CI 有限、有序、落在 [0,1]")
    check_summary_against_predictions(summary, per_seq)
    gates.append("summary test 指标 = predictions 逐序列均值")
    check_freeze(summary, provenance, freeze, freeze_path, args.smoke)
    gates.append("freeze 哈希与 provenance 一致；freeze/summary/provenance 决策参数逐臂一致")
    check_provenance(summary, provenance, args.smoke)
    gates.append("provenance 完整（encoder/冻结输入/新训练 checkpoint 哈希分组一致）")
    ranking = check_categories_and_ranking(summary)
    gates.append("类别与可部署排名重算一致；S0 排除；Oracle=1.0 单列")
    check_equivalence(summary, groups, n_test)
    gates.append("S2 ≡ v3_minus_softcomp（逐序列预测与指标一致）")
    repro = check_v7_reproduction(summary, args.smoke)
    gates.append(f"v7 复现偏差 abs(Δ) ≤ {V7_TOL}" if repro is not None else "v7 复现门（smoke 不适用）")

    deltas = ablation_deltas(per_seq)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "p2_28_summary.csv", summary, ranking, n_test)
    write_markdown(out / "p2_28_report.md", summary, provenance, ranking, gates, repro, deltas, n_test, args.smoke)
    print("P2_28_REPORT_OK", json.dumps({
        "n_test": n_test,
        "gates_passed": len(gates),
        "ranking": ranking,
        "top_f1": summary["arms"][ranking[0]]["test150"]["f1"],
        "report": str(out / "p2_28_report.md"),
        "csv": str(out / "p2_28_summary.csv"),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()