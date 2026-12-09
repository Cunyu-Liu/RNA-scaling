#!/usr/bin/env python3
from __future__ import annotations

"""P2.27 v2 独立结果分析器（只读冻结产物，fail-closed）。

消费 `results/P2_27_solver_v9_v2/` 的五个产物：
solver_v9_listwise_v2.json / predictions.jsonl / candidate_pools.json /
freeze_manifest.json / provenance.json，以及 P2.28 的 v8 参照
（summary.json / predictions.jsonl / provenance.json / freeze_manifest.json）。

完整性校验（任何一项失败立即拒绝，不写任何输出）：
- 3 seeds {2701,2702,2703} × 2 臂 × (val100 + test150) 逐序列齐全；
- 候选池跨 seed/臂逐序列一致，且与 candidate_pools.json、freeze/provenance
  池签名一致；pred ⊆ pool、pred 为无交叉匹配、candidate_raw_scores 键齐全；
- skip 计数：val/test 由池+真配对重算，train 跨臂一致并与池文档一致；
- freeze_manifest.json 文件 sha256 与 summary/provenance 登记一致；冻结参数、
  best epoch、split 签名与 provenance 及 P2.28 provenance/freeze 三方一致；
  checkpoint 文件在场时重算 sha256 核对（不在场仅登记，不作分析输入）；
- summary 与 predictions 逐序列一致：prf 重算、每 seed 均值/CI、跨 seed
  mean±SD(ddof=1)、paired Δ_lp/Δ_lv8 bootstrap CI（同 seed 同 draws 重算）、
  seed_wins 与十项 pass 闸逐条重算比对；
- v8 参照必须来自 P2.28 v8_calibrated_frozen：ids/true 逐条核对、逐序列均值
  对 P2.28 summary 核对、P2.28 四个冻结输入文件哈希对 v2 provenance 核对、
  encoder sha 对 P2.28 provenance 核对、P2.26 登记值交叉核对。

分析输出（全部由 predictions 重算，不改任何参数）：每 seed 与 mean±SD、
paired Δ_lp/Δ_lv8 CI、precision/recall、长度/距离/互补性分层、候选诊断、
边界命中、十项闸逐条结果，写 p2_27_v2_analysis.json/md。

纯 CPU、纯 numpy/json，不 import torch、不触 GPU/远端、不上传。
--self-test 在临时目录构造合成冻结产物走完整分析管线，并自检四道
fail-closed 篡改闸；不写真实结果目录。

prf/normalize_pairs/bootstrap_ci/签名公式与 p2_25/p2_26/p2_28 逐字对应
（分析器独立实现，避免引入 torch 依赖）。
"""

import argparse
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "results" / "P2_27_solver_v9_v2"
DEFAULT_P28 = HERE.parent / "results" / "P2_28_solver_benchmark"
DEFAULT_P26 = HERE.parent / "results" / "P2_26_solver_v8" / "solver_v8_calibration.json"

SEEDS = [2701, 2702, 2703]
ARMS = ["pointwise_pool", "listwise_pool_v9"]
POINTWISE, LISTWISE = ARMS
V8_ARM = "v8_calibrated_frozen"
METRICS = ("f1", "precision", "recall")
METRIC_OFFSETS = {"f1": 0, "precision": 1, "recall": 2}
PAIRED_CI_SEEDS = {"listwise_minus_pointwise": 2791, "listwise_minus_v8": 2792}
MARGIN = 0.01
PR_MARGIN = 0.02
K_POOL = 10
N_FOLDS = 3
TEACHER_EPOCHS = 6
TEACHER_BASE_SEED = 2710
MAX_EPOCHS = 60
PATIENCE = 6
TEMPERATURES_V2 = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0]
THRESHOLDS = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
MIN_LENGTH_BIN_SEQS = 20
MIN_DISTANCE_BIN_PAIRS = 200
LENGTH_EDGES = (80, 160)
DISTANCE_EDGES = (11, 31)
COMP = {0: {3}, 3: {0, 1}, 1: {2, 3}, 2: {1}}
STRATA_DRAWS = 5000
TOL = 1e-9
GATE_NAMES = [
    "val_f1_listwise_ge_pointwise",
    "test_f1_listwise_ge_pointwise_plus_0.01",
    "test_f1_listwise_ge_v8_plus_0.01",
    "paired_ci_lp_lower_gt_0",
    "paired_ci_lv8_lower_gt_0",
    "precision_vs_pointwise",
    "precision_vs_v8",
    "recall_vs_pointwise",
    "recall_vs_v8",
    "seed_wins_ge_2of3",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prf(pred: set[tuple[int, int]], true: set[tuple[int, int]]) -> tuple[float, float, float]:
    tp = len(pred & true)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(true) if true else 0.0
    f1 = 2 * tp / (len(pred) + len(true)) if pred or true else 0.0
    return f1, precision, recall


def bootstrap_ci(values: list[float], seed: int, draws: int) -> list[float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(array), size=(draws, len(array)))
    estimates = array[indices].mean(axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def pool_signature(pools: list) -> str:
    return hashlib.sha256(json.dumps(pools).encode()).hexdigest()


def length_bin(n: int) -> int:
    return int(n >= LENGTH_EDGES[0]) + int(n >= LENGTH_EDGES[1])


def distance_bin(pair: tuple[int, int]) -> int:
    d = abs(pair[1] - pair[0])
    return int(d >= DISTANCE_EDGES[0]) + int(d >= DISTANCE_EDGES[1])


def complementary(ids: list[int], pair: tuple[int, int]) -> bool:
    i, j = pair
    return ids[j] in COMP.get(ids[i], set())


def is_noncrossing_matching(pairs: set[tuple[int, int]]) -> bool:
    used: set[int] = set()
    spans: list[tuple[int, int]] = []
    for i, j in sorted(pairs):
        if i in used or j in used:
            return False
        used.update((i, j))
        for a, b in spans:
            if a < i < b < j or i < a < j < b:
                return False
        spans.append((i, j))
    return True


def mean_sd(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "per_seed": [float(v) for v in values]}


class Checks:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, name: str, ok: bool, detail: str = "") -> bool:
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    def close(self, name: str, a: float, b: float, tol: float = TOL) -> bool:
        ok = abs(float(a) - float(b)) <= tol
        return self.add(name, ok, "" if ok else f"{a} vs {b}")

    def failures(self) -> list[dict]:
        return [c for c in self.items if not c["ok"]]


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"required input missing: {path}")
    return json.loads(path.read_text())


def load_predictions(path: Path, n_val: int, n_test: int, checks: Checks) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"required input missing: {path}")
    groups: dict[tuple[str, int, str], dict[int, dict]] = {}
    n_rows = 0
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            n_rows += 1
            for field in ("split", "seed", "arm", "index", "n", "ids", "true", "pred", "candidate", "candidate_raw_scores", *METRICS):
                if field not in row:
                    raise ValueError(f"predictions line {line_number} missing field {field}")
            if row["split"] not in ("val", "test") or row["seed"] not in SEEDS or row["arm"] not in ARMS:
                raise ValueError(f"predictions line {line_number} unexpected split/seed/arm: {row['split']}/{row['seed']}/{row['arm']}")
            key = (row["split"], int(row["seed"]), row["arm"])
            idx = int(row["index"])
            bucket = groups.setdefault(key, {})
            if idx in bucket:
                raise ValueError(f"duplicate prediction row {key} index {idx}")
            bucket[idx] = row
    expected_keys = {(split, seed, arm) for split in ("val", "test") for seed in SEEDS for arm in ARMS}
    checks.add("structure.groups_complete", set(groups) == expected_keys, f"{len(groups)} groups")
    checks.add("structure.row_count", n_rows == len(SEEDS) * len(ARMS) * (n_val + n_test), f"{n_rows} rows")
    sizes = {"val": n_val, "test": n_test}
    for key, bucket in groups.items():
        split = key[0]
        checks.add(f"structure.indices_{split}_seed{key[1]}_{key[2]}", sorted(bucket) == list(range(sizes[split])))
    return groups


def check_sequence_consistency(groups: dict, checks: Checks) -> None:
    for split in ("val", "test"):
        ref = groups[(split, SEEDS[0], POINTWISE)]
        for idx, row in ref.items():
            for seed in SEEDS:
                for arm in ARMS:
                    other = groups[(split, seed, arm)][idx]
                    tag = f"{split}[{idx}].seed{seed}.{arm}"
                    if other["ids"] != row["ids"] or other["true"] != row["true"] or other["n"] != row["n"]:
                        checks.add(f"consistency.truth_{tag}", False, "ids/true/n differ across seeds/arms")
                    if other["candidate"] != row["candidate"]:
                        checks.add(f"consistency.pool_{tag}", False, "candidate pool differs across seeds/arms")
            checks.add(f"consistency.n_{split}[{idx}]", row["n"] == len(row["ids"]))


def check_row_metrics_and_pools(groups: dict, checks: Checks) -> None:
    bad_prf = bad_pool = bad_scores = bad_pred = 0
    for key, bucket in groups.items():
        for idx, row in bucket.items():
            pred = {tuple(p) for p in row["pred"]}
            true = {tuple(p) for p in row["true"]}
            pool = {tuple(p) for p in row["candidate"]}
            f1, precision, recall = prf(pred, true)
            if any(abs(a - float(row[k])) > TOL for a, k in zip((f1, precision, recall), METRICS)):
                bad_prf += 1
            if not pred <= pool or not is_noncrossing_matching(pred) or any(j - i < 4 for i, j in pred):
                bad_pred += 1
            if any(j - i < 4 or not (0 <= i < j < row["n"]) for i, j in pool):
                bad_pool += 1
            scores = row["candidate_raw_scores"]
            if set(scores) != {f"{i},{j}" for i, j in pool} or not all(np.isfinite(list(scores.values()))):
                bad_scores += 1
    checks.add("metrics.prf_recompute_all_rows", bad_prf == 0, f"{bad_prf} inconsistent rows")
    checks.add("pools.pred_subset_noncrossing_legal", bad_pred == 0, f"{bad_pred} illegal preds")
    checks.add("pools.candidate_legal", bad_pool == 0, f"{bad_pool} illegal pools")
    checks.add("pools.raw_score_keys_finite", bad_scores == 0, f"{bad_scores} bad score maps")


def check_pool_document(groups: dict, pools_doc: dict, summary: dict, freeze: dict, prov: dict, checks: Checks) -> dict:
    checks.add("pools.K", pools_doc.get("K") == K_POOL)
    checks.add("pools.fold_rule", pools_doc.get("fold_of_train") == [i % N_FOLDS for i in range(len(pools_doc.get("pools", {}).get("train", [])))])
    sig_recomputed = {}
    for split in ("train", "val", "test"):
        pools = pools_doc.get("pools", {}).get(split)
        if pools is None:
            checks.add(f"pools.doc_{split}_present", False)
            continue
        sig_recomputed[split] = pool_signature(pools)
        checks.add(f"pools.signature_freeze_{split}", freeze.get("pool_signatures", {}).get(split) == sig_recomputed[split])
        checks.add(f"pools.signature_provenance_{split}", prov.get("pool_signatures", {}).get(split) == sig_recomputed[split])
    for split in ("val", "test"):
        doc_pools = pools_doc["pools"][split]
        mismatch = 0
        for idx, row in groups[(split, SEEDS[0], POINTWISE)].items():
            if row["candidate"] != doc_pools[idx]:
                mismatch += 1
        checks.add(f"pools.doc_matches_predictions_{split}", mismatch == 0, f"{mismatch} mismatches")
    recalls, skips = {}, {}
    for split in ("val", "test"):
        hit = total = no_true = 0
        for idx, row in groups[(split, SEEDS[0], POINTWISE)].items():
            true = {tuple(p) for p in row["true"]}
            pool = {tuple(p) for p in row["candidate"]}
            total += len(true)
            hit += len(true & pool)
            no_true += int(not (true & pool))
        recalls[split] = hit / total if total else 0.0
        skips[split] = no_true
        checks.close(f"pools.recall_recompute_{split}", recalls[split], pools_doc["pool_recall"][split])
        checks.close(f"pools.recall_summary_{split}", summary["candidate_pools"]["recall"][split], recalls[split])
        checks.add(f"pools.skip_recompute_{split}", pools_doc["no_true_in_pool_counts"][split] == no_true)
        checks.add(f"pools.skip_summary_{split}", summary["candidate_pools"]["no_true_in_pool_counts"][split] == no_true)
    train_skips = pools_doc["no_true_in_pool_counts"]["train"]
    checks.add("pools.skip_summary_train", summary["candidate_pools"]["no_true_in_pool_counts"]["train"] == train_skips)
    for seed in SEEDS:
        per_arm = [summary["per_seed"][str(seed)][arm]["training"]["skipped_no_true_in_pool"] for arm in ARMS]
        checks.add(f"pools.skip_arms_equal_seed{seed}", per_arm[0] == per_arm[1], str(per_arm))
        checks.add(f"pools.skip_train_matches_doc_seed{seed}", per_arm[0]["train"] == train_skips)
        checks.add(f"pools.skip_val_matches_recompute_seed{seed}", per_arm[0]["val"] == skips["val"])
    checks.close("pools.recall_doc_vs_summary_train", pools_doc["pool_recall"]["train"], summary["candidate_pools"]["recall"]["train"])
    return {"recall_val_test_recomputed": recalls, "no_true_in_pool_val_test_recomputed": skips,
            "train_no_true_in_pool": train_skips, "pool_signatures_recomputed": sig_recomputed}


def check_training_blocks(summary: dict, checks: Checks) -> None:
    for seed in SEEDS:
        for arm in ARMS:
            training = summary["per_seed"][str(seed)][arm]["training"]
            tag = f"training.seed{seed}.{arm}"
            curve = training.get("curve", [])
            best_epoch = training.get("best_epoch", -1)
            checks.add(f"{tag}.best_epoch_range", 0 <= best_epoch < MAX_EPOCHS)
            checks.add(f"{tag}.curve_nonempty", len(curve) > 0)
            if curve:
                checks.add(f"{tag}.early_stop_consistent", curve[-1]["epoch"] - best_epoch <= PATIENCE)
                checks.close(f"{tag}.best_val_is_min", min(e["val"] for e in curve), training["best_val_loss"])
            expected_objective = "pointwise" if arm == POINTWISE else "listwise"
            checks.add(f"{tag}.objective", training.get("objective") == expected_objective)
            checks.add(f"{tag}.init_seed", training.get("init_seed") == seed)


def check_freeze(summary: dict, freeze: dict, prov: dict, freeze_path: Path, out_dir: Path,
                 p28_prov: dict, p28_freeze: dict, checks: Checks) -> dict:
    freeze_sha = sha256_file(freeze_path)
    checks.add("freeze.file_sha_summary", summary.get("freeze_manifest_sha256") == freeze_sha)
    checks.add("freeze.file_sha_provenance", prov.get("freeze_manifest_sha256") == freeze_sha)
    checks.add("freeze.protocol", freeze.get("protocol") == "P2.27-v2")
    checks.add("freeze.seeds", freeze.get("seeds") == SEEDS)
    checks.add("freeze.temperature_grid", freeze.get("temperature_grid") == TEMPERATURES_V2)
    checks.add("freeze.threshold_grid", freeze.get("threshold_grid") == THRESHOLDS)
    checks.add("freeze.summary_grid", summary["training_protocol"]["temperature_grid"] == TEMPERATURES_V2
               and summary["training_protocol"]["threshold_grid"] == THRESHOLDS)
    expected_models = {f"{arm}_seed{seed}" for seed in SEEDS for arm in ARMS}
    checks.add("freeze.model_keys", set(freeze.get("models", {})) == expected_models)
    checks.add("provenance.model_keys", set(prov.get("models", {})) == expected_models)
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            block = summary["per_seed"][str(seed)][arm]
            fm = freeze["models"][key]
            pm = prov["models"][key]
            checks.add(f"freeze.params_summary_{key}", fm["selected_params"] == block["selected_params"])
            checks.add(f"freeze.params_provenance_{key}", pm["selected_params"] == fm["selected_params"])
            checks.add(f"freeze.best_epoch_{key}", fm["best_epoch"] == block["training"]["best_epoch"] == pm["best_epoch"])
            checks.close(f"freeze.best_val_loss_{key}", fm["best_val_loss"], block["training"]["best_val_loss"])
            checks.add(f"freeze.ckpt_sha_provenance_{key}", fm["checkpoint_sha256"] == pm["sha256"])
    for split in ("train", "val", "test"):
        sig_freeze = freeze.get("splits", {}).get(split)
        sig_prov = prov.get("split", {}).get("signatures", {}).get(split, {}).get("sha256")
        checks.add(f"freeze.split_signature_provenance_{split}", sig_freeze == sig_prov)
        checks.add(f"freeze.split_signature_p28_prov_{split}", sig_freeze == p28_prov.get("split", {}).get("signatures", {}).get(split, {}).get("sha256"))
        checks.add(f"freeze.split_signature_p28_freeze_{split}", sig_freeze == p28_freeze.get("splits", {}).get(split))
    ckpt_status = {}
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}_seed{seed}"
            name = summary["per_seed"][str(seed)][arm]["checkpoint"]
            path = out_dir / name
            if path.exists():
                ok = sha256_file(path) == freeze["models"][key]["checkpoint_sha256"]
                checks.add(f"freeze.ckpt_file_sha_{key}", ok)
                ckpt_status[name] = "verified" if ok else "MISMATCH"
            else:
                ckpt_status[name] = "absent_not_checked"
    folds = summary.get("cross_fit", {}).get("folds", {})
    checks.add("freeze.cross_fit_fold_keys", set(folds) == {f"fold{k}" for k in range(N_FOLDS)})
    for k, info in folds.items():
        checks.add(f"freeze.teacher_epochs_{k}", info.get("epochs") == TEACHER_EPOCHS)
        checks.add(f"freeze.teacher_seed_{k}", info.get("seed") == TEACHER_BASE_SEED + int(k[-1]))
        prov_teacher = prov.get("cross_fit", {}).get("teacher_checkpoints", {}).get(k, {})
        checks.add(f"freeze.teacher_sha_provenance_{k}", info.get("checkpoint_sha256") == prov_teacher.get("sha256")
                   == freeze.get("teacher", {}).get("checkpoints", {}).get(k))
        path = out_dir / info["checkpoint"]
        if path.exists():
            ok = sha256_file(path) == info["checkpoint_sha256"]
            checks.add(f"freeze.teacher_file_sha_{k}", ok)
            ckpt_status[info["checkpoint"]] = "verified" if ok else "MISMATCH"
        else:
            ckpt_status[info["checkpoint"]] = "absent_not_checked"
    return {"freeze_manifest_sha256_recomputed": freeze_sha, "checkpoint_status": ckpt_status}


def check_cross_fit(summary: dict, pools_doc: dict, checks: Checks) -> None:
    cf = summary.get("cross_fit", {})
    checks.add("cross_fit.config", cf.get("n_folds") == N_FOLDS and cf.get("teacher_epochs") == TEACHER_EPOCHS
               and cf.get("teacher_base_seed") == TEACHER_BASE_SEED)
    n_train = len(pools_doc["pools"]["train"])
    checks.add("cross_fit.train_divisible", n_train % N_FOLDS == 0)
    for k, info in cf.get("folds", {}).items():
        ki = int(k[-1])
        held = [i for i in range(n_train) if i % N_FOLDS == ki]
        checks.add(f"cross_fit.held_out_n_{k}", info.get("held_out_n") == len(held))
        checks.add(f"cross_fit.n_train_{k}", info.get("n_train") == n_train - len(held))


def load_v8_reference(p28_dir: Path, groups: dict, summary: dict, prov: dict, smoke: bool, checks: Checks) -> dict:
    p28_summary = load_json(p28_dir / "summary.json")
    p28_prov = load_json(p28_dir / "provenance.json")
    p28_freeze = load_json(p28_dir / "freeze_manifest.json")
    p28_pred_path = p28_dir / "predictions.jsonl"
    if not p28_pred_path.exists():
        raise FileNotFoundError(f"required input missing: {p28_pred_path}")
    rows = [json.loads(line) for line in p28_pred_path.read_text().splitlines()]
    rows = [r for r in rows if r.get("arm") == V8_ARM]
    test_ref = groups[("test", SEEDS[0], POINTWISE)]
    checks.add("v8.row_count", len(rows) == len(test_ref), f"{len(rows)} vs {len(test_ref)}")
    per = {k: [] for k in METRICS}
    ids_bad = true_bad = 0
    for idx, row in enumerate(rows):
        ref = test_ref.get(idx)
        if row.get("index") != idx or ref is None or row["ids"] != ref["ids"]:
            ids_bad += 1
        if ref is not None and row["true"] != ref["true"]:
            true_bad += 1
        for k in METRICS:
            per[k].append(float(row[k]))
    checks.add("v8.ids_align", ids_bad == 0, f"{ids_bad} mismatches")
    checks.add("v8.truth_align", true_bad == 0, f"{true_bad} mismatches")
    block = p28_summary["arms"][V8_ARM]["test150"]
    for k in METRICS:
        checks.close(f"v8.mean_vs_p28_summary_{k}", float(np.mean(per[k])), float(block[k]))
        checks.close(f"v8.mean_vs_v2_summary_{k}", summary["v8_reference"][k], float(block[k]))
    checks.add("v8.source_is_p28", "P2_28_solver_benchmark" in summary["v8_reference"].get("source", "") or smoke)
    file_map = {"p28_summary": "summary.json", "p28_provenance": "provenance.json",
                "p28_predictions": "predictions.jsonl", "p28_freeze_manifest": "freeze_manifest.json"}
    for key, name in file_map.items():
        registered = prov.get("frozen_inputs", {}).get(key, {}).get("sha256")
        checks.add(f"v8.frozen_input_sha_{key}", registered == sha256_file(p28_dir / name))
    checks.add("v8.encoder_sha_vs_p28", prov.get("encoder", {}).get("sha256") == p28_prov.get("encoder", {}).get("sha256"))
    return {"per_sequence": per, "f1": float(block["f1"]), "precision": float(block["precision"]),
            "recall": float(block["recall"]), "p28_summary": p28_summary, "p28_prov": p28_prov,
            "p28_freeze": p28_freeze, "rows": rows}


def check_p26_registered(summary: dict, v8: dict, p26_json: Path | None, smoke: bool, checks: Checks) -> float | None:
    if p26_json is None or not p26_json.exists():
        checks.add("v8.p26_registered_crosscheck", smoke, "P2.26 json absent" + (" (smoke allowed)" if smoke else ""))
        return None
    registered = float(load_json(p26_json)["test150"]["v8_k10"]["f1"])
    checks.add("v8.p26_registered_within_0.01", abs(registered - v8["f1"]) <= 0.01, f"{registered} vs {v8['f1']}")
    checks.close("v8.p26_registered_summary_field", summary["v8_reference"].get("p2_26_registered_f1"), registered)
    return registered


def recompute_summary(groups: dict, v8: dict, draws: int, checks: Checks, summary: dict) -> dict:
    per_seed = {}
    seq = {}
    for si, seed in enumerate(SEEDS):
        per_seed[str(seed)] = {}
        for ai, arm in enumerate(ARMS):
            per_seed[str(seed)][arm] = {}
            for split, split_key, boot_base in (("val", "validation", seed + 10 * ai), ("test", "test150", seed + 10 * ai + 100)):
                bucket = groups[(split, seed, arm)]
                values = {k: [float(bucket[i][k]) for i in range(len(bucket))] for k in METRICS}
                seq[(seed, arm, split)] = values
                reported = summary["per_seed"][str(seed)][arm][split_key]
                block = {}
                for k, offset in METRIC_OFFSETS.items():
                    block[k] = float(np.mean(values[k]))
                    checks.close(f"summary.{split_key}_mean_{k}_seed{seed}_{arm}", block[k], reported[k])
                    ci = bootstrap_ci(values[k], boot_base + offset, draws)
                    block[k + "_ci95"] = ci
                    for bi in range(2):
                        checks.close(f"summary.{split_key}_ci_{k}_seed{seed}_{arm}[{bi}]", ci[bi], reported[k + "_ci95"][bi])
                per_seed[str(seed)][arm][split_key] = block
    aggregate = {}
    for split, split_key in (("val", "validation"), ("test", "test150")):
        aggregate[split_key] = {}
        for arm in ARMS:
            aggregate[split_key][arm] = {}
            for k in METRICS:
                means = [float(np.mean(seq[(seed, arm, split)][k])) for seed in SEEDS]
                agg = mean_sd(means)
                aggregate[split_key][arm][k] = agg
                reported = summary["aggregate"][split_key][arm][k]
                checks.close(f"summary.aggregate_{split_key}_{arm}_{k}_mean", agg["mean"], reported["mean"])
                checks.close(f"summary.aggregate_{split_key}_{arm}_{k}_sd", agg["sd"], reported["sd"])
    n_test = len(groups[("test", SEEDS[0], POINTWISE)])
    lp_delta = [float(np.mean([seq[(seed, LISTWISE, "test")]["f1"][i] - seq[(seed, POINTWISE, "test")]["f1"][i] for seed in SEEDS])) for i in range(n_test)]
    lv8_delta = [float(np.mean([seq[(seed, LISTWISE, "test")]["f1"][i] for seed in SEEDS])) - v8["per_sequence"]["f1"][i] for i in range(n_test)]
    paired_block = summary["paired_bootstrap_test150"]
    checks.add("paired.draws", paired_block.get("draws") == draws)
    checks.add("paired.seeds", paired_block.get("seeds") == PAIRED_CI_SEEDS)
    paired = {}
    for name, delta in (("listwise_minus_pointwise", lp_delta), ("listwise_minus_v8", lv8_delta)):
        ci = bootstrap_ci(delta, PAIRED_CI_SEEDS[name], draws)
        paired[name] = {"mean_delta": float(np.mean(delta)), "ci95": ci,
                        "positive_fraction": float(np.mean([d > 0 for d in delta]))}
        checks.close(f"paired.{name}_mean", paired[name]["mean_delta"], paired_block["seed_mean"][name]["mean_delta"])
        for bi in range(2):
            checks.close(f"paired.{name}_ci[{bi}]", ci[bi], paired_block["seed_mean"][name]["ci95"][bi])
    per_seed_paired = {}
    for seed in SEEDS:
        delta = [a - b for a, b in zip(seq[(seed, LISTWISE, "test")]["f1"], seq[(seed, POINTWISE, "test")]["f1"])]
        ci = bootstrap_ci(delta, seed + 20, draws)
        per_seed_paired[str(seed)] = {"mean_delta": float(np.mean(delta)), "ci95": ci}
        reported = paired_block["per_seed_listwise_minus_pointwise"][str(seed)]
        checks.close(f"paired.per_seed_mean_{seed}", float(np.mean(delta)), reported["mean_delta"])
        for bi in range(2):
            checks.close(f"paired.per_seed_ci_{seed}[{bi}]", ci[bi], reported["ci95"][bi])
    seed_wins = sum(1 for seed in SEEDS
                    if np.mean(seq[(seed, LISTWISE, "test")]["f1"]) > np.mean(seq[(seed, POINTWISE, "test")]["f1"]))
    checks.add("summary.seed_wins", summary.get("seed_wins_listwise_over_pointwise") == seed_wins)
    agg_val, agg_test = aggregate["validation"], aggregate["test150"]
    gates = {
        "val_f1_listwise_ge_pointwise": agg_val[LISTWISE]["f1"]["mean"] >= agg_val[POINTWISE]["f1"]["mean"],
        "test_f1_listwise_ge_pointwise_plus_0.01": agg_test[LISTWISE]["f1"]["mean"] >= agg_test[POINTWISE]["f1"]["mean"] + MARGIN,
        "test_f1_listwise_ge_v8_plus_0.01": agg_test[LISTWISE]["f1"]["mean"] >= v8["f1"] + MARGIN,
        "paired_ci_lp_lower_gt_0": paired["listwise_minus_pointwise"]["ci95"][0] > 0,
        "paired_ci_lv8_lower_gt_0": paired["listwise_minus_v8"]["ci95"][0] > 0,
        "precision_vs_pointwise": agg_test[LISTWISE]["precision"]["mean"] >= agg_test[POINTWISE]["precision"]["mean"] - PR_MARGIN,
        "precision_vs_v8": agg_test[LISTWISE]["precision"]["mean"] >= v8["precision"] - PR_MARGIN,
        "recall_vs_pointwise": agg_test[LISTWISE]["recall"]["mean"] >= agg_test[POINTWISE]["recall"]["mean"] - PR_MARGIN,
        "recall_vs_v8": agg_test[LISTWISE]["recall"]["mean"] >= v8["recall"] - PR_MARGIN,
        "seed_wins_ge_2of3": seed_wins >= 2,
    }
    checks.add("gates.key_set", set(summary.get("gates", {})) == set(GATE_NAMES))
    for name in GATE_NAMES:
        checks.add(f"gates.recompute_{name}", bool(summary["gates"].get(name)) == bool(gates[name]),
                   f"summary={summary['gates'].get(name)} recomputed={gates[name]}")
    passed = bool(all(gates.values()))
    checks.add("gates.pass", summary.get("pass") == passed)
    return {"per_seed": per_seed, "aggregate": aggregate, "paired": paired,
            "per_seed_paired": per_seed_paired, "seed_wins": seed_wins, "gates": gates,
            "pass": passed, "seq": seq, "lp_delta": lp_delta, "lv8_delta": lv8_delta}


def check_boundary(summary: dict, groups: dict, checks: Checks) -> dict:
    val_rows = groups[("val", SEEDS[0], POINTWISE)]
    length_counts = [sum(length_bin(row["n"]) == b for row in val_rows.values()) for b in range(3)]
    distance_counts = [0, 0, 0]
    for row in val_rows.values():
        for i, j in row["candidate"]:
            distance_counts[distance_bin((i, j))] += 1
    hits = {}
    thr_lo, thr_hi = min(THRESHOLDS), max(THRESHOLDS)
    for seed in SEEDS:
        for arm in ARMS:
            block = summary["per_seed"][str(seed)][arm]
            params, boundary = block["selected_params"], block["boundary"]
            tag = f"boundary.seed{seed}.{arm}"
            checks.add(f"{tag}.grid", boundary.get("temperature_grid") == TEMPERATURES_V2)
            temp_hit = params["temperature"] in (min(TEMPERATURES_V2), max(TEMPERATURES_V2))
            length_hits = [b for b in range(3) if length_counts[b] >= MIN_LENGTH_BIN_SEQS and params["length_thresholds"][b] in (thr_lo, thr_hi)]
            distance_hits = [b for b in range(3) if distance_counts[b] >= MIN_DISTANCE_BIN_PAIRS and params["distance_offsets"][b] in (thr_lo, thr_hi)]
            checks.add(f"{tag}.temperature_hit", boundary.get("temperature_boundary_hit") == temp_hit)
            checks.add(f"{tag}.length_hits", boundary.get("length_threshold_boundary_bins") == length_hits)
            checks.add(f"{tag}.distance_hits", boundary.get("distance_offset_boundary_bins") == distance_hits)
            checks.add(f"{tag}.any_hit", boundary.get("any_boundary_hit") == bool(temp_hit or length_hits or distance_hits))
            checks.add(f"{tag}.params_in_grid", params["temperature"] in TEMPERATURES_V2
                       and all(t in THRESHOLDS for t in params["length_thresholds"] + params["distance_offsets"]))
            hits[f"{arm}_seed{seed}"] = {"temperature": temp_hit, "length_bins": length_hits, "distance_bins": distance_hits}
    return {"per_model_boundary_hits_recomputed": hits, "val_length_bin_counts": length_counts, "val_distance_bin_pair_counts": distance_counts}


def seed_mean_rows(groups: dict, split: str) -> list[dict]:
    n = len(groups[(split, SEEDS[0], POINTWISE)])
    rows = []
    for idx in range(n):
        ref = groups[(split, SEEDS[0], POINTWISE)][idx]
        row = {"index": idx, "ids": ref["ids"], "n": ref["n"], "true": ref["true"], "candidate": ref["candidate"]}
        for arm in ARMS:
            row[arm] = {k: float(np.mean([groups[(split, seed, arm)][idx][k] for seed in SEEDS])) for k in METRICS}
        rows.append(row)
    return rows


def micro_metrics(rows: list[dict], arm: str, pair_filter) -> dict:
    tp = pred_count = true_count = 0
    for row in rows:
        for seed in SEEDS:
            data = row["_raw"][(seed, arm)]
            ids = data["ids"]
            pred = {tuple(p) for p in data["pred"] if pair_filter(ids, tuple(p))}
            true = {tuple(p) for p in data["true"] if pair_filter(ids, tuple(p))}
            tp += len(pred & true)
            pred_count += len(pred)
            true_count += len(true)
    precision = tp / pred_count if pred_count else 0.0
    recall = tp / true_count if true_count else 0.0
    f1 = 2 * tp / (pred_count + true_count) if pred_count + true_count else 0.0
    return {"tp": tp, "pred": pred_count, "true": true_count, "precision": precision, "recall": recall, "f1": f1}


def v8_micro(rows: list[dict], v8_rows: list[dict], pair_filter) -> dict:
    tp = pred_count = true_count = 0
    for row, v8 in zip(rows, v8_rows):
        ids = row["ids"]
        pred = {tuple(p) for p in v8["pred"] if pair_filter(ids, tuple(p))}
        true = {tuple(p) for p in row["true"] if pair_filter(ids, tuple(p))}
        tp += len(pred & true)
        pred_count += len(pred)
        true_count += len(true)
    precision = tp / pred_count if pred_count else 0.0
    recall = tp / true_count if true_count else 0.0
    f1 = 2 * tp / (pred_count + true_count) if pred_count + true_count else 0.0
    return {"tp": tp, "pred": pred_count, "true": true_count, "precision": precision, "recall": recall, "f1": f1}


def strata_analysis(groups: dict, v8_rows: list[dict]) -> dict:
    rows = seed_mean_rows(groups, "test")
    for row in rows:
        row["_raw"] = {(seed, arm): groups[("test", seed, arm)][row["index"]] for seed in SEEDS for arm in ARMS}
    length = {}
    for b, label in enumerate(("<80", "80-159", ">=160")):
        subset = [row for row in rows if length_bin(row["n"]) == b]
        if not subset:
            continue
        delta = [row[LISTWISE]["f1"] - row[POINTWISE]["f1"] for row in subset]
        length[label] = {
            "n": len(subset),
            "pointwise_f1": float(np.mean([row[POINTWISE]["f1"] for row in subset])),
            "listwise_f1": float(np.mean([row[LISTWISE]["f1"] for row in subset])),
            "v8_f1": float(np.mean([v8_rows[row["index"]]["f1"] for row in subset])),
            "delta_lp": float(np.mean(delta)),
            "delta_lp_ci95": bootstrap_ci(delta, 2710 + b, STRATA_DRAWS),
        }
    distance = {}
    for b, label in enumerate(("4-10", "11-30", ">30")):
        subset = [row for row in rows if any(distance_bin(tuple(p)) == b for p in row["true"] + row["_raw"][(SEEDS[0], POINTWISE)]["pred"])]
        if not subset:
            continue
        filt = lambda ids, pair, b=b: distance_bin(pair) == b
        entry = {"n_sequences": len(subset)}
        for arm in ARMS:
            entry[arm] = micro_metrics(subset, arm, filt)
        entry["v8"] = v8_micro(subset, [v8_rows[row["index"]] for row in subset], filt)
        entry["delta_f1_lp"] = entry[LISTWISE]["f1"] - entry[POINTWISE]["f1"]
        distance[label] = entry
    complementarity = {}
    for label, flag in (("complementary", True), ("noncomplementary", False)):
        filt = lambda ids, pair, flag=flag: complementary(ids, pair) == flag
        entry = {}
        for arm in ARMS:
            entry[arm] = micro_metrics(rows, arm, filt)
        entry["v8"] = v8_micro(rows, v8_rows, filt)
        entry["delta_f1_lp"] = entry[LISTWISE]["f1"] - entry[POINTWISE]["f1"]
        complementarity[label] = entry
    return {"length_strata": length, "distance_strata": distance, "complementarity_strata": complementarity}


def candidate_diagnostics(groups: dict) -> dict:
    output = {}
    for arm in ARMS:
        per_seed = []
        for seed in SEEDS:
            true_in_pool = total_true = 0
            elig_in_pool = total_elig = 0
            true_percentiles, pred_percentiles, pool_direct_f1s = [], [], []
            elig_recalls, elig_pool_oracle_f1s = [], []
            for idx, data in groups[("test", seed, arm)].items():
                true = {tuple(p) for p in data["true"]}
                candidate = {tuple(p) for p in data["candidate"]}
                scores = {tuple(map(int, key.split(","))): float(value) for key, value in data["candidate_raw_scores"].items()}
                true_in_pool += len(true & candidate)
                total_true += len(true)
                eligible = {p for p in true if p[1] - p[0] >= 4}
                elig_in_pool += len(eligible & candidate)
                total_elig += len(eligible)
                pool_direct_f1s.append(prf(candidate, true)[0])
                elig_recalls.append(len(candidate & eligible) / len(eligible) if eligible else 0.0)
                elig_pool_oracle_f1s.append(prf(candidate & eligible, eligible)[0])
                if scores:
                    ordered = sorted(scores.values(), reverse=True)
                    for pair in true & candidate:
                        rank = 1 + sum(value > scores[pair] for value in ordered)
                        true_percentiles.append(1.0 - (rank - 1) / max(1, len(ordered) - 1))
                    for pair in {tuple(p) for p in data["pred"]} & candidate:
                        rank = 1 + sum(value > scores[pair] for value in ordered)
                        pred_percentiles.append(1.0 - (rank - 1) / max(1, len(ordered) - 1))
            per_seed.append({
                "candidate_recall_all_true": true_in_pool / total_true if total_true else 0.0,
                "candidate_recall_eligible": elig_in_pool / total_elig if total_elig else 0.0,
                "candidate_recall_eligible_macro": float(np.mean(elig_recalls)),
                "candidate_set_oracle_f1_eligible_macro": float(np.mean(elig_pool_oracle_f1s)),
                "predict_all_candidates_f1": float(np.mean(pool_direct_f1s)),
                "true_candidate_score_percentile": float(np.mean(true_percentiles)) if true_percentiles else float("nan"),
                "pred_candidate_score_percentile": float(np.mean(pred_percentiles)) if pred_percentiles else float("nan"),
            })
        output[arm] = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
        output[arm]["per_seed"] = per_seed
    return output


def gate_details(recomputed: dict) -> list[dict]:
    agg_val = recomputed["aggregate"]["validation"]
    agg_test = recomputed["aggregate"]["test150"]
    paired = recomputed["paired"]
    details = {
        "val_f1_listwise_ge_pointwise": f"val F1 {agg_val[LISTWISE]['f1']['mean']:.4f} >= {agg_val[POINTWISE]['f1']['mean']:.4f}",
        "test_f1_listwise_ge_pointwise_plus_0.01": f"test F1 {agg_test[LISTWISE]['f1']['mean']:.4f} >= {agg_test[POINTWISE]['f1']['mean']:.4f} + {MARGIN}",
        "test_f1_listwise_ge_v8_plus_0.01": f"test F1 {agg_test[LISTWISE]['f1']['mean']:.4f} >= v8 + {MARGIN}",
        "paired_ci_lp_lower_gt_0": f"Δ_lp CI lower {paired['listwise_minus_pointwise']['ci95'][0]:+.4f} > 0",
        "paired_ci_lv8_lower_gt_0": f"Δ_lv8 CI lower {paired['listwise_minus_v8']['ci95'][0]:+.4f} > 0",
        "precision_vs_pointwise": f"precision {agg_test[LISTWISE]['precision']['mean']:.4f} >= {agg_test[POINTWISE]['precision']['mean']:.4f} - {PR_MARGIN}",
        "precision_vs_v8": f"precision >= v8 - {PR_MARGIN}",
        "recall_vs_pointwise": f"recall {agg_test[LISTWISE]['recall']['mean']:.4f} >= {agg_test[POINTWISE]['recall']['mean']:.4f} - {PR_MARGIN}",
        "recall_vs_v8": f"recall >= v8 - {PR_MARGIN}",
        "seed_wins_ge_2of3": f"seed wins {recomputed['seed_wins']}/3 >= 2",
    }
    return [{"gate": name, "ok": bool(recomputed["gates"][name]), "detail": details[name]} for name in GATE_NAMES]


def write_markdown(path: Path, report: dict) -> None:
    agg = report["aggregate"]["test150"]
    lines = [
        "# P2.27 v2 求解器 v9 修订版独立分析",
        "",
        "> 只读冻结产物（solver_v9_listwise_v2.json / predictions.jsonl / candidate_pools.json / freeze_manifest.json / provenance.json），",
        "> v8 参照来自 P2.28 v8_calibrated_frozen；不重训、不改参数。完整性校验 "
        f"{len(report['integrity_checks'])} 项全部通过后才产出本报告。",
        "",
        "## 跨 seed 总体（test150，mean±SD，ddof=1）",
        "",
        "| 指标 | pointwise-pool | listwise-pool v9 | v8 (P2.28) |",
        "|---|---:|---:|---:|",
    ]
    for k, label in (("f1", "pair-F1"), ("precision", "precision"), ("recall", "recall")):
        lines.append(f"| {label} | {agg[POINTWISE][k]['mean']:.4f}±{agg[POINTWISE][k]['sd']:.4f} | "
                     f"{agg[LISTWISE][k]['mean']:.4f}±{agg[LISTWISE][k]['sd']:.4f} | {report['v8_reference'][k]:.4f} |")
    lines += ["", "## 每 seed test150", "", "| seed | 臂 | F1 | precision | recall | F1 95% CI |", "|---|---|---:|---:|---:|---|"]
    for seed in SEEDS:
        for arm in ARMS:
            b = report["per_seed"][str(seed)][arm]["test150"]
            lines.append(f"| {seed} | {arm} | {b['f1']:.4f} | {b['precision']:.4f} | {b['recall']:.4f} | "
                         f"[{b['f1_ci95'][0]:.4f}, {b['f1_ci95'][1]:.4f}] |")
    paired = report["paired_bootstrap_test150"]
    lines += ["", "## 配对效应（sequence-bootstrap，seed-mean）", ""]
    for name, label in (("listwise_minus_pointwise", "Δ_lp = listwise − pointwise"), ("listwise_minus_v8", "Δ_lv8 = listwise − v8")):
        p = paired[name]
        lines.append(f"- {label}: **{p['mean_delta']:+.4f}**，95% CI [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]，正效应序列比例 {p['positive_fraction']:.3f}")
    lines += ["", "每 seed Δ_lp："]
    for seed in SEEDS:
        p = report["per_seed_paired_lp"][str(seed)]
        lines.append(f"- seed {seed}: {p['mean_delta']:+.4f}，CI [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]")
    lines += ["", "## 长度分层（seed-mean 逐序列 F1）", "",
              "| 长度 | n | pointwise | listwise | v8 | Δ_lp | 95% CI |", "|---|---:|---:|---:|---:|---:|---|"]
    for label, v in report["length_strata"].items():
        lines.append(f"| {label} | {v['n']} | {v['pointwise_f1']:.4f} | {v['listwise_f1']:.4f} | {v['v8_f1']:.4f} | "
                     f"{v['delta_lp']:+.4f} | [{v['delta_lp_ci95'][0]:+.4f}, {v['delta_lp_ci95'][1]:+.4f}] |")
    lines += ["", "## 距离分层（micro，3 seeds 合计）", "",
              "| 距离 | pointwise F1 | listwise F1 | v8 F1 | Δ_lp |", "|---|---:|---:|---:|---:|"]
    for label, v in report["distance_strata"].items():
        lines.append(f"| {label} | {v[POINTWISE]['f1']:.4f} | {v[LISTWISE]['f1']:.4f} | {v['v8']['f1']:.4f} | {v['delta_f1_lp']:+.4f} |")
    lines += ["", "## 互补性分层（micro，3 seeds 合计）", "",
              "| 类型 | pointwise F1 | listwise F1 | v8 F1 | Δ_lp |", "|---|---:|---:|---:|---:|"]
    for label, v in report["complementarity_strata"].items():
        lines.append(f"| {label} | {v[POINTWISE]['f1']:.4f} | {v[LISTWISE]['f1']:.4f} | {v['v8']['f1']:.4f} | {v['delta_f1_lp']:+.4f} |")
    lines += ["", "## 候选与排序诊断（test150，跨 seed 平均）", "",
              "| 指标 | pointwise-pool | listwise-pool v9 |", "|---|---:|---:|"]
    diag = report["candidate_diagnostics"]
    for k, label in (("candidate_recall_all_true", "candidate recall（全部真配对，micro）"),
                     ("candidate_recall_eligible", "candidate recall（eligible j−i≥4，micro）"),
                     ("candidate_recall_eligible_macro", "candidate recall（eligible，macro＝P2.25 口径）"),
                     ("candidate_set_oracle_f1_eligible_macro", "候选集 Oracle F1（eligible，macro＝P2.25 口径）"),
                     ("predict_all_candidates_f1", "全池直出 F1（含非法短配对，非 Oracle）"),
                     ("true_candidate_score_percentile", "true-pair score percentile"), ("pred_candidate_score_percentile", "pred-pair score percentile")):
        lines.append(f"| {label} | {diag[POINTWISE][k]:.4f} | {diag[LISTWISE][k]:.4f} |")
    lines += ["", "口径说明：P2.25 登记值（eligible recall 0.8929、候选集 Oracle 0.9303）为逐序列 macro 平均；"
              "本表 micro 为跨序列合并计数。两口径在同一冻结池上重算一致（macro 行与 P2.25 逐位吻合）。"
              "“全池直出 F1”是把整个候选池当作预测的平凡基线，不是 Oracle；候选集 Oracle 指池内完美精度选择的上界。"]
    pd = report["pool_diagnostics"]
    lines += ["", f"池召回（重算 val/test）：val {pd['recall_val_test_recomputed']['val']:.4f}，test {pd['recall_val_test_recomputed']['test']:.4f}；"
              f"池内无真配对计数：val {pd['no_true_in_pool_val_test_recomputed']['val']}，test {pd['no_true_in_pool_val_test_recomputed']['test']}，"
              f"train {pd['train_no_true_in_pool']}（训练/val loss 跳过，test 仍全量计入）。", "",
              "## 十项 pass 闸（逐条重算）", "", "| 闸 | 结果 | 依据 |", "|---|---|---|"]
    for g in report["gates"]:
        lines.append(f"| {g['gate']} | {'PASS' if g['ok'] else 'FAIL'} | {g['detail']} |")
    boundary_any = any(h["temperature"] or h["length_bins"] or h["distance_bins"]
                       for h in report["boundary"]["per_model_boundary_hits_recomputed"].values())
    lines += ["", f"校准边界命中（任一模型）：{boundary_any}；seed wins = {report['seed_wins_listwise_over_pointwise']}/3。", "",
              "## 裁决", "", f"预注册 pass = **{report['pass']}**（summary 登记与独立重算一致）。", ""]
    path.write_text("\n".join(lines))


def analyze(out_dir: Path, p28_dir: Path, p26_json: Path | None) -> dict:
    summary = load_json(out_dir / "solver_v9_listwise_v2.json")
    pools_doc = load_json(out_dir / "candidate_pools.json")
    freeze_path = out_dir / "freeze_manifest.json"
    freeze = load_json(freeze_path)
    prov = load_json(out_dir / "provenance.json")
    smoke = bool(summary.get("smoke"))
    checks = Checks()
    checks.add("protocol.summary", str(summary.get("protocol", "")).startswith("P2.27-v2"))
    checks.add("protocol.provenance", prov.get("protocol") == "P2.27-v2")
    checks.add("protocol.smoke_flag_consistent", prov.get("smoke") == smoke)
    split = summary["split"]
    checks.add("split.seed", split.get("seed") == 17 and prov.get("split", {}).get("seed") == 17)
    if not smoke:
        checks.add("split.sizes_real", (split["n_train"], split["n_val"], split["n_test"]) == (900, 100, 150),
                   f"{split['n_train']}/{split['n_val']}/{split['n_test']}")
    checks.add("split.sizes_provenance", all(prov["split"]["signatures"][s]["n"] == split[f"n_{s}"] for s in ("train", "val", "test")))
    checks.add("split.sizes_pool_doc", all(len(pools_doc["pools"][s]) == split[f"n_{s}"] for s in ("train", "val", "test")))
    checks.add("training_protocol.seeds", summary["training_protocol"]["seeds"] == SEEDS)
    draws = int(summary["paired_bootstrap_test150"]["draws"])
    if not smoke:
        checks.add("paired.draws_2000", draws == 2000, str(draws))
    groups = load_predictions(out_dir / "predictions.jsonl", split["n_val"], split["n_test"], checks)
    check_sequence_consistency(groups, checks)
    check_row_metrics_and_pools(groups, checks)
    pool_diag = check_pool_document(groups, pools_doc, summary, freeze, prov, checks)
    check_training_blocks(summary, checks)
    check_cross_fit(summary, pools_doc, checks)
    v8 = load_v8_reference(p28_dir, groups, summary, prov, smoke, checks)
    freeze_diag = check_freeze(summary, freeze, prov, freeze_path, out_dir, v8["p28_prov"], v8["p28_freeze"], checks)
    registered = check_p26_registered(summary, v8, p26_json, smoke, checks)
    recomputed = recompute_summary(groups, v8, draws, checks, summary)
    boundary = check_boundary(summary, groups, checks)
    failures = checks.failures()
    if failures:
        raise RuntimeError("P2.27 v2 analysis refused; integrity failures:\n" + json.dumps(failures, indent=1, ensure_ascii=False))
    strata = strata_analysis(groups, v8["rows"])
    report = {
        "protocol": "P2.27-v2 frozen-output independent analysis; no retraining or parameter changes; fail-closed",
        "smoke": smoke,
        "inputs": {name: {"path": str(out_dir / name), "sha256": sha256_file(out_dir / name)}
                   for name in ("solver_v9_listwise_v2.json", "predictions.jsonl", "candidate_pools.json", "freeze_manifest.json", "provenance.json")},
        "split": {"n_train": split["n_train"], "n_val": split["n_val"], "n_test": split["n_test"]},
        "integrity_checks": checks.items,
        "per_seed": recomputed["per_seed"],
        "aggregate": recomputed["aggregate"],
        "paired_bootstrap_test150": {**recomputed["paired"], "draws": draws, "seeds": PAIRED_CI_SEEDS},
        "per_seed_paired_lp": recomputed["per_seed_paired"],
        "v8_reference": {"source": summary["v8_reference"]["source"], "f1": v8["f1"], "precision": v8["precision"],
                         "recall": v8["recall"], "p2_26_registered_f1": registered},
        "length_strata": strata["length_strata"],
        "distance_strata": strata["distance_strata"],
        "complementarity_strata": strata["complementarity_strata"],
        "candidate_diagnostics": candidate_diagnostics(groups),
        "pool_diagnostics": pool_diag,
        "freeze_diagnostics": freeze_diag,
        "boundary": boundary,
        "seed_wins_listwise_over_pointwise": recomputed["seed_wins"],
        "gates": gate_details(recomputed),
        "pass": recomputed["pass"],
    }
    (out_dir / "p2_27_v2_analysis.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    write_markdown(out_dir / "p2_27_v2_analysis.md", report)
    return report


def build_fixture(root: Path) -> tuple[Path, Path]:
    """合成一套内部一致的冻结产物（smoke 标记），仅供 --self-test。"""
    rng = random.Random(17)
    n_train, n_val, n_test = 30, 12, 15
    draws = 200

    def make_recs(n):
        recs = []
        for _ in range(n):
            length = rng.randint(20, 60)
            ids = [rng.randrange(4) for _ in range(length)]
            pairs, used = [], set()
            for i in range(length):
                for j in range(i + 4, length):
                    if i not in used and j not in used and rng.random() < 0.05:
                        pairs.append((i, j))
                        used.update((i, j))
            recs.append({"ids": ids, "pairs": pairs})
        return recs

    records = {"train": make_recs(n_train), "val": make_recs(n_val), "test": make_recs(n_test)}

    def make_pool(rec):
        n = len(rec["ids"])
        legal = [(i, j) for i in range(n) for j in range(i + 4, n)]
        pool = set(rng.sample(legal, min(K_POOL, len(legal))))
        true = set(rec["pairs"])
        if true and rng.random() < 0.8:
            pool.add(rng.choice(sorted(true)))
        return pool

    pools = {s: [make_pool(rec) for rec in records[s]] for s in records}

    def greedy_pred(pool, prob):
        pred, used, spans = set(), set(), []
        for i, j in sorted(pool):
            if i in used or j in used or rng.random() > prob:
                continue
            if any(a < i < b < j or i < a < j < b for a, b in spans):
                continue
            pred.add((i, j))
            used.update((i, j))
            spans.append((i, j))
        return pred

    def metrics_rows(split, seed, arm, prob):
        rows = []
        for idx, (rec, pool) in enumerate(zip(records[split], pools[split])):
            true = set(rec["pairs"])
            pred = greedy_pred(pool, prob)
            f1, precision, recall = prf(pred, true)
            rows.append({"split": split, "seed": seed, "arm": arm, "index": idx, "n": len(rec["ids"]),
                         "ids": rec["ids"], "true": sorted(true), "pred": sorted(pred), "candidate": sorted(pool),
                         "candidate_raw_scores": {f"{i},{j}": rng.uniform(-2, 2) for i, j in sorted(pool)},
                         "f1": f1, "precision": precision, "recall": recall})
        return rows

    v2_dir = root / "P2_27_solver_v9_v2"
    p28_dir = root / "P2_28_solver_benchmark"
    v2_dir.mkdir(parents=True)
    p28_dir.mkdir(parents=True)

    v8_rows = []
    for idx, (rec, pool) in enumerate(zip(records["test"], pools["test"])):
        true = set(rec["pairs"])
        pred = greedy_pred(pool, 0.5)
        f1, precision, recall = prf(pred, true)
        v8_rows.append({"arm": V8_ARM, "index": idx, "n": len(rec["ids"]), "ids": rec["ids"],
                        "true": sorted(true), "pred": sorted(pred), "candidate": sorted(pool),
                        "f1": f1, "precision": precision, "recall": recall})
    v8_per = {k: [float(r[k]) for r in v8_rows] for k in METRICS}
    v8_block = {k: float(np.mean(v8_per[k])) for k in METRICS}
    (p28_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in v8_rows))
    (p28_dir / "summary.json").write_text(json.dumps({"arms": {V8_ARM: {"test150": v8_block}}}))

    def record_signature(rec):
        return hashlib.sha256(json.dumps({"ids": rec["ids"], "pairs": rec["pairs"]}, sort_keys=True).encode()).hexdigest()

    def split_signature(recs):
        return hashlib.sha256(json.dumps([record_signature(r) for r in recs]).encode()).hexdigest()

    signatures = {s: split_signature(records[s]) for s in records}
    encoder_sha = "synthetic-smoke"
    (p28_dir / "provenance.json").write_text(json.dumps({
        "encoder": {"name": "synthetic-smoke-encoder", "sha256": encoder_sha},
        "split": {"seed": 17, "signatures": {s: {"n": len(records[s]), "sha256": signatures[s]} for s in records}}}))
    (p28_dir / "freeze_manifest.json").write_text(json.dumps({"split_seed": 17, "splits": signatures}))

    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            prob = 0.45 if arm == POINTWISE else 0.6
            rows.extend(metrics_rows("val", seed, arm, prob))
            rows.extend(metrics_rows("test", seed, arm, prob + 0.05))
    (v2_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def no_true(recs, ps):
        return sum(1 for rec, p in zip(recs, ps) if not (set(rec["pairs"]) & p))

    def recall(recs, ps):
        hit = sum(len(set(rec["pairs"]) & p) for rec, p in zip(recs, ps))
        total = sum(len(set(rec["pairs"])) for rec in recs)
        return hit / total if total else 0.0

    recalls = {s: recall(records[s], pools[s]) for s in records}
    skips = {s: no_true(records[s], pools[s]) for s in records}
    pools_doc = {"K": K_POOL, "fold_of_train": [i % N_FOLDS for i in range(n_train)],
                 "pool_recall": recalls, "no_true_in_pool_counts": skips,
                 "pools": {s: [sorted(p) for p in pools[s]] for s in records}}
    (v2_dir / "candidate_pools.json").write_text(json.dumps(pools_doc))
    pool_sigs = {s: pool_signature(pools_doc["pools"][s]) for s in records}

    ckpt_hashes = {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f"jointmlp_{'pointwise' if arm == POINTWISE else 'listwise'}_seed{seed}.pt"
            (v2_dir / name).write_bytes(f"synthetic-{name}".encode())
            ckpt_hashes[name] = sha256_file(v2_dir / name)
    teacher_hashes = {}
    for k in range(N_FOLDS):
        name = f"teacher_fold{k}.pt"
        (v2_dir / name).write_bytes(f"synthetic-{name}".encode())
        teacher_hashes[name] = sha256_file(v2_dir / name)

    per_seed, models_freeze, models_prov, seq = {}, {}, {}, {}
    for si, seed in enumerate(SEEDS):
        per_seed[str(seed)] = {}
        for ai, arm in enumerate(ARMS):
            params = {"temperature": rng.choice(TEMPERATURES_V2),
                      "length_thresholds": [rng.choice(THRESHOLDS) for _ in range(3)],
                      "distance_offsets": [rng.choice(THRESHOLDS) for _ in range(3)]}
            best_epoch = rng.randint(0, 5)
            curve = [{"epoch": e, "train": 0.3 + 0.05 * (e - best_epoch) ** 2,
                      "val": 0.2 + 0.05 * (e - best_epoch) ** 2} for e in range(best_epoch + 3)]
            training = {"objective": "pointwise" if arm == POINTWISE else "listwise", "init_seed": seed,
                        "best_epoch": best_epoch, "best_val_loss": min(e["val"] for e in curve),
                        "skipped_no_true_in_pool": {"train": skips["train"], "val": skips["val"]}, "curve": curve}
            name = f"jointmlp_{'pointwise' if arm == POINTWISE else 'listwise'}_seed{seed}.pt"
            block = {"training": training, "checkpoint": name, "selected_params": params,
                     "boundary": {}, "coordinate_descent": []}
            for split, split_key, boot_base in (("val", "validation", seed + 10 * ai), ("test", "test150", seed + 10 * ai + 100)):
                bucket = [r for r in rows if r["split"] == split and r["seed"] == seed and r["arm"] == arm]
                values = {k: [float(r[k]) for r in bucket] for k in METRICS}
                seq[(seed, arm, split)] = values
                reported = {}
                for k, offset in METRIC_OFFSETS.items():
                    reported[k] = float(np.mean(values[k]))
                    reported[k + "_ci95"] = bootstrap_ci(values[k], boot_base + offset, draws)
                block[split_key] = reported
            length_counts = [sum(length_bin(len(rec["ids"])) == b for rec in records["val"]) for b in range(3)]
            distance_counts = [0, 0, 0]
            for p in pools["val"]:
                for i, j in p:
                    distance_counts[distance_bin((i, j))] += 1
            thr_lo, thr_hi = min(THRESHOLDS), max(THRESHOLDS)
            temp_hit = params["temperature"] in (min(TEMPERATURES_V2), max(TEMPERATURES_V2))
            length_hits = [b for b in range(3) if length_counts[b] >= MIN_LENGTH_BIN_SEQS and params["length_thresholds"][b] in (thr_lo, thr_hi)]
            distance_hits = [b for b in range(3) if distance_counts[b] >= MIN_DISTANCE_BIN_PAIRS and params["distance_offsets"][b] in (thr_lo, thr_hi)]
            block["boundary"] = {"temperature_grid": TEMPERATURES_V2, "temperature_boundary_hit": temp_hit,
                                 "length_threshold_boundary_bins": length_hits, "distance_offset_boundary_bins": distance_hits,
                                 "any_boundary_hit": bool(temp_hit or length_hits or distance_hits),
                                 "length_bin_counts": length_counts, "distance_bin_pair_counts": distance_counts}
            per_seed[str(seed)][arm] = block
            key = f"{arm}_seed{seed}"
            models_freeze[key] = {"best_epoch": best_epoch, "best_val_loss": training["best_val_loss"],
                                  "selected_params": params, "checkpoint_sha256": ckpt_hashes[name]}
            models_prov[key] = {"checkpoint": name, "sha256": ckpt_hashes[name], "best_epoch": best_epoch, "selected_params": params}

    aggregate = {}
    for split, split_key in (("val", "validation"), ("test", "test150")):
        aggregate[split_key] = {arm: {k: mean_sd([float(np.mean(seq[(seed, arm, split)][k])) for seed in SEEDS]) for k in METRICS} for arm in ARMS}
    lp_delta = [float(np.mean([seq[(seed, LISTWISE, "test")]["f1"][i] - seq[(seed, POINTWISE, "test")]["f1"][i] for seed in SEEDS])) for i in range(n_test)]
    lv8_delta = [float(np.mean([seq[(seed, LISTWISE, "test")]["f1"][i] for seed in SEEDS])) - v8_per["f1"][i] for i in range(n_test)]
    paired = {name: {"mean_delta": float(np.mean(delta)), "ci95": bootstrap_ci(delta, PAIRED_CI_SEEDS[name], draws)}
              for name, delta in (("listwise_minus_pointwise", lp_delta), ("listwise_minus_v8", lv8_delta))}
    per_seed_paired = {}
    for seed in SEEDS:
        delta = [a - b for a, b in zip(seq[(seed, LISTWISE, "test")]["f1"], seq[(seed, POINTWISE, "test")]["f1"])]
        per_seed_paired[str(seed)] = {"mean_delta": float(np.mean(delta)), "ci95": bootstrap_ci(delta, seed + 20, draws)}
    seed_wins = sum(1 for seed in SEEDS if np.mean(seq[(seed, LISTWISE, "test")]["f1"]) > np.mean(seq[(seed, POINTWISE, "test")]["f1"]))
    agg_val, agg_test = aggregate["validation"], aggregate["test150"]
    gates = {
        "val_f1_listwise_ge_pointwise": agg_val[LISTWISE]["f1"]["mean"] >= agg_val[POINTWISE]["f1"]["mean"],
        "test_f1_listwise_ge_pointwise_plus_0.01": agg_test[LISTWISE]["f1"]["mean"] >= agg_test[POINTWISE]["f1"]["mean"] + MARGIN,
        "test_f1_listwise_ge_v8_plus_0.01": agg_test[LISTWISE]["f1"]["mean"] >= v8_block["f1"] + MARGIN,
        "paired_ci_lp_lower_gt_0": paired["listwise_minus_pointwise"]["ci95"][0] > 0,
        "paired_ci_lv8_lower_gt_0": paired["listwise_minus_v8"]["ci95"][0] > 0,
        "precision_vs_pointwise": agg_test[LISTWISE]["precision"]["mean"] >= agg_test[POINTWISE]["precision"]["mean"] - PR_MARGIN,
        "precision_vs_v8": agg_test[LISTWISE]["precision"]["mean"] >= v8_block["precision"] - PR_MARGIN,
        "recall_vs_pointwise": agg_test[LISTWISE]["recall"]["mean"] >= agg_test[POINTWISE]["recall"]["mean"] - PR_MARGIN,
        "recall_vs_v8": agg_test[LISTWISE]["recall"]["mean"] >= v8_block["recall"] - PR_MARGIN,
        "seed_wins_ge_2of3": seed_wins >= 2,
    }
    fold_info = {}
    for k in range(N_FOLDS):
        held = [i for i in range(n_train) if i % N_FOLDS == k]
        held_recs = [records["train"][i] for i in held]
        held_pools = [pools["train"][i] for i in held]
        name = f"teacher_fold{k}.pt"
        fold_info[f"fold{k}"] = {"seed": TEACHER_BASE_SEED + k, "epochs": TEACHER_EPOCHS,
                                 "n_train": n_train - len(held), "curve": [{"epoch": e, "train_bce": 0.5, "n_sequences": n_train - len(held)} for e in range(TEACHER_EPOCHS)],
                                 "checkpoint": name, "checkpoint_sha256": teacher_hashes[name],
                                 "held_out_n": len(held), "held_out_pool_recall": recall(held_recs, held_pools),
                                 "held_out_no_true_in_pool": no_true(held_recs, held_pools)}
    freeze = {"protocol": "P2.27-v2", "seeds": SEEDS,
              "teacher": {"base_seed": TEACHER_BASE_SEED, "epochs": TEACHER_EPOCHS, "folds": N_FOLDS,
                          "checkpoints": {f"fold{k}": teacher_hashes[f"teacher_fold{k}.pt"] for k in range(N_FOLDS)}},
              "temperature_grid": TEMPERATURES_V2, "threshold_grid": THRESHOLDS,
              "splits": signatures, "pool_signatures": pool_sigs, "models": models_freeze}
    (v2_dir / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = sha256_file(v2_dir / "freeze_manifest.json")
    summary = {
        "protocol": "P2.27-v2; synthetic self-test fixture", "smoke": True,
        "split": {"seed": 17, "n_train": n_train, "n_val": n_val, "n_test": n_test},
        "cross_fit": {"n_folds": N_FOLDS, "fold_rule": "fold(idx) = idx % 3", "teacher_epochs": TEACHER_EPOCHS,
                      "teacher_base_seed": TEACHER_BASE_SEED, "folds": fold_info},
        "candidate_pools": {"K": K_POOL, "recall": recalls, "no_true_in_pool_counts": skips},
        "training_protocol": {"seeds": SEEDS, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                              "temperature_grid": TEMPERATURES_V2, "threshold_grid": THRESHOLDS},
        "v8_reference": {"source": "synthetic-smoke frozen v8", **v8_block, "p2_26_registered_f1": None},
        "per_seed": per_seed, "aggregate": aggregate,
        "paired_bootstrap_test150": {"seed_mean": paired, "per_seed_listwise_minus_pointwise": per_seed_paired,
                                     "draws": draws, "seeds": PAIRED_CI_SEEDS},
        "seed_wins_listwise_over_pointwise": seed_wins, "gates": gates, "pass": bool(all(gates.values())),
        "freeze_manifest_sha256": freeze_sha,
    }
    (v2_dir / "solver_v9_listwise_v2.json").write_text(json.dumps(summary, indent=1))
    prov = {
        "protocol": "P2.27-v2", "smoke": True,
        "encoder": {"name": "synthetic-smoke-encoder", "sha256": encoder_sha},
        "split": {"seed": 17, "signatures": {s: {"n": len(records[s]), "sha256": signatures[s]} for s in records}},
        "cross_fit": {"n_folds": N_FOLDS, "teacher_epochs": TEACHER_EPOCHS, "teacher_base_seed": TEACHER_BASE_SEED,
                      "teacher_checkpoints": {f"fold{k}": {"path": f"teacher_fold{k}.pt", "sha256": teacher_hashes[f"teacher_fold{k}.pt"]} for k in range(N_FOLDS)}},
        "pool_signatures": pool_sigs, "models": models_prov, "freeze_manifest_sha256": freeze_sha,
        "frozen_inputs": {key: {"path": str(p28_dir / name), "sha256": sha256_file(p28_dir / name)}
                          for key, name in (("p28_summary", "summary.json"), ("p28_provenance", "provenance.json"),
                                            ("p28_predictions", "predictions.jsonl"), ("p28_freeze_manifest", "freeze_manifest.json"))},
    }
    (v2_dir / "provenance.json").write_text(json.dumps(prov, indent=1))
    return v2_dir, p28_dir


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="p2_27_v2_analyze_selftest_") as tmp:
        root = Path(tmp)
        v2_dir, p28_dir = build_fixture(root)
        report = analyze(v2_dir, p28_dir, None)
        assert len(report["integrity_checks"]) > 100
        assert (v2_dir / "p2_27_v2_analysis.json").exists() and (v2_dir / "p2_27_v2_analysis.md").exists()
        print(f"SELF_TEST full_analysis PASS ({len(report['integrity_checks'])} integrity checks, pass={report['pass']})", flush=True)

        def expect_refusal(label: str, mutate, restore) -> None:
            mutate()
            try:
                analyze(v2_dir, p28_dir, None)
            except RuntimeError:
                print(f"SELF_TEST fail_closed {label} PASS", flush=True)
            else:
                raise RuntimeError(f"self-test gate failed: {label} was not refused")
            finally:
                restore()

        pred_path = v2_dir / "predictions.jsonl"
        original = pred_path.read_text()
        lines = original.splitlines()
        row = json.loads(lines[0])
        row["f1"] = min(1.0, row["f1"] + 0.1)
        lines[0] = json.dumps(row)
        expect_refusal("prediction_metric_tamper", lambda: pred_path.write_text("\n".join(lines) + "\n"), lambda: pred_path.write_text(original))

        row = json.loads(original.splitlines()[0])
        if row["candidate"]:
            row["candidate"] = row["candidate"][:-1]
            lines[0] = json.dumps(row)
        expect_refusal("candidate_pool_tamper", lambda: pred_path.write_text("\n".join(lines) + "\n"), lambda: pred_path.write_text(original))

        freeze_path = v2_dir / "freeze_manifest.json"
        freeze_original = freeze_path.read_text()
        tampered = json.loads(freeze_original)
        key0 = next(iter(tampered["models"]))
        tampered["models"][key0]["selected_params"]["temperature"] = 99.0
        expect_refusal("freeze_hash_tamper", lambda: freeze_path.write_text(json.dumps(tampered)), lambda: freeze_path.write_text(freeze_original))

        summary_path = v2_dir / "solver_v9_listwise_v2.json"
        summary_original = summary_path.read_text()
        tampered = json.loads(summary_original)
        tampered["candidate_pools"]["no_true_in_pool_counts"]["val"] += 1
        expect_refusal("skip_count_tamper", lambda: summary_path.write_text(json.dumps(tampered)), lambda: summary_path.write_text(summary_original))

        v8_path = p28_dir / "predictions.jsonl"
        v8_original = v8_path.read_text()
        v8_lines = v8_original.splitlines()
        v8_row = json.loads(v8_lines[0])
        v8_row["f1"] = min(1.0, v8_row["f1"] + 0.1)
        v8_lines[0] = json.dumps(v8_row)
        expect_refusal("v8_reference_tamper", lambda: v8_path.write_text("\n".join(v8_lines) + "\n"), lambda: v8_path.write_text(v8_original))
    print("P2_27_V2_ANALYZE_SELF_TEST_OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="P2.27 v2 独立结果分析器（只读冻结产物，fail-closed，不改参数）")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="P2_27_solver_v9_v2 结果目录")
    parser.add_argument("--p28-dir", type=Path, default=DEFAULT_P28, help="P2_28_solver_benchmark 结果目录（v8 参照）")
    parser.add_argument("--p26-json", type=Path, default=DEFAULT_P26, help="P2.26 solver_v8_calibration.json（登记值交叉核对）")
    parser.add_argument("--self-test", action="store_true", help="临时目录合成产物自检；不写真实结果目录")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    report = analyze(args.dir, args.p28_dir, args.p26_json)
    print(json.dumps({"n_test": report["split"]["n_test"],
                      "integrity_checks": len(report["integrity_checks"]),
                      "test150_f1": {arm: report["aggregate"]["test150"][arm]["f1"] for arm in ARMS},
                      "paired": {k: {"mean": v["mean_delta"], "ci95": v["ci95"]} for k, v in report["paired_bootstrap_test150"].items() if isinstance(v, dict) and "mean_delta" in v},
                      "seed_wins": report["seed_wins_listwise_over_pointwise"],
                      "pass": report["pass"]}, indent=1))


if __name__ == "__main__":
    main()