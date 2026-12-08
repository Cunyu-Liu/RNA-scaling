from __future__ import annotations

"""P2.28 erratum: deterministic S1_bilinear_greedy legal-distance correction.

The original decode_eff greedy branch called p2_15.mutual_best without the
j-i>=4 legal-distance mask that the DP branch enforces via nussinov(min_loop=3),
producing 98 illegal test150 predictions for S1. This script re-decodes ONLY S1
from the frozen bilinear_avg4 checkpoint + avg4 test hidden cache at the frozen
validation threshold, recomputes its five test150 metrics + bootstrap CIs, and
replaces only the S1 rows in predictions.jsonl and the S1 test150 block +
deployable ranking in summary.json. No retraining, no threshold re-selection,
no GPU training pipeline. All other arms must remain byte-identical.

Fail-closed gates: protocol/11-arm/150-sequence structure; test-split record
signatures must agree across freeze manifest, provenance and cache manifest;
checkpoint and encoder sha256 must match provenance; the UNMASKED old greedy
decode must exactly reproduce all 150 stored S1 predictions and the stored
metrics/CIs before any write. Originals are backed up as *.pre_s1_correction.*
and a second correction is refused.

Solver functions are reused from the staging sources, never re-implemented:
full module import when the environment allows it, otherwise AST extraction of
the exact original definitions (pure numpy/torch defs only). --dry-run performs
read-only checks and writes nothing; --smoke builds a tiny synthetic result
directory and exercises the correction, backup and refusal logic on CPU.
"""

import argparse
import ast
import hashlib
import json
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

STAGING = Path(__file__).resolve().parent
DEFAULT_DIR = STAGING.parent / "results" / "P2_28_solver_benchmark"
S1 = "S1_bilinear_greedy"
BACKUP_TAG = "pre_s1_correction"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _extract_defs(path: Path, names: list[str], g: dict) -> dict:
    src = path.read_text()
    tree = ast.parse(src)
    segs: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            segs[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    segs[target.id] = ast.get_source_segment(src, node)
    missing = [name for name in names if name not in segs]
    if missing:
        raise RuntimeError(f"cannot extract {missing} from {path}; fail-closed")
    import __future__

    for name in names:
        code = compile(segs[name], str(path), "exec", flags=__future__.annotations.compiler_flag)
        exec(code, g)
    return {name: g[name] for name in names}


def load_api() -> tuple[types.SimpleNamespace, str, dict]:
    files = {
        "p2_28": STAGING / "p2_28_solver_benchmark.py",
        "p2_25": STAGING / "p2_25_solver_candidate_recall.py",
        "p2_15": STAGING / "p2_15_solver_comparison.py",
        "p2_20": STAGING / "p2_20_solver_v3.py",
    }
    for path in files.values():
        if not path.exists():
            raise RuntimeError(f"required solver source missing: {path}")
    hashes = {str(path): sha256_file(path) for path in files.values()}
    try:
        if str(STAGING) not in sys.path:
            sys.path.insert(0, str(STAGING))
        import p2_28_solver_benchmark as bench

        api = types.SimpleNamespace(
            mutual_best=bench.p15.mutual_best,
            pos_f1=bench.p15.pos_f1,
            normalize_pairs=bench.p25.normalize_pairs,
            prf=bench.p25.prf,
            bootstrap_ci=bench.p25.bootstrap_ci,
            nussinov=bench.p25.nussinov,
            Bilinear=bench.p20.Bilinear,
            decode_eff=bench.decode_eff,
            evaluate_preds=bench.evaluate_preds,
            report=bench.report,
            paired_position_f1=bench.paired_position_f1,
            record_signature=bench.record_signature,
            split_signature=bench.split_signature,
            ARM_ORDER=bench.ARM_ORDER,
            METRIC_OFFSETS=bench.METRIC_OFFSETS,
            BOOTSTRAP_BASE=bench.BOOTSTRAP_BASE,
        )
        return api, "import", hashes
    except ImportError:
        g15 = {"np": np}
        f15 = _extract_defs(files["p2_15"], ["mutual_best", "pos_f1"], g15)
        g25 = {"np": np}
        f25 = _extract_defs(files["p2_25"], ["normalize_pairs", "prf", "bootstrap_ci", "nussinov"], g25)
        g20 = {"torch": torch, "nn": nn}
        f20 = _extract_defs(files["p2_20"], ["Bilinear"], g20)
        ns15 = types.SimpleNamespace(**f15)
        ns25 = types.SimpleNamespace(**f25)
        g28 = {"np": np, "json": json, "hashlib": hashlib, "p25": ns25, "p15": ns15}
        f28 = _extract_defs(
            files["p2_28"],
            ["METRIC_OFFSETS", "ARM_ORDER", "BOOTSTRAP_BASE", "record_signature", "split_signature",
             "paired_position_f1", "evaluate_preds", "report", "decode_eff"],
            g28,
        )
        api = types.SimpleNamespace(**f15, **f25, **f20, **f28)
        return api, "ast_extract", hashes


def illegal_pairs(pred) -> list[tuple[int, int]]:
    return [(int(i), int(j)) for i, j in pred if int(j) - int(i) < 4]


def load_result_dir(dir_path: Path, api, expect_smoke: bool, expect_split: tuple[int, int, int]) -> dict:
    paths = {name: dir_path / f"{name}.json" for name in ("freeze_manifest", "summary", "provenance")}
    paths["predictions"] = dir_path / "predictions.jsonl"
    for name, path in paths.items():
        if not path.exists():
            raise RuntimeError(f"required result file missing: {path}")
    for name in ("predictions", "summary", "provenance"):
        stem = paths[name].stem
        suffix = paths[name].suffix
        backup = dir_path / f"{stem}.{BACKUP_TAG}{suffix}"
        if backup.exists():
            raise RuntimeError(f"backup already exists: {backup}; refusing a second correction")

    freeze = json.loads(paths["freeze_manifest"].read_text())
    summary = json.loads(paths["summary"].read_text())
    provenance = json.loads(paths["provenance"].read_text())
    if "s1_correction" in provenance:
        raise RuntimeError("provenance already carries s1_correction; refusing a second correction")
    if freeze.get("protocol") != "P2.28" or provenance.get("protocol") != "P2.28":
        raise RuntimeError("protocol mismatch; expected P2.28")
    if not str(summary.get("protocol", "")).startswith("P2.28"):
        raise RuntimeError("summary protocol mismatch; expected P2.28")
    if provenance.get("smoke") is not expect_smoke or summary.get("smoke") is not expect_smoke:
        raise RuntimeError(f"smoke flag mismatch; expected smoke={expect_smoke}")
    n_train, n_val, n_test = expect_split
    if summary.get("split") != {"seed": 17, "n_train": n_train, "n_val": n_val, "n_test": n_test}:
        raise RuntimeError(f"summary split mismatch; expected {expect_split}")
    if freeze.get("split_seed") != 17:
        raise RuntimeError("freeze split seed mismatch; expected 17")

    raw = paths["predictions"].read_bytes()
    lines = raw.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    arms_seen: list[str] = []
    for row in rows:
        if not arms_seen or arms_seen[-1] != row["arm"]:
            if row["arm"] in arms_seen:
                raise RuntimeError("prediction rows are not grouped by arm")
            arms_seen.append(row["arm"])
    if arms_seen != list(api.ARM_ORDER):
        raise RuntimeError(f"arm set/order mismatch: {arms_seen}")
    blocks: dict[str, list[int]] = {name: [] for name in api.ARM_ORDER}
    for pos, row in enumerate(rows):
        blocks[row["arm"]].append(pos)
    for name, positions in blocks.items():
        if len(positions) != n_test:
            raise RuntimeError(f"arm {name} has {len(positions)} rows; expected {n_test}")
        if [rows[p]["index"] for p in positions] != list(range(n_test)):
            raise RuntimeError(f"arm {name} indices are not 0..{n_test - 1}")

    ref_rows = [rows[p] for p in blocks[api.ARM_ORDER[0]]]
    for name in api.ARM_ORDER[1:]:
        for ref, pos in zip(ref_rows, blocks[name]):
            row = rows[pos]
            if row["ids"] != ref["ids"] or row["true"] != ref["true"] or row["n"] != ref["n"]:
                raise RuntimeError(f"ids/true/n disagree between arms at index {ref['index']} ({name})")
    records = [{"ids": row["ids"], "pairs": [tuple(p) for p in row["true"]]} for row in ref_rows]
    for rec, row in zip(records, ref_rows):
        if len(rec["ids"]) != row["n"]:
            raise RuntimeError("record length mismatch vs stored n")
    test_sig = api.split_signature(records)
    if freeze["splits"]["test"] != test_sig:
        raise RuntimeError("reconstructed test split signature != freeze manifest")
    prov_sig = provenance["split"]["signatures"]["test"]
    if prov_sig["sha256"] != test_sig or prov_sig["n"] != n_test:
        raise RuntimeError("reconstructed test split signature != provenance")
    if set(freeze["arms"].keys()) != set(api.ARM_ORDER):
        raise RuntimeError("freeze manifest arm set mismatch")
    s1_freeze = freeze["arms"][S1]
    if s1_freeze["decoder"] != "greedy" or s1_freeze["threshold"] is None:
        raise RuntimeError("S1 frozen decoder/threshold unexpected")
    threshold = float(s1_freeze["threshold"])
    if provenance["arms"][S1]["threshold"] != threshold:
        raise RuntimeError("S1 threshold disagrees between freeze manifest and provenance")
    if summary["arms"][S1]["decision"]["threshold"] != threshold:
        raise RuntimeError("S1 threshold disagrees between freeze manifest and summary")
    if summary["arms"][S1]["decision"]["decoder"] != "greedy":
        raise RuntimeError("S1 summary decoder unexpected")

    illegal_by_arm = {name: sum(len(illegal_pairs(rows[p]["pred"])) for p in positions) for name, positions in blocks.items()}
    for name, count in illegal_by_arm.items():
        if name != S1 and count != 0:
            raise RuntimeError(f"arm {name} unexpectedly has {count} illegal predictions; correction scope is S1 only")

    return {
        "paths": paths, "freeze": freeze, "summary": summary, "provenance": provenance,
        "raw": raw, "lines": lines, "rows": rows, "blocks": blocks, "records": records,
        "test_sig": test_sig, "threshold": threshold, "illegal_by_arm": illegal_by_arm,
    }


def redecode_s1(ctx: dict, api, device: str, draws: int) -> dict:
    dir_path = ctx["paths"]["predictions"].parent
    provenance = ctx["provenance"]
    ckpt = dir_path / "bilinear_avg4.pt"
    cache = dir_path / "hidden_cache"
    manifest_path = cache / "manifest.json"
    if not ckpt.exists() or not manifest_path.exists():
        raise RuntimeError(f"missing frozen artifacts: {ckpt} / {manifest_path}")
    ckpt_sha = sha256_file(ckpt)
    if ckpt_sha != provenance["arms"][S1]["checkpoint_sha256"]:
        raise RuntimeError("bilinear_avg4.pt sha256 != provenance S1 checkpoint_sha256")
    manifest = json.loads(manifest_path.read_text())
    rep = provenance["representation"]
    if manifest.get("protocol") != "P2.28":
        raise RuntimeError("cache manifest protocol mismatch")
    if manifest.get("model") != rep["model"] or manifest.get("encoder_weight_sha256") != rep["encoder_weight_sha256"]:
        raise RuntimeError("cache manifest model/encoder sha mismatch")
    if manifest.get("encoder_weight_sha256") != provenance["encoder"]["sha256"]:
        raise RuntimeError("cache manifest encoder sha != provenance encoder sha")
    if manifest.get("maxnt") != rep["maxnt"] or manifest.get("layers", {}).get("avg4") != rep["layers"]["avg4"]:
        raise RuntimeError("cache manifest maxnt/avg4 layers mismatch")
    if manifest["splits"]["test"] != [api.record_signature(rec) for rec in ctx["records"]]:
        raise RuntimeError("cache manifest test signatures != reconstructed records")

    hidden = []
    for idx, rec in enumerate(ctx["records"]):
        path = cache / f"avg4_test_{idx:04d}.npy"
        if not path.exists():
            raise RuntimeError(f"missing hidden cache array: {path}")
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[0] != len(rec["ids"]):
            raise RuntimeError(f"hidden cache shape mismatch at {path}")
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite hidden cache at {path}")
        hidden.append(arr)
    d = hidden[0].shape[1]
    torch.manual_seed(0)
    net = api.Bilinear(d).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    net.eval()

    threshold = ctx["threshold"]
    arm_index = list(api.ARM_ORDER).index(S1)
    stored_preds = [{(int(i), int(j)) for i, j in ctx["rows"][p]["pred"]} for p in ctx["blocks"][S1]]
    old_preds, new_preds = [], []
    with torch.no_grad():
        for idx, (arr, rec) in enumerate(zip(hidden, ctx["records"])):
            mat = net.score(torch.tensor(arr, device=device)).float().cpu().numpy()
            scored = mat[mat > -1e8]
            if not np.isfinite(scored).all():
                raise RuntimeError(f"non-finite S1 scores at test index {idx}")
            old = {(int(i), int(j)) for i, j in api.normalize_pairs(api.mutual_best(mat, threshold))}
            if old != stored_preds[idx]:
                raise RuntimeError(
                    f"old-greedy reproduction gate failed at test index {idx}: "
                    f"recomputed {len(old)} pairs vs stored {len(stored_preds[idx])}; "
                    "checkpoint/cache/threshold/device do not reproduce the stored S1 predictions"
                )
            new = api.decode_eff(mat, threshold, "greedy")
            if illegal_pairs(new):
                raise RuntimeError(f"corrected decode still illegal at test index {idx}")
            old_preds.append(old)
            new_preds.append(new)

    old_metrics = api.evaluate_preds(old_preds, ctx["records"])
    old_report = api.report(old_metrics, arm_index, draws)
    stored_report = ctx["summary"]["arms"][S1]["test150"]
    for key, value in old_report.items():
        stored = stored_report[key]
        if isinstance(value, list):
            if max(abs(a - b) for a, b in zip(value, stored)) > 1e-9:
                raise RuntimeError(f"old {key} CI does not match summary (draws={draws}?)")
        elif abs(value - stored) > 1e-9:
            raise RuntimeError(f"old {key} does not match summary (draws={draws}?)")
    for key in api.METRIC_OFFSETS:
        for pos, value in zip(ctx["blocks"][S1], old_metrics["per_sequence"][key]):
            if abs(ctx["rows"][pos][key] - value) > 1e-12:
                raise RuntimeError(f"stored per-sequence {key} mismatch at row {pos}")

    new_metrics = api.evaluate_preds(new_preds, ctx["records"])
    new_report = api.report(new_metrics, arm_index, draws)
    return {
        "old_preds": old_preds, "new_preds": new_preds,
        "old_report": old_report, "new_report": new_report,
        "new_metrics": new_metrics, "ckpt_sha": ckpt_sha,
        "cache_manifest_sha": sha256_file(manifest_path),
    }


def build_outputs(ctx: dict, api, redecode: dict, draws: int, device: str, api_mode: str, source_hashes: dict) -> dict:
    rows, lines, blocks = ctx["rows"], ctx["lines"], ctx["blocks"]
    summary, provenance = ctx["summary"], ctx["provenance"]
    per = redecode["new_metrics"]["per_sequence"]
    new_lines = list(lines)
    for k, pos in enumerate(blocks[S1]):
        row = dict(rows[pos])
        row["pred"] = sorted(redecode["new_preds"][k])
        for key in api.METRIC_OFFSETS:
            row[key] = per[key][k]
        new_lines[pos] = (json.dumps(row) + "\n").encode()

    block_sha_before, block_sha_after = {}, {}
    for name, positions in blocks.items():
        block_sha_before[name] = sha256_bytes(b"".join(lines[p] for p in positions))
        block_sha_after[name] = sha256_bytes(b"".join(new_lines[p] for p in positions))
        if name != S1 and block_sha_before[name] != block_sha_after[name]:
            raise RuntimeError(f"non-S1 arm {name} bytes would change; aborting")
    if block_sha_before[S1] == block_sha_after[S1]:
        raise RuntimeError("S1 bytes unchanged; nothing to correct (unexpected)")

    new_summary = json.loads(json.dumps(summary))
    new_summary["arms"][S1]["test150"] = redecode["new_report"]
    new_summary["arms"][S1]["test150_correction"] = {
        "what": "S1 greedy re-decoded with j-i>=4 legal-distance mask at the frozen threshold; see provenance.s1_correction and prereg erratum 2026-12-08",
        "threshold_unchanged": ctx["threshold"],
        "retrained": False,
    }
    f1_by_arm = {name: (redecode["new_report"]["f1"] if name == S1 else summary["arms"][name]["test150"]["f1"]) for name in api.ARM_ORDER}
    prec_by_arm = {name: (redecode["new_report"]["precision"] if name == S1 else summary["arms"][name]["test150"]["precision"]) for name in api.ARM_ORDER}
    deployable = [name for name in api.ARM_ORDER if summary["arms"][name]["deployable"]]
    ranking = sorted(deployable, key=lambda name: (f1_by_arm[name], prec_by_arm[name]), reverse=True)
    old_others = [name for name in summary["deployable_ranking"] if name != S1]
    new_others = [name for name in ranking if name != S1]
    if old_others != new_others:
        raise RuntimeError("relative order of non-S1 arms would change; aborting")
    new_summary["deployable_ranking"] = ranking
    for name in api.ARM_ORDER:
        if name != S1 and new_summary["arms"][name] != summary["arms"][name]:
            raise RuntimeError(f"summary block of non-S1 arm {name} would change; aborting")
    for key in summary:
        if key not in ("arms", "deployable_ranking") and new_summary[key] != summary[key]:
            raise RuntimeError(f"summary top-level field {key} would change; aborting")

    now = time.time()
    correction = {
        "reason": "decode_eff greedy branch lacked the j-i>=4 legal-distance mask enforced by the DP branch; 98 illegal S1 test150 predictions. Deterministic re-decode only; no retraining, no threshold change.",
        "corrected_arm": S1,
        "correction_script": str(Path(__file__).resolve()),
        "correction_script_sha256": sha256_file(Path(__file__).resolve()),
        "solver_api_mode": api_mode,
        "solver_source_sha256": source_hashes,
        "fixed_solver_script_sha256": source_hashes[str(STAGING / "p2_28_solver_benchmark.py")],
        "old_s1_test150_f1": redecode["old_report"]["f1"],
        "new_s1_test150_f1": redecode["new_report"]["f1"],
        "old_s1_test150": redecode["old_report"],
        "new_s1_test150": redecode["new_report"],
        "illegal_pairs_before": ctx["illegal_by_arm"][S1],
        "illegal_pairs_after": 0,
        "threshold": ctx["threshold"],
        "retrained": False,
        "threshold_changed": False,
        "validation_block_note": "S1 validation metrics and threshold_sweep_val retained as historical values computed with the unmasked greedy; frozen threshold kept unchanged per erratum",
        "bootstrap_draws": draws,
        "device": device,
        "bilinear_avg4_sha256_verified": redecode["ckpt_sha"],
        "hidden_cache_manifest_sha256": redecode["cache_manifest_sha"],
        "test_split_signature": ctx["test_sig"],
        "predictions_arm_block_sha256_before": block_sha_before,
        "predictions_arm_block_sha256_after": block_sha_after,
        "other_arms_bytes_unchanged": True,
        "predictions_sha256_before": sha256_bytes(ctx["raw"]),
        "backups": {},
        "corrected_unix": now,
        "corrected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
    }
    new_provenance = json.loads(json.dumps(provenance))
    new_provenance["s1_correction"] = correction
    return {
        "new_lines": new_lines, "new_summary": new_summary, "new_provenance": new_provenance,
        "correction": correction, "ranking": ranking,
        "block_sha_before": block_sha_before, "block_sha_after": block_sha_after,
    }


def write_outputs(ctx: dict, built: dict) -> None:
    paths = ctx["paths"]
    dir_path = paths["predictions"].parent
    originals = {name: paths[name].read_bytes() for name in ("predictions", "summary", "provenance")}
    for name, payload in originals.items():
        backup = dir_path / f"{paths[name].stem}.{BACKUP_TAG}{paths[name].suffix}"
        if backup.exists():
            raise RuntimeError(f"backup appeared concurrently: {backup}")
        backup.write_bytes(payload)
        built["correction"]["backups"][backup.name] = sha256_bytes(payload)
    built["new_provenance"]["s1_correction"] = built["correction"]

    payloads = {
        "predictions": b"".join(built["new_lines"]),
        "summary": json.dumps(built["new_summary"], indent=1).encode(),
        "provenance": json.dumps(built["new_provenance"], indent=1).encode(),
    }
    for name, payload in payloads.items():
        tmp = paths[name].with_suffix(paths[name].suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(paths[name])

    reread = paths["predictions"].read_bytes().splitlines(keepends=True)
    if len(reread) != len(ctx["lines"]):
        raise RuntimeError("post-write row count mismatch")
    for name, positions in ctx["blocks"].items():
        for pos in positions:
            if name != S1 and reread[pos] != ctx["lines"][pos]:
                raise RuntimeError(f"post-write byte mismatch for {name} row {pos}")
    for pos in ctx["blocks"][S1]:
        row = json.loads(reread[pos])
        if illegal_pairs(row["pred"]):
            raise RuntimeError("post-write S1 row still illegal")
    if json.loads(paths["summary"].read_text()) != built["new_summary"]:
        raise RuntimeError("post-write summary mismatch")
    if json.loads(paths["provenance"].read_text()) != built["new_provenance"]:
        raise RuntimeError("post-write provenance mismatch")


def correct(dir_path: Path, device: str, draws: int, dry_run: bool, expect_smoke: bool, expect_split: tuple[int, int, int]) -> dict:
    api, api_mode, source_hashes = load_api()
    ctx = load_result_dir(dir_path, api, expect_smoke, expect_split)
    artifacts_present = (dir_path / "bilinear_avg4.pt").exists() and (dir_path / "hidden_cache" / "manifest.json").exists()
    report_out = {
        "dir": str(dir_path), "api_mode": api_mode, "dry_run": dry_run,
        "structure_gates": "PASS", "test_split_signature": ctx["test_sig"],
        "s1_threshold_frozen": ctx["threshold"], "illegal_by_arm": ctx["illegal_by_arm"],
    }
    if not artifacts_present:
        if not dry_run:
            raise RuntimeError("bilinear_avg4.pt / hidden_cache missing; formal correction requires the full remote result directory")
        report_out["decode_gates"] = "PENDING (bilinear_avg4.pt / hidden_cache not present locally; run on the remote host)"
        removed = [{(int(i), int(j)) for i, j in ctx["rows"][p]["pred"] if int(j) - int(i) >= 4} for p in ctx["blocks"][S1]]
        est = api.evaluate_preds(removed, ctx["records"])
        report_out["removal_only_estimate"] = {
            "note": "informational lower-bound estimate (drop illegal pairs only); the real correction re-decodes and may also form new legal pairs",
            "s1_f1_if_only_illegal_removed": est["f1"],
            "s1_precision_if_only_illegal_removed": est["precision"],
        }
        print("P2_28_S1_CORRECTION_DRYRUN", json.dumps(report_out, indent=1), flush=True)
        return report_out

    redecode = redecode_s1(ctx, api, device, draws)
    report_out["decode_gates"] = "PASS (old unmasked greedy exactly reproduces all stored S1 predictions; old metrics/CIs match summary)"
    built = build_outputs(ctx, api, redecode, draws, device, api_mode, source_hashes)
    report_out["old_s1_test150"] = redecode["old_report"]
    report_out["new_s1_test150"] = redecode["new_report"]
    report_out["new_deployable_ranking"] = built["ranking"]
    report_out["other_arms_bytes_unchanged"] = True
    if dry_run:
        report_out["would_write"] = False
        print("P2_28_S1_CORRECTION_DRYRUN", json.dumps(report_out, indent=1), flush=True)
        return report_out
    write_outputs(ctx, built)
    report_out["backups"] = built["correction"]["backups"]
    report_out["written"] = True
    print("P2_28_S1_CORRECTION_DONE", json.dumps(report_out, indent=1), flush=True)
    return report_out


def build_smoke_dir(root: Path, api, draws: int) -> tuple[Path, dict]:
    import random

    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(17)
    np_rng = np.random.default_rng(17)
    d = 16
    n_test = 6
    records = []
    for _ in range(n_test):
        n = rng.randint(16, 40)
        ids = [rng.randrange(4) for _ in range(n)]
        cands = [(i, j) for i in range(n) for j in range(i + 4, n)]
        rng.shuffle(cands)
        pairs: list[tuple[int, int]] = []
        used: set[int] = set()
        for i, j in cands:
            if len(pairs) >= max(1, n // 6):
                break
            if i in used or j in used:
                continue
            if all(not (a < i < b < j or i < a < j < b) for a, b in pairs):
                pairs.append((i, j))
                used.update((i, j))
        pairs.sort()
        records.append({"ids": ids, "pairs": pairs})

    torch.manual_seed(2801)
    net = api.Bilinear(d)
    with torch.no_grad():
        net.W.copy_(3.0 * torch.eye(d))
        net.dist.weight.zero_()
    net.eval()
    ckpt = root / "bilinear_avg4.pt"
    torch.save(net.state_dict(), ckpt)
    cache = root / "hidden_cache"
    cache.mkdir(exist_ok=True)
    hidden, effs = [], []
    with torch.no_grad():
        for idx, rec in enumerate(records):
            arr = np_rng.standard_normal((len(rec["ids"]), d)).astype(np.float32)
            for a, b, norm in ((1, 3, 4.0), (5, 7, 4.0), (0, 9, 1.2)):
                v = np_rng.standard_normal(d).astype(np.float32)
                v *= norm / np.linalg.norm(v)
                arr[a] = v
                arr[b] = v
            np.save(cache / f"avg4_test_{idx:04d}.npy", arr)
            hidden.append(arr)
            effs.append(net.score(torch.tensor(arr)).float().numpy())
    threshold = 1.0
    old_preds = [{(int(i), int(j)) for i, j in api.normalize_pairs(api.mutual_best(mat, threshold))} for mat in effs]
    n_illegal = sum(len(illegal_pairs(p)) for p in old_preds)
    if n_illegal == 0:
        raise RuntimeError("smoke construction failed: no illegal old-greedy pairs to correct")
    dp_preds = [api.decode_eff(mat, 0.0, "dp") for mat in effs]

    arm_preds = {name: (old_preds if name == S1 else ([{(int(i), int(j)) for i, j in rec["pairs"]} for rec in records] if name == "S0_linear_position_probe" else dp_preds)) for name in api.ARM_ORDER}
    test_sig = api.split_signature(records)
    rec_sigs = [api.record_signature(rec) for rec in records]
    lines, summary_arms, freeze_arms, prov_arms = [], {}, {}, {}
    for arm_index, name in enumerate(api.ARM_ORDER):
        preds = arm_preds[name]
        metrics = api.evaluate_preds(preds, records)
        rep = api.report(metrics, arm_index, draws)
        deployable = name != "S0_linear_position_probe"
        category = "deployable" if deployable else "constructive_lower_bound"
        per = metrics["per_sequence"]
        for idx, rec in enumerate(records):
            row = {
                "arm": name, "category": category, "index": idx, "n": len(rec["ids"]),
                "ids": rec["ids"], "true": sorted(api.normalize_pairs(rec["pairs"])),
                "pred": sorted(preds[idx]),
                "f1": per["f1"][idx], "precision": per["precision"][idx], "recall": per["recall"][idx],
                "paired_position_f1": per["paired_position_f1"][idx], "pos_f1_macro": per["pos_f1_macro"][idx],
            }
            lines.append((json.dumps(row) + "\n").encode())
        summary_arms[name] = {
            "category": category, "deployable": deployable, "description": f"synthetic smoke arm {name}",
            "training": {"best_epoch": 2}, "decision": {"decoder": "greedy" if name == S1 else "dp", "threshold": threshold if name == S1 else 0.0, "params": None, "threshold_sweep_val": {}, "selected_on": "validation"},
            "validation": rep, "test150": rep,
        }
        freeze_arms[name] = {"best_epoch": 2, "decoder": "greedy" if name == S1 else "dp", "threshold": threshold if name == S1 else 0.0, "params": None}
        prov_arms[name] = {"best_epoch": 2, "threshold": threshold if name == S1 else 0.0, "params": None, "checkpoint_sha256": sha256_file(ckpt) if name in (S1, "S2_bilinear_DP") else None}
    ranking = sorted([name for name in api.ARM_ORDER if summary_arms[name]["deployable"]], key=lambda name: (summary_arms[name]["test150"]["f1"], summary_arms[name]["test150"]["precision"]), reverse=True)
    freeze = {"protocol": "P2.28", "split_seed": 17, "init_seed": 2801, "epochs": 3, "thr_grid": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5], "splits": {"test": test_sig}, "arms": freeze_arms}
    summary = {
        "protocol": "P2.28 synthetic smoke", "smoke": True,
        "split": {"seed": 17, "n_train": 24, "n_val": 6, "n_test": n_test},
        "representation": {"model": "synthetic-smoke-encoder", "layers": {"avg4": [2, 4, 6, 7]}, "encoder_weight_sha256": "synthetic-smoke"},
        "arms": summary_arms, "deployable_ranking": ranking, "created_unix": time.time(),
    }
    provenance = {
        "data": {"source": "synthetic-smoke"}, "encoder": {"name": "synthetic-smoke-encoder", "sha256": "synthetic-smoke"},
        "protocol": "P2.28", "smoke": True,
        "split": {"seed": 17, "signatures": {"test": {"n": n_test, "sha256": test_sig}}},
        "representation": {"model": "synthetic-smoke-encoder", "layers": {"avg4": [2, 4, 6, 7]}, "encoder_weight_sha256": "synthetic-smoke", "maxnt": 256},
        "arms": prov_arms, "created_unix": time.time(),
    }
    manifest = {"protocol": "P2.28", "model": "synthetic-smoke-encoder", "encoder_weight_sha256": "synthetic-smoke", "maxnt": 256, "layers": {"avg4": [2, 4, 6, 7]}, "splits": {"test": rec_sigs}}
    (root / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    (root / "provenance.json").write_text(json.dumps(provenance, indent=1))
    (root / "predictions.jsonl").write_bytes(b"".join(lines))
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return root, {"n_illegal": n_illegal, "records": records, "old_preds": old_preds}


def run_smoke(device: str, draws: int) -> None:
    import tempfile

    api, _, _ = load_api()
    tmp = Path(tempfile.mkdtemp(prefix="p2_28_s1corr_smoke_"))
    try:
        root, info = build_smoke_dir(tmp, api, draws)
        originals = {name: (root / name).read_bytes() for name in ("predictions.jsonl", "summary.json", "provenance.json")}

        prov_path = root / "provenance.json"
        tampered = json.loads(prov_path.read_text())
        tampered["encoder"]["sha256"] = "tampered"
        prov_path.write_text(json.dumps(tampered))
        try:
            correct(root, device, draws, dry_run=False, expect_smoke=True, expect_split=(24, 6, 6))
        except RuntimeError as exc:
            assert "encoder sha" in str(exc), str(exc)
            print("SMOKE_GATE encoder_sha_mismatch_refused PASS", flush=True)
        else:
            raise RuntimeError("smoke gate failed: tampered encoder sha was not refused")
        finally:
            prov_path.write_bytes(originals["provenance.json"])

        before_hashes = {name: sha256_bytes(payload) for name, payload in originals.items()}
        correct(root, device, draws, dry_run=True, expect_smoke=True, expect_split=(24, 6, 6))
        if any(sha256_file(root / name) != before_hashes[name] for name in originals):
            raise RuntimeError("dry-run modified files")
        print("SMOKE_GATE dry_run_readonly PASS", flush=True)

        out = correct(root, device, draws, dry_run=False, expect_smoke=True, expect_split=(24, 6, 6))
        for name, payload in originals.items():
            stem, suffix = name.rsplit(".", 1)
            backup = root / f"{stem}.{BACKUP_TAG}.{suffix}"
            if not backup.exists() or backup.read_bytes() != payload:
                raise RuntimeError(f"backup missing or altered: {backup}")
        print("SMOKE_GATE backups_byte_exact PASS", flush=True)

        old_lines = originals["predictions.jsonl"].splitlines(keepends=True)
        new_lines = (root / "predictions.jsonl").read_bytes().splitlines(keepends=True)
        if len(old_lines) != len(new_lines):
            raise RuntimeError("row count changed")
        changed = 0
        for old, new in zip(old_lines, new_lines):
            row = json.loads(new)
            if row["arm"] != S1:
                if old != new:
                    raise RuntimeError("non-S1 row bytes changed")
            else:
                changed += 1
                if illegal_pairs(row["pred"]):
                    raise RuntimeError("corrected S1 row still illegal")
                pred = {tuple(p) for p in row["pred"]}
                true = {tuple(p) for p in row["true"]}
                f1, precision, recall = api.prf(pred, true)
                if abs(row["f1"] - f1) > 1e-12 or abs(row["precision"] - precision) > 1e-12 or abs(row["recall"] - recall) > 1e-12:
                    raise RuntimeError("corrected S1 row metrics inconsistent with pred/true")
        if changed != 6:
            raise RuntimeError("expected 6 S1 rows")
        print("SMOKE_GATE only_s1_rows_changed PASS", flush=True)

        new_summary = json.loads((root / "summary.json").read_text())
        old_summary = json.loads(originals["summary.json"])
        for name in api.ARM_ORDER:
            if name != S1 and new_summary["arms"][name] != old_summary["arms"][name]:
                raise RuntimeError(f"summary changed for non-S1 arm {name}")
        if new_summary["arms"][S1]["test150"] == old_summary["arms"][S1]["test150"]:
            raise RuntimeError("S1 test150 unchanged in smoke (correction had no effect)")
        if new_summary["arms"][S1]["validation"] != old_summary["arms"][S1]["validation"]:
            raise RuntimeError("S1 validation block was modified")
        if new_summary["arms"][S1]["decision"] != old_summary["arms"][S1]["decision"]:
            raise RuntimeError("S1 decision/threshold was modified")
        print("SMOKE_GATE summary_scope PASS", flush=True)

        new_prov = json.loads((root / "provenance.json").read_text())
        corr = new_prov["s1_correction"]
        if corr["retrained"] or corr["threshold_changed"] or corr["illegal_pairs_after"] != 0:
            raise RuntimeError("correction metadata inconsistent")
        if corr["illegal_pairs_before"] != info["n_illegal"]:
            raise RuntimeError("illegal_pairs_before metadata mismatch")
        for name in api.ARM_ORDER:
            if name != S1 and corr["predictions_arm_block_sha256_before"][name] != corr["predictions_arm_block_sha256_after"][name]:
                raise RuntimeError(f"provenance hash evidence mismatch for {name}")
        print("SMOKE_GATE provenance_metadata PASS", flush=True)

        try:
            correct(root, device, draws, dry_run=False, expect_smoke=True, expect_split=(24, 6, 6))
        except RuntimeError as exc:
            assert "second correction" in str(exc), str(exc)
            print("SMOKE_GATE second_correction_refused PASS", flush=True)
        else:
            raise RuntimeError("smoke gate failed: second correction was not refused")

        print("P2_28_S1_CORRECTION_SMOKE_OK", json.dumps({"illegal_before": info["n_illegal"], "old_f1": out["old_s1_test150"]["f1"], "new_f1": out["new_s1_test150"]["f1"]}), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic S1 greedy legal-distance correction for P2.28 (no retraining, no threshold change)")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="P2_28 result directory (default: local results/P2_28_solver_benchmark)")
    parser.add_argument("--smoke", action="store_true", help="build a tiny synthetic result dir and exercise correction/backup/refusal logic (CPU)")
    parser.add_argument("--dry-run", action="store_true", help="read-only checks; write nothing")
    parser.add_argument("--device", default="cpu", help="device for re-scoring (default cpu; cuda:0 allowed if cpu cannot reproduce stored predictions)")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; fail-closed")
    if args.smoke:
        run_smoke(args.device, min(args.bootstrap_draws, 200))
        return
    correct(args.dir, args.device, args.bootstrap_draws, dry_run=args.dry_run, expect_smoke=False, expect_split=(900, 100, 150))


if __name__ == "__main__":
    main()