from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code_git"))
import run_p2_3_cov as C
from rna_sc.probe import load_encoder
from rna_sc.model import RNAMLMEncoder

BASE = C.BASE
OUT = BASE / "results" / "P2_80_cov_training_seeds"
P33 = BASE / "results" / "P2_33_depth_profiles" / "provenance.json"
P13 = BASE / "results" / "P2_13" / "cov_multiseed" / "summary.json"
TRAIN_SEEDS = [29, 43]
MEASUREMENT_SEEDS = [17, 29, 43, 61, 79]
T4_975 = 2.776445105


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def terminal_checkpoint(run_dir: Path) -> Path:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest.get("status") != "DONE" or manifest.get("stop_reason") not in ("budget", None):
        raise RuntimeError(f"run not DONE/budget: {run_dir}")
    candidates = list(run_dir.glob("ckpt_*.pt"))
    if not candidates:
        raise RuntimeError(f"no checkpoint: {run_dir}")
    return max(candidates, key=lambda p: int(p.name.split("_nt")[1].split("_")[0]))


def set_condition_paths(seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    C.SEED = seed
    C.OUT = OUT
    C.CONDITIONS = OUT / f"conditions_seed{seed}.jsonl"
    C.FREEZE_META = OUT / f"freeze_seed{seed}.json"


def adapter(run_dir: Path, mode: str, device: str):
    model, ck = load_encoder(str(run_dir))
    arch = ck["cfg"]["arch"]
    if mode == "randinit17":
        torch.manual_seed(17)
        model = RNAMLMEncoder(d_model=arch["d_model"], n_layers=arch["n_layers"],
                              n_heads=arch["n_heads"], d_ff=arch["d_ff"])
    ad = C.RNAScAdapter(model, device)
    return ad, {"run_dir": str(run_dir), "checkpoint_nt": ck.get("nt"), "mode": mode}


def evaluate(ad, info: dict, conds: list[dict], scale_tag: str, mode: str, seed: int) -> dict:
    ids = ad.encode_ids(conds[0]["ids"])
    smoke = ad.smoke(ids, conds[0]["j"], ad.vocab)
    pc = OUT / f"per_condition_{scale_tag}_{mode}_seed{seed}.jsonl"
    result = C.evaluate_model(ad, scale_tag, mode, conds, pc)
    result.update(info)
    result["measurement_seed"] = seed
    result["smoke"] = smoke
    C.write_json(OUT / f"{scale_tag}_{mode}_seed{seed}.json", result)
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU fallback forbidden")
    p33 = json.loads(P33.read_text())
    if p33.get("status") != "validated":
        raise RuntimeError("P2.33 provenance not validated")
    p13 = json.loads(P13.read_text())
    ref = p13["models"]["650M"]
    if abs(ref["trained_mean"] - 0.09370188813012423) > 1e-12 or abs(ref["trained_sd"] - 0.009691399746734313) > 1e-12:
        raise RuntimeError("P2.13 s17 reference mismatch")

    runs = {seed: Path(p33["runs"][f"650M_s{seed}"]["run_dir"]) for seed in TRAIN_SEEDS}
    checkpoints = {seed: terminal_checkpoint(runs[seed]) for seed in TRAIN_SEEDS}
    checkpoint_sha = {seed: sha256(checkpoints[seed]) for seed in TRAIN_SEEDS}
    records = []
    randinit_records = []
    for measurement_seed in MEASUREMENT_SEEDS:
        set_condition_paths(measurement_seed)
        C.freeze_conditions()
        _, conds = C.load_frozen()
        ad, info = adapter(runs[TRAIN_SEEDS[0]], "randinit17", "cuda:0")
        res = evaluate(ad, info, conds, "650M_randinit17", "randinit17", measurement_seed)
        randinit_records.append({"measurement_seed": measurement_seed, "cov_minus_ctrl": res["cov_minus_ctrl"], "n": res["cov"]["n"]})
        del ad; torch.cuda.empty_cache()
        for train_seed in TRAIN_SEEDS:
            ad, info = adapter(runs[train_seed], "trained", "cuda:0")
            res = evaluate(ad, info, conds, f"650M_s{train_seed}", "trained", measurement_seed)
            records.append({"train_seed": train_seed, "measurement_seed": measurement_seed,
                            "cov_minus_ctrl": res["cov_minus_ctrl"], "n": res["cov"]["n"]})
            del ad; torch.cuda.empty_cache()
            print("COV_DONE", train_seed, measurement_seed, res["cov_minus_ctrl"], flush=True)

    summary = {"task": "T-P2.80 COV training-seed replication", "measurement_seeds": MEASUREMENT_SEEDS,
               "reference_s17": ref, "training_seeds": {}, "randinit": {}}
    for train_seed in TRAIN_SEEDS:
        vals = [r["cov_minus_ctrl"] for r in records if r["train_seed"] == train_seed]
        mean = float(np.mean(vals)); sd = float(np.std(vals, ddof=1)); se = sd / math.sqrt(len(vals))
        ci = [mean - T4_975 * se, mean + T4_975 * se]
        summary["training_seeds"][str(train_seed)] = {
            "values": vals, "mean": mean, "sd": sd, "ci95_t4": ci,
            "positive_count": int(sum(v > 0 for v in vals)),
            "within_s17_mean_pm_2sd": bool(ref["trained_mean"] - 2 * ref["trained_sd"] <= mean <= ref["trained_mean"] + 2 * ref["trained_sd"]),
            "ci_lower_gt_0": bool(ci[0] > 0),
            "pass": bool(ci[0] > 0 and ref["trained_mean"] - 2 * ref["trained_sd"] <= mean <= ref["trained_mean"] + 2 * ref["trained_sd"]),
        }
    rv = [r["cov_minus_ctrl"] for r in randinit_records]
    summary["randinit"] = {"values": rv, "mean": float(np.mean(rv)), "max": float(np.max(rv))}
    summary["training_seed_robust"] = bool(all(summary["training_seeds"][str(s)]["pass"] for s in TRAIN_SEEDS))
    summary["records"] = records
    summary["randinit_records"] = randinit_records
    summary["checkpoints"] = {str(s): {"path": str(checkpoints[s]), "sha256": checkpoint_sha[s]} for s in TRAIN_SEEDS}
    summary["provenance"] = {"p33_sha256": sha256(P33), "p13_sha256": sha256(P13),
                             "script_sha256": sha256(Path(__file__)), "created_unix": time.time()}
    C.write_json(OUT / "summary.json", summary)
    print("P2_80_COV_DONE", json.dumps({s: summary["training_seeds"][str(s)] for s in TRAIN_SEEDS}, indent=1))


if __name__ == "__main__":
    main()
