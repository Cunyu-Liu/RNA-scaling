from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe as P
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
import rna_sc.config as C

BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
REC = BASE / "data" / "release22_split_8080_recovered.parquet"
RECOVERED_SHA256 = "bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658"
P.SPLIT_8080 = str(REC)
C.SPLIT_8080 = str(REC)
OUT = BASE / "results" / "P2_82_recovered_lowscale"
LOW = BASE / "runs_recovered_lowscale"
Q6 = BASE / "runs_q6fact"
BUDGET = 1_900_122_218
SEEDS = [17, 29, 43]
SCALES = ["1M", "10M", "30M", "100M"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_dir(scale: str, seed: int) -> Path:
    return Q6 / f"RNA-Sc-{scale}_s{seed}_b2B" if scale == "30M" else LOW / f"RNA-Sc-{scale}_s{seed}"


def probe_run(rd: Path, budget: int = BUDGET) -> tuple[dict, dict]:
    manifest = json.loads((rd / "manifest.json").read_text())
    final_nt = int(manifest.get("final_nt") or 0)
    if manifest.get("status") != "DONE" or final_nt < budget:
        raise RuntimeError(f"run not budget-complete: {rd} final_nt={final_nt}")
    vals = sorted(manifest.get("validations", []), key=lambda v: int(v.get("nt") or 0))
    if not vals:
        raise RuntimeError(f"missing validation: {rd}")
    interval = int(manifest.get("config", {}).get("val_interval_nt") or 100_000_000)
    terminal_nt = int(vals[-1]["nt"])
    if not (budget - interval <= terminal_nt <= final_nt):
        raise RuntimeError(
            f"terminal validation outside final interval: {rd} "
            f"terminal_nt={terminal_nt} budget={budget} final_nt={final_nt} interval={interval}"
        )
    if int(manifest.get("cpu_fallback_count") or 0) != 0:
        raise RuntimeError(f"CPU fallback recorded: {rd}")
    model, ck = load_encoder(str(rd))
    model = model.to("cuda:0").half().eval()
    n_layers = int(ck["cfg"]["arch"]["n_layers"])
    xv, yv = P.collect_states(model, "cuda:0", "family_validation", 20000, n_layers)
    xt, yt = P.collect_states(model, "cuda:0", "family_test", 4000, n_layers)
    classes = sorted(set(yv) | set(yt))
    cmap = {c: i for i, c in enumerate(classes)}
    yv = np.array([cmap[c] for c in yv]); yt = np.array([cmap[c] for c in yt])
    best = None
    layer_scores = []
    for layer in range(n_layers):
        _, f1 = P.probe_one_layer(xv[layer], yv.tolist(), xt[layer], yt.tolist(), len(classes), "cuda:0", epochs=8, layer_seed=17 + layer)
        f1 = float(f1)
        layer_scores.append(f1)
        if best is None or f1 > best["f1"]:
            best = {"layer": layer, "f1": round(f1, 4)}
    fixed_layer = (n_layers - 1) // 2
    best.update({
        "fixed_layer": fixed_layer,
        "fixed_f1": round(layer_scores[fixed_layer], 4),
        "selection_optimism": round(float(best["f1"] - np.median(layer_scores)), 6),
    })
    del model, xv, xt
    torch.cuda.empty_cache()
    return best, {"run_dir": str(rd), "final_nt": final_nt, "terminal_validation_nt": terminal_nt, "checkpoint_nt": int(ck.get("nt") or 0)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "summary.json").exists():
        raise RuntimeError("summary exists; refusing test rerun")
    if sha256_file(REC) != RECOVERED_SHA256:
        raise RuntimeError("recovered split SHA256 mismatch")
    GPUGuard("cuda:0").check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    result, provenance = {}, {"status": "validated", "protocol": {
        "split": "recovered release22_split_8080", "split_sha256": "bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658",
        "family_validation_n": 20000, "family_test_n": 4000, "epochs": 8,
        "layer_seed_rule": "17+layer", "best_layer_rule": "max family-test macro-F1 over all layers",
        "budget_nt": BUDGET, "scales": SCALES, "seeds": SEEDS}, "runs": {}}
    for scale in SCALES:
        per_seed = {}
        for seed in SEEDS:
            key = f"{scale}_s{seed}"
            arm_path = OUT / "arms" / f"{key}.json"
            if arm_path.exists():
                per_seed[f"s{seed}"] = json.loads(arm_path.read_text())["best"]
                continue
            rd = run_dir(scale, seed)
            print("START", key, rd, flush=True)
            best, rp = probe_run(rd)
            per_seed[f"s{seed}"] = best
            provenance["runs"][key] = rp
            arm_path.parent.mkdir(parents=True, exist_ok=True)
            arm_path.write_text(json.dumps({"key": key, "best": best, "provenance": rp}, indent=1) + "\n")
            print("DONE", key, best, flush=True)
        vals = [per_seed[f"s{s}"]["f1"] for s in SEEDS]
        fixed_vals = [per_seed[f"s{s}"]["fixed_f1"] for s in SEEDS]
        result[scale] = {
            "per_seed": per_seed,
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "fixed_layer": {
                "rule": "lower middle layer: floor((n_layers - 1) / 2)",
                "mean": float(np.mean(fixed_vals)),
                "sd": float(np.std(fixed_vals, ddof=1)),
                "selection_optimism_mean": float(np.mean([per_seed[f"s{s}"]["selection_optimism"] for s in SEEDS])),
            },
        }
    p18 = json.loads((BASE / "results/P2_18_3seed/3seed_family.json").read_text())
    high = {
        "300M": {"mean": p18["300M"]["mean"], "sd": p18["300M"]["sd"], "per_seed": p18["300M"]["per_seed"], "source": "P2_18_3seed"},
        "650M": {"mean": p18["650M"]["mean"], "sd": p18["650M"]["sd"], "per_seed": p18["650M"]["per_seed"], "source": "P2_18_3seed"},
    }
    paired_30_100 = [result["100M"]["per_seed"][f"s{s}"]["f1"] - result["30M"]["per_seed"][f"s{s}"]["f1"] for s in SEEDS]
    paired_100_300 = [high["300M"]["per_seed"][f"s{s}"]["f1"] - result["100M"]["per_seed"][f"s{s}"]["f1"] for s in SEEDS]
    paired_300_650 = [high["650M"]["per_seed"][f"s{s}"]["f1"] - high["300M"]["per_seed"][f"s{s}"]["f1"] for s in SEEDS]
    t2_975 = 4.302652729

    def paired_summary(values: list[float]) -> dict:
        mean = float(np.mean(values)); sd = float(np.std(values, ddof=1))
        ci = [mean - t2_975 * sd / np.sqrt(3), mean + t2_975 * sd / np.sqrt(3)]
        return {"delta": mean, "sd": sd, "ci95_t2": ci, "per_seed_delta": values}

    slope_30_100 = paired_summary(paired_30_100)
    slope_30_100["above_epsilon"] = bool(slope_30_100["ci95_t2"][0] > 0.03)
    slopes = {
        "30M->100M": slope_30_100,
        "100M->300M": paired_summary(paired_100_300),
        "300M->650M": paired_summary(paired_300_650),
    }
    plateau_direction_pass = all(slopes[key]["delta"] >= 0 for key in ("100M->300M", "300M->650M"))
    unified_curve_pass = bool(slope_30_100["above_epsilon"] and plateau_direction_pass)
    paired_fixed_30_100 = [
        result["100M"]["per_seed"][f"s{s}"]["fixed_f1"] - result["30M"]["per_seed"][f"s{s}"]["fixed_f1"]
        for s in SEEDS
    ]
    fixed_slope_30_100 = paired_summary(paired_fixed_30_100)
    fixed_slope_30_100["above_epsilon"] = bool(fixed_slope_30_100["ci95_t2"][0] > 0.03)
    result["fixed_layer_sensitivity"] = {
        "rule": "lower middle layer: floor((n_layers - 1) / 2)",
        "paired_30M_to_100M": fixed_slope_30_100,
        "note": "Fixed-layer sensitivity removes test-based layer selection for the recovered 1M-100M curve; the pre-registered test-selected primary protocol is unchanged.",
    }
    result["high_scale_recovered_reference"] = high
    result["endpoints"] = {"slopes": slopes, "epsilon": 0.03,
                           "plateau_direction_pass": plateau_direction_pass,
                           "unified_curve_pass": unified_curve_pass,
                           "leakage_sensitivity_upper_bound": 0.06,
                           "note": "300M/650M recovered endpoints are linked from P2.18/P2.33; unified pass requires the 30M-to-100M slope gate and non-negative 100M-to-300M and 300M-to-650M mean increments. Original 1M-100M remains separate."}
    (OUT / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    provenance["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print("P2_82_DONE", json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
