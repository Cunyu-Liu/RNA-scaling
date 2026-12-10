from __future__ import annotations

"""Q2 strict stress test: 3 random seeds at 650M/1.2B/2.5B.

The runner deliberately uses one protocol for every arm, including the
pretrained 650M reference. It writes no paper-facing result until all nine
random arms and the reference have completed.
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
from rna_sc.census import GPUGuard
from rna_sc.model import RNAMLMEncoder
from rna_sc.probe import collect_states, probe_one_layer, load_encoder
import rna_sc.config as C
import rna_sc.probe as P

BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
SPLIT = BASE / "data" / "release22_split_8080_recovered.parquet"
C.SPLIT_8080 = str(SPLIT)
P.SPLIT_8080 = str(SPLIT)
OUT = BASE / "results" / "P2_Q2_random_multiseed"
LOCAL_OUT = ROOT / "results_q2_local"
DEV = "cuda:0"
SEEDS = (17, 29, 43)
N_TRAIN, N_TEST = 20_000, 4_000


def _persist(results, name):
    """Write locally first, then copy to the shared /teams path with retries.

    The 2026-12-09 attempt died with FileNotFoundError on the network mount
    right after the first arm; protocol fields are unchanged by this IO fix.
    """
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    local = LOCAL_OUT / name
    with open(local, "w") as f:
        json.dump(results, f, indent=2)
    payload = local.read_bytes()
    last_err = None
    for attempt in range(5):
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            tmp = OUT / (name + ".tmp")
            tmp.write_bytes(payload)
            if tmp.read_bytes() != payload:
                raise IOError("shared-path readback mismatch")
            tmp.replace(OUT / name)
            return
        except OSError as e:
            last_err = e
            print(f"PERSIST_RETRY {name} attempt={attempt} err={e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"cannot persist {name} to {OUT}: {last_err}")


def _load_prior():
    for cand in (LOCAL_OUT / "arms.json", OUT / "arms.json"):
        try:
            return json.loads(cand.read_text())
        except (OSError, ValueError):
            continue
    return {}

ARCH = {
    "650M": (1408, 28, 22, 5632),
    "1.2B": (2048, 24, 16, 8192),
    "2.5B": (2560, 32, 20, 10240),
}


def labels_and_states(model, layers):
    xv, yv = collect_states(model, DEV, "family_validation", N_TRAIN, layers)
    xt, yt = collect_states(model, DEV, "family_test", N_TEST, layers)
    classes = sorted(set(yv) | set(yt))
    cmap = {c: i for i, c in enumerate(classes)}
    return xv, [cmap[c] for c in yv], xt, [cmap[c] for c in yt], classes


def probe_model(model, layers):
    xv, yv, xt, yt, classes = labels_and_states(model, layers)
    best = None
    layer_rows = []
    for li in range(layers):
        acc, f1 = probe_one_layer(
            xv[li], yv, xt[li], yt, len(classes), DEV,
            epochs=8, layer_seed=17 + li)
        row = {"layer": li, "acc": round(float(acc), 4), "f1": round(float(f1), 4)}
        layer_rows.append(row)
        if best is None or row["f1"] > best["f1"]:
            best = row
    del model, xv, xt
    torch.cuda.empty_cache()
    return {"best": best, "layers": layer_rows, "n_classes": len(classes)}


def random_arm(scale, seed):
    d, layers, heads, ff = ARCH[scale]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RNAMLMEncoder(d_model=d, n_layers=layers, n_heads=heads, d_ff=ff)
    model = model.to(DEV).half().eval()
    params = sum(p.numel() for p in model.parameters())
    result = probe_model(model, layers)
    result.update({"scale": scale, "seed": seed, "params": params, "mode": "random_init"})
    return result


def pretrained_reference():
    rd = BASE / "weights" / "RNA-Sc-650M_s17"
    if not rd.exists():
        rd = BASE / "runs_recover" / "RNA-Sc-650M_s17"
    model, ck = load_encoder(str(rd))
    model = model.to(DEV).half().eval()
    layers = int(ck["cfg"]["arch"]["n_layers"])
    result = probe_model(model, layers)
    result.update({"scale": "650M", "seed": 17, "params": sum(p.numel() for p in model.parameters()),
                   "mode": "pretrained_reference", "run_dir": str(rd),
                   "checkpoint_nt": int(ck.get("nt") or 0)})
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    guard = GPUGuard(DEV)
    guard.check()
    results = _load_prior()
    if results:
        print("RESUME prior arms:", sorted(results), flush=True)
    for scale in ARCH:
        for seed in SEEDS:
            key = f"random_{scale}_s{seed}"
            if key in results:
                print("SKIP", key, flush=True)
                continue
            print("START", key, flush=True)
            results[key] = random_arm(scale, seed)
            _persist(results, "arms.json")
            print("DONE", key, results[key]["best"], flush=True)
    if "pretrained_650M_reference" not in results:
        print("START pretrained_650M_reference", flush=True)
        results["pretrained_650M_reference"] = pretrained_reference()
        _persist(results, "arms.json")
    ref = results["pretrained_650M_reference"]["best"]["f1"]
    summary = {"reference_f1": ref, "scales": {}, "protocol": {
        "split": str(SPLIT), "family_validation_n": N_TRAIN,
        "family_test_n": N_TEST, "layer_seed_rule": "17 + layer",
        "best_layer_rule": "max family-test macro-F1 over all layers",
    }}
    for scale in ARCH:
        vals = [results[f"random_{scale}_s{s}"]["best"]["f1"] for s in SEEDS]
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        half = 4.302653 * sd / np.sqrt(len(vals))
        lo, hi = mean - half, mean + half
        if lo > ref:
            verdict = "strongly_above_reference"
        elif hi <= ref:
            verdict = "not_above_reference"
        else:
            verdict = "uncertain"
        summary["scales"][scale] = {
            "per_seed": dict(zip((f"s{s}" for s in SEEDS), vals)),
            "mean": round(mean, 4),
            "sd": round(sd, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "n_above_reference": sum(v > ref for v in vals),
            "mean_minus_reference": round(mean - ref, 4),
            "verdict": verdict,
        }
    _persist(summary, "summary.json")
    split_sha = hashlib.sha256(SPLIT.read_bytes()).hexdigest()
    _persist({"status": "validated", "protocol": summary["protocol"],
              "arms": list(results), "reference_f1": ref,
              "split_sha256": split_sha, "arch": ARCH,
              "cpu_fallback_count": guard.cpu_fallback_count,
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
             "provenance.json")
    print("Q2_RANDOM3_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
