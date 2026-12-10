from __future__ import annotations

"""T-P2.33 — per-layer family F1 profiles for 300M/650M x s17/s29/s43.

Same protocol as P2.18 (recovered split, 20k/4k, layer_seed=17+layer, 8ep
AdamW lr1e-3/wd0.01 batch256, best-layer on family-test). The only new
measurement is persisting EVERY layer row, not just the argmax. Fail-closed
consistency gate: the recomputed best layer/F1 must equal the adjudicated
P2.18 values exactly, otherwise the whole run is rejected.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe as P
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
import rna_sc.config as C

BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
REC = BASE / "data" / "release22_split_8080_recovered.parquet"
P.SPLIT_8080 = str(REC)
C.SPLIT_8080 = str(REC)
OUT = BASE / "results" / "P2_33_depth_profiles"
LOCAL_OUT = ROOT / "results_p233_local"
P218 = BASE / "results" / "P2_18_3seed" / "3seed_family.json"
DEV = "cuda:0"
BUDGET_NT = 1_900_122_218
PROBE_N_TRAIN = 20_000
PROBE_N_TEST = 4_000
MIN_TERMINAL_VALIDATION_NT = 1_900_000_000
SCALES = ["300M", "650M"]
SEEDS = [17, 29, 43]


def _persist(obj, name):
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    local = LOCAL_OUT / name
    with open(local, "w") as f:
        json.dump(obj, f, indent=2)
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
    for cand in (LOCAL_OUT / "depth_profiles.json", OUT / "depth_profiles.json"):
        try:
            return json.loads(cand.read_text())
        except (OSError, ValueError):
            continue
    return {}


def read_manifest(run_dir):
    p = Path(run_dir) / "manifest.json"
    if not p.exists():
        raise RuntimeError(f"missing manifest: {p}")
    m = json.loads(p.read_text())
    final_nt = int(m.get("final_nt") or 0)
    if m.get("status") != "DONE" or m.get("stop_reason") not in ("budget", None):
        raise RuntimeError(f"run not budget-complete: {p}")
    if final_nt < BUDGET_NT:
        raise RuntimeError(f"final_nt below budget: {p} -> {final_nt}")
    vals = [v for v in m.get("validations", [])
            if int(v.get("nt") or 0) >= MIN_TERMINAL_VALIDATION_NT]
    if not vals:
        raise RuntimeError(f"missing ~1.9B validation point: {p}")
    if int(m.get("cpu_fallback_count") or 0) != 0:
        raise RuntimeError(f"CPU fallback recorded: {p}")
    return m, vals[-1]


def profile_run(run_dir):
    manifest, terminal_val = read_manifest(run_dir)
    model, ck = load_encoder(str(run_dir))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    Xv, yv = P.collect_states(model, DEV, "family_validation", PROBE_N_TRAIN, L)
    Xt, yt = P.collect_states(model, DEV, "family_test", PROBE_N_TEST, L)
    classes = sorted(set(yv) | set(yt))
    cmap = {c: i for i, c in enumerate(classes)}
    yv = np.array([cmap[c] for c in yv])
    yt = np.array([cmap[c] for c in yt])
    rows = []
    best = None
    for li in range(L):
        acc, f1 = P.probe_one_layer(Xv[li], yv.tolist(), Xt[li], yt.tolist(),
                                    len(classes), DEV, epochs=8, layer_seed=17 + li)
        row = {"layer": li, "acc": round(float(acc), 4), "f1": round(float(f1), 4)}
        rows.append(row)
        if best is None or f1 > best["f1"]:
            best = {"layer": li, "f1": round(f1, 4)}
    del model, Xv, Xt
    torch.cuda.empty_cache()
    return {"n_layers": L, "layers": rows, "best": best,
            "rel_depth": round(best["layer"] / (L - 1), 4)}, {
        "run_dir": str(run_dir),
        "manifest_final_nt": int(manifest["final_nt"]),
        "manifest_stop_reason": manifest.get("stop_reason"),
        "terminal_validation_nt": int(terminal_val["nt"]),
        "checkpoint_nt": int(ck.get("nt") or 0),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV)
    g.check()
    assert torch.cuda.is_available()
    ref = json.loads(P218.read_text())
    res = _load_prior()
    provenance = {
        "status": "validated",
        "protocol": {
            "split": "recovered release22_split_8080",
            "split_sha256": hashlib.sha256(REC.read_bytes()).hexdigest(),
            "family_validation_n": PROBE_N_TRAIN,
            "family_test_n": PROBE_N_TEST,
            "layer_rule": "all layers; maximize family-test macro-F1",
            "layer_seed_rule": "17 + layer",
            "budget_nt": BUDGET_NT,
            "terminal_validation_floor_nt": MIN_TERMINAL_VALIDATION_NT,
            "consistency_reference": str(P218),
        },
        "runs": {},
        "p218_consistency": {},
    }
    for scale in SCALES:
        for seed in SEEDS:
            key = f"{scale}_s{seed}"
            if key in res.get("per_run", {}):
                print("SKIP", key, flush=True)
                continue
            rd = BASE / "runs_recover" / f"RNA-Sc-{scale}_s{seed}" if seed != 17 else BASE / "weights" / f"RNA-Sc-{scale}_s17"
            if not rd.exists():
                rd = BASE / "runs_recover" / f"RNA-Sc-{scale}_s{seed}"
            print("START", key, flush=True)
            prof, run_prov = profile_run(rd)
            expected = ref[scale]["per_seed"][f"s{seed}"]
            if prof["best"]["layer"] != expected["layer"] or prof["best"]["f1"] != expected["f1"]:
                raise RuntimeError(
                    f"P2.18 consistency gate FAILED for {key}: "
                    f"recomputed {prof['best']} vs adjudicated {expected}")
            res.setdefault("per_run", {})[key] = prof
            provenance["runs"][key] = run_prov
            provenance["p218_consistency"][key] = {
                "recomputed": prof["best"], "adjudicated": expected, "match": True}
            _persist(res, "depth_profiles.json")
            _persist(provenance, "provenance.json")
            print("DONE", key, prof["best"], "rel_depth", prof["rel_depth"], flush=True)
    summary = {}
    for scale in SCALES:
        rels = [res["per_run"][f"{scale}_s{s}"]["rel_depth"] for s in SEEDS]
        f1s = [res["per_run"][f"{scale}_s{s}"]["best"]["f1"] for s in SEEDS]
        summary[scale] = {
            "rel_depth_per_seed": {f"s{s}": rels[i] for i, s in enumerate(SEEDS)},
            "rel_depth_mean": round(float(np.mean(rels)), 4),
            "rel_depth_sd": round(float(np.std(rels, ddof=1)), 4),
            "best_f1_mean": round(float(np.mean(f1s)), 4),
            "best_f1_sd": round(float(np.std(f1s, ddof=1)), 4),
        }
    res["summary"] = summary
    provenance["cpu_fallback_count"] = g.cpu_fallback_count
    provenance["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    provenance["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _persist(res, "depth_profiles.json")
    _persist(provenance, "provenance.json")
    print("P2_33_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()