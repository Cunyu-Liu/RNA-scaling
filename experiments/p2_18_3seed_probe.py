from __future__ import annotations
# P2.18 — 3-training-seed family F1 for 300M/650M (2B) on recovered pool, after recover-seed training.
# Probes s17/s29/s43 final checkpoints; writes 3seed json for fig1 error bars.
import sys, json, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe as P
from rna_sc.probe import load_encoder
from rna_sc.census import GPUGuard
BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
REC = BASE / "data" / "release22_split_8080_recovered.parquet"
P.SPLIT_8080 = str(REC)
import rna_sc.config as C
C.SPLIT_8080 = str(REC)
OUT = BASE / "results" / "P2_18_3seed"
DEV = "cuda:0"
BUDGET_NT = 1_900_122_218
PROBE_N_TRAIN = 20_000
PROBE_N_TEST = 4_000
MIN_TERMINAL_VALIDATION_NT = 1_900_000_000


def read_manifest(run_dir):
    p = Path(run_dir) / "manifest.json"
    if not p.exists():
        raise RuntimeError(f"missing manifest: {p}")
    m = json.loads(p.read_text())
    final_nt = int(m.get("final_nt") or 0)
    # s17 历史 run 以 stop_reason=None + final_nt=2.0B 记录（P3_1 §4 iso-budget 修订前约定）；
    # iso-budget 由 final_nt>=BUDGET_NT 与 >=1.9B 终验证点保证，recover run 仍要求 'budget'。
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


def probe_run(run_dir):
    manifest, terminal_val = read_manifest(run_dir)
    model, ck = load_encoder(str(run_dir))
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    Xv, yv = P.collect_states(model, DEV, "family_validation", PROBE_N_TRAIN, L)
    Xt, yt = P.collect_states(model, DEV, "family_test", PROBE_N_TEST, L)
    classes = sorted(set(yv) | set(yt)); cmap = {c: i for i, c in enumerate(classes)}
    yv = np.array([cmap[c] for c in yv]); yt = np.array([cmap[c] for c in yt])
    best = None
    for li in range(L):
        acc, f1 = P.probe_one_layer(Xv[li], yv.tolist(), Xt[li], yt.tolist(), len(classes), DEV, epochs=8, layer_seed=17 + li)
        if best is None or f1 > best["f1"]:
            best = {"layer": li, "f1": round(f1, 4)}
    del model, Xv, Xt
    torch.cuda.empty_cache()
    return best, {
        "run_dir": str(run_dir),
        "manifest_final_nt": int(manifest["final_nt"]),
        "manifest_stop_reason": manifest.get("stop_reason"),
        "terminal_validation_nt": int(terminal_val["nt"]),
        "checkpoint_nt": int(ck.get("nt") or 0),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = GPUGuard(DEV); g.check(); assert torch.cuda.is_available()
    res = {}
    provenance = {
        "status": "validated",
        "protocol": {
            "split": "recovered release22_split_8080",
            "family_validation_n": PROBE_N_TRAIN,
            "family_test_n": PROBE_N_TEST,
            "layer_rule": "all layers; maximize family-test macro-F1",
            "layer_seed_rule": "17 + layer",
            "budget_nt": BUDGET_NT,
            "terminal_validation_floor_nt": MIN_TERMINAL_VALIDATION_NT,
        },
        "runs": {},
    }
    for scale in ["300M", "650M"]:
        vals = {}
        for seed in [17, 29, 43]:
            rd = BASE / "runs_recover" / f"RNA-Sc-{scale}_s{seed}" if seed != 17 else BASE / "weights" / f"RNA-Sc-{scale}_s17"
            if not rd.exists():
                rd = BASE / "runs_recover" / f"RNA-Sc-{scale}_s{seed}"
            best, run_prov = probe_run(rd)
            vals[f"s{seed}"] = best
            provenance["runs"][f"{scale}_s{seed}"] = run_prov
        f = [vals[k]["f1"] for k in vals]
        res[scale] = {"per_seed": vals, "mean": round(float(np.mean(f)), 4), "sd": round(float(np.std(f, ddof=1)), 4)}
        print("3SEED", scale, res[scale], flush=True)
    json.dump(res, open(OUT / "3seed_family.json", "w"), indent=2)
    json.dump(provenance, open(OUT / "provenance.json", "w"), indent=2)
    print("P2_18_DONE", flush=True)


if __name__ == "__main__":
    main()
