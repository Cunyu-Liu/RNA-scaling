#!/usr/bin/env python3
from __future__ import annotations

"""P2.37 — 30M s17 b59 重训轨迹密集探针（fig5 面板C 覆盖补证）。

预注册见总表 §10.2。对 runs_p237/RNA-Sc-30M_s17_b59 的每个保留 ckpt（100M nt 网格）
做双通道探针：
  family：P2.18 协议（20k family_validation → 4k family_test，逐层 8ep AdamW，
          layer_seed=17+layer，best-layer macro-F1，model.half()）；
  random：eval_matrix random 协议（family_validation 池 24000 条，i%5==0 → eval，
          balanced_linear_probe layer_seed=17，fp32 权重 + bf16 autocast）。
增量写 trajectory.jsonl（(ckpt_nt, channel) 去重续跑）。训练终点（final_nt>=5.9B）
且全部 ckpt 探完后写 summary.json/provenance.json（本地先写+拷贝+读回校验+重试）。
锚点（历史原始 corpus 值，描述性对照非逐位闸）：family 0.3409@0.8B / 0.1942@5.8B；
random 0.5721@1B / 0.6136@5B。模式闸：family 峰在 <=2B 且终值 <= 峰-0.05，
random 终值 >= 1B 值+0.02（背离模式定性复现）。模式不复现 → status=pattern_not_reproduced，exit 3。
recovered corpus cohort（split-qualified），不与原始 split ledger 点合并。
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, str(ROOT / "code_git"))
import rna_sc.probe as P  # noqa: E402
import rna_sc.config as C  # noqa: E402
from rna_sc.probe import load_encoder  # noqa: E402
from rna_sc.eval_matrix import balanced_linear_probe  # noqa: E402
from rna_sc.census import GPUGuard  # noqa: E402

BASE = Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2")
REC_LOCAL = ROOT / "data_local" / "release22_split_8080_recovered.parquet"
REC_SHA = "bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658"
RUN = BASE / "runs_p237" / "RNA-Sc-30M_s17_b59"
OUT = BASE / "results" / "P2_37_trajectory_30M"
DEV = "cuda:0"
BUDGET_NT = 5_900_000_000
FAMILY_N_TRAIN, FAMILY_N_TEST = 20_000, 4_000
RANDOM_N_ALL = 24_000
ANCHORS = {
    "family": {800037752: 0.3409, 5800296014: 0.1942},
    "random": {1000000000: 0.5721, 5000000000: 0.6136},
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ckpt_nts(run_dir):
    nts = []
    for f in os.listdir(run_dir):
        if f.startswith("ckpt_nt") and f.endswith(".pt"):
            nts.append(int(f.split("_nt")[1].split("_")[0]))
    return sorted(nts)


def load_done(path):
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((int(r["ckpt_nt"]), r["channel"]))
    return done


def append_row(path, row):
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def probe_family(nt):
    model, ck = load_encoder(str(RUN), ckpt_nt=nt)
    model = model.to(DEV).half().eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    Xv, yv = P.collect_states(model, DEV, "family_validation", FAMILY_N_TRAIN, L)
    Xt, yt = P.collect_states(model, DEV, "family_test", FAMILY_N_TEST, L)
    classes = sorted(set(yv) | set(yt))
    cmap = {c: i for i, c in enumerate(classes)}
    yv = np.array([cmap[c] for c in yv])
    yt = np.array([cmap[c] for c in yt])
    best = None
    for li in range(L):
        acc, f1 = P.probe_one_layer(Xv[li], yv.tolist(), Xt[li], yt.tolist(), len(classes), DEV,
                                    epochs=8, layer_seed=17 + li)
        if best is None or f1 > best["f1"]:
            best = {"layer": li, "f1": round(float(f1), 4)}
    del model, Xv, Xt
    torch.cuda.empty_cache()
    return {"channel": "family", "best_f1_macro": best["f1"], "best_layer": best["layer"],
            "n_layers": L, "n_train": FAMILY_N_TRAIN, "n_eval": FAMILY_N_TEST,
            "protocol": "P2.18-family-8ep-adamw-layerseed17+li"}


def probe_random(nt):
    model, ck = load_encoder(str(RUN), ckpt_nt=nt)
    model = model.to(DEV).eval()
    L = int(ck["cfg"]["arch"]["n_layers"])
    X_all, y_all = P.collect_states(model, DEV, "family_validation", RANDOM_N_ALL, L)
    idx_ev = [i for i in range(len(y_all)) if i % 5 == 0]
    idx_tr = [i for i in range(len(y_all)) if i % 5 != 0]
    X_tr = [torch.stack([X_all[li][i] for i in idx_tr]) for li in range(L)]
    y_tr = [y_all[i] for i in idx_tr]
    X_ev = [torch.stack([X_all[li][i] for i in idx_ev]) for li in range(L)]
    y_ev = [y_all[i] for i in idx_ev]
    accs, f1s = balanced_linear_probe(X_tr, y_tr, X_ev, y_ev, DEV, layer_seed=17)
    best_f1 = max(f1s)
    del model, X_all, X_tr, X_ev
    torch.cuda.empty_cache()
    return {"channel": "random", "best_f1_macro": round(float(best_f1), 4),
            "best_layer": int(f1s.index(best_f1)), "n_layers": L,
            "n_train": len(y_tr), "n_eval": len(y_ev),
            "protocol": "eval_matrix-random-i%5-balanced-layerseed17"}


def write_verified(dst: Path, payload: str):
    tmp = ROOT / "p2_37_tmp" / dst.name
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(payload)
    last = None
    for _ in range(5):
        try:
            shutil.copyfile(tmp, dst)
            if dst.read_text() == payload:
                return
        except OSError as exc:
            last = exc
            time.sleep(10)
    raise RuntimeError(f"write-verify failed for {dst}: {last}")


def main():
    global RUN
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=RUN)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    run_dir, out = args.run_dir, args.out
    RUN = run_dir
    if sha256_file(REC_LOCAL) != REC_SHA:
        raise RuntimeError("recovered parquet sha256 mismatch")
    P.SPLIT_8080 = str(REC_LOCAL)
    C.SPLIT_8080 = str(REC_LOCAL)
    guard = GPUGuard(DEV)
    guard.check()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback forbidden")
    out.mkdir(parents=True, exist_ok=True)
    traj_path = out / "trajectory.jsonl"
    done = load_done(traj_path)
    nts = ckpt_nts(run_dir)
    if not nts:
        print("P2_37_NO_CKPTS_YET", flush=True)
        return
    for nt in nts:
        for channel, fn in (("family", probe_family), ("random", probe_random)):
            if (nt, channel) in done:
                continue
            t0 = time.time()
            row = fn(nt)
            row.update({"ckpt_nt": nt, "run": run_dir.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "elapsed_s": round(time.time() - t0, 1)})
            append_row(traj_path, row)
            print(f"P2_37_PROBE {channel} nt={nt} f1={row['best_f1_macro']} layer={row['best_layer']} ({row['elapsed_s']}s)", flush=True)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    final_nt = int(manifest.get("final_nt") or 0)
    rows = [json.loads(line) for line in traj_path.read_text().splitlines() if line.strip()]
    covered = {(r["ckpt_nt"], r["channel"]) for r in rows}
    complete = final_nt >= BUDGET_NT and all((nt, ch) in covered for nt in nts for ch in ("family", "random"))
    if not complete:
        print(f"P2_37_PARTIAL final_nt={final_nt} ckpts={len(nts)} rows={len(rows)}", flush=True)
        return
    series = {ch: sorted([r for r in rows if r["channel"] == ch], key=lambda r: r["ckpt_nt"]) for ch in ("family", "random")}
    anchors = {}
    for ch, hist in ANCHORS.items():
        for hist_nt, hist_f1 in hist.items():
            near = min(series[ch], key=lambda r: abs(r["ckpt_nt"] - hist_nt))
            anchors[f"{ch}@{hist_nt}"] = {"historical_f1": hist_f1, "nearest_ckpt_nt": near["ckpt_nt"],
                                          "reproduced_f1": near["best_f1_macro"],
                                          "abs_diff": round(abs(near["best_f1_macro"] - hist_f1), 4),
                                          "note": "descriptive; recovered corpus cohort, not a bitwise gate"}
    fam = series["family"]
    rnd = series["random"]
    peak = max(fam, key=lambda r: r["best_f1_macro"])
    fam_terminal = fam[-1]["best_f1_macro"]
    rnd_at_1b = min(rnd, key=lambda r: abs(r["ckpt_nt"] - 1_000_000_000))["best_f1_macro"]
    rnd_terminal = rnd[-1]["best_f1_macro"]
    pattern = {
        "family_peak_nt_le_2B": bool(peak["ckpt_nt"] <= 2_000_000_000),
        "family_terminal_le_peak_minus_0.05": bool(fam_terminal <= peak["best_f1_macro"] - 0.05),
        "random_terminal_ge_1B_plus_0.02": bool(rnd_terminal >= rnd_at_1b + 0.02),
    }
    pattern_ok = all(pattern.values())
    status = "validated" if pattern_ok else "pattern_not_reproduced"
    summary = {
        "protocol": "P2.37; 30M s17 b59 retrain on recovered corpus; 100M-nt ckpt grid; family=P2.18 protocol; random=eval_matrix i%5 balanced protocol; split-qualified cohort",
        "status": status,
        "run_dir": str(run_dir), "manifest_final_nt": final_nt,
        "n_ckpts": len(nts), "ckpt_nts": nts,
        "trajectory": {ch: [{"ckpt_nt": r["ckpt_nt"], "best_f1_macro": r["best_f1_macro"], "best_layer": r["best_layer"]} for r in series[ch]] for ch in series},
        "anchors": anchors, "pattern_gates": pattern,
        "family_peak": {"ckpt_nt": peak["ckpt_nt"], "f1": peak["best_f1_macro"]},
        "family_terminal_f1": fam_terminal, "random_terminal_f1": rnd_terminal,
    }
    prov = {
        "status": status,
        "split": {"path": str(REC_LOCAL), "sha256": REC_SHA, "cohort": "recovered split-qualified"},
        "training": {"model": "RNA-Sc-30M", "seed": 17, "budget_nt": BUDGET_NT, "manifest_final_nt": final_nt,
                     "stop_reason": manifest.get("stop_reason"), "cpu_fallback_count": int(manifest.get("cpu_fallback_count") or 0)},
        "probe": {"family": {"n_train": FAMILY_N_TRAIN, "n_test": FAMILY_N_TEST, "epochs": 8, "layer_seed_rule": "17+layer"},
                  "random": {"n_all": RANDOM_N_ALL, "split_rule": "i%5==0 eval", "probe": "balanced_linear_probe", "layer_seed": 17}},
        "script_sha256": sha256_file(Path(__file__)),
        "torch_version": torch.__version__, "device": DEV,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_verified(out / "summary.json", json.dumps(summary, indent=1))
    write_verified(out / "provenance.json", json.dumps(prov, indent=1))
    print(f"P2_37_DONE {json.dumps({'status': status, 'pattern': pattern, 'family_peak_nt': peak['ckpt_nt'], 'family_terminal': fam_terminal, 'random_terminal': rnd_terminal})}", flush=True)
    if not pattern_ok:
        sys.exit(3)


if __name__ == "__main__":
    main()