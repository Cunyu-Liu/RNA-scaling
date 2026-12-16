#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.69 BPfold（Nature Commun 2025 SOTA）在 P2.65 同一 8 数据集评测。

records.json → fasta(ACGU, header nm__i) → BPfold CLI (--out_type dbn --ignore_nc) →
读 <ds>/<nm>__i.dbn 的 dbn 行 → 嵌套 canonical pairs → pair-F1（与 RNAfold/求解器同协议）。
产物 P2_69_bpfold/<ds>.json + summary。用 llr_env（已装 BPfold）+ model_predict 权重。
用法：python p2_69_bpfold_eval.py --ckpt /home/cunyuliu/BPfold/model_predict --datasets pdb_ts1,...
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402

OUT_ROOT = p25.BASE / "results" / "P2_65_generalize"
OUT = p25.BASE / "results" / "P2_69_bpfold"
FASTA_DIR = OUT / "fasta"
DBN_ROOT = OUT / "dbn"
ALPHABET = "ACGU"
ORDER = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]


def dbn_to_nested(dbn):
    stack, pairs = [], []
    for i, ch in enumerate(dbn):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                pairs.append((stack.pop(), i))
    return p25.normalize_pairs(pairs)


def read_dbn(path):
    txt = path.read_text().splitlines()
    for line in txt:
        s = line.strip()
        if s and set(s) <= set(".()[]{}<>"):
            return s
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/cunyuliu/BPfold/model_predict")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--exe", default="/home/cunyuliu/llr_env/bin/BPfold")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FASTA_DIR.mkdir(parents=True, exist_ok=True)
    DBN_ROOT.mkdir(parents=True, exist_ok=True)
    names = args.datasets.split(",") if args.datasets else [n for n in ORDER if (OUT_ROOT / n / "records.json").exists()]
    summary = {}
    for nm in names:
        recs = json.loads((OUT_ROOT / nm / "records.json").read_text())
        fa = FASTA_DIR / f"{nm}.fasta"
        with fa.open("w") as fh:
            for i, r in enumerate(recs):
                seq = "".join(ALPHABET[x] for x in r["ids"])
                fh.write(f">{nm}__{i}\n{seq}\n")
        outdir = DBN_ROOT / nm
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"P2.69 BPfold CLI {nm} n={len(recs)}...", flush=True)
        t0 = time.time()
        proc = subprocess.run([args.exe, "--checkpoint_dir", args.ckpt, "--input", str(fa),
                               "--output", str(outdir), "--out_type", "dbn", "--ignore_nc"],
                              capture_output=True, text=True, timeout=7200)
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"P2.69 {nm} CLI FAILED rc={proc.returncode} tail={proc.stderr[-300:]}", flush=True)
            continue
        f1s, prs, rcs = [], [], []
        for i, rec in enumerate(recs):
            p = outdir / f"{nm}__{i}.dbn"
            if not p.exists():
                continue
            truth = p25.normalize_pairs([tuple(x) for x in rec["pairs"]])
            preds = dbn_to_nested(read_dbn(p))
            f1, pr, rc = p25.prf(preds, truth)
            f1s.append(f1); prs.append(pr); rcs.append(rc)
        if not f1s:
            print(f"P2.69 {nm} no dbn outputs", flush=True); continue
        entry = {"dataset": nm, "n_records": len(recs), "n_pred": len(f1s),
                 "f1": float(np.mean(f1s)), "precision": float(np.mean(prs)), "recall": float(np.mean(rcs)),
                 "f1_ci95": p25.bootstrap_ci(f1s, 6901, 2000), "seconds": round(dt, 1)}
        (OUT / f"{nm}.json").write_text(json.dumps(entry, indent=1))
        summary[nm] = {"f1": round(entry["f1"], 4), "n": len(f1s), "sec": round(dt, 1)}
        print(f"P2.69_BPFOLD {nm} f1={entry['f1']:.4f} P={entry['precision']:.4f} R={entry['recall']:.4f} n={len(f1s)}/{len(recs)} t={dt:.0f}s", flush=True)
    (OUT / "summary.json").write_text(json.dumps({"model": "BPfold (Nature Commun 2025, SOTA); canonical nested pairs protocol",
                                                  "per_dataset_f1": summary, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    print("P2.69_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()