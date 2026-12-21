#!/usr/bin/env python3
"""P2.90 frozen confirmation on an unseen test-split panel.

Builds a fixed 300-RNA panel from the held-out bpRNA `test` split (never used
for development), generates candidate pools with the frozen P2.84 teacher and
evaluates all 96 frozen readout heads (4 scales x 4 readouts x 2 budgets x
3 seeds) with their frozen validation calibrations and corrected decoder.
Only forward scoring is performed; no training or calibration is redone.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

import p2_84_budget_readout as p284
import p2_86_full_pool_readout as p286
import p2_84_accel

SEEDS = (2701, 2702, 2703)
ARMS = ("bilinear", "mined", "pool", "fullpool")
SCALES = ("30M", "100M", "300M", "650M")
BUDGETS = ("2B", "5.9B")
PANEL_N = 300
PANEL_SEED = 20261222
sha = p286.sha
dump = p286.dump


def convert_row(row, p25):
    raw = row["seq"].upper().replace("T", "U")
    mapping, ids = {}, []
    for original_index, base in enumerate(raw, start=1):
        if base in "ACGU":
            mapping[original_index] = len(ids)
            ids.append("ACGU".index(base))
            if len(ids) == p25.MAXNT:
                break
    if len(ids) < 8:
        return None
    pairs = [(mapping[i], mapping[j]) for i, j in row["pairs"] if i in mapping and j in mapping]
    return {"ids": ids, "pairs": pairs, "name": row["name"], "source": row["source"]}


def load_panel(base, p25, p284_, p28):
    path = base / "data/bpRNA_parsed.parquet"
    import pyarrow.parquet as pq
    table = pq.read_table(path).to_pylist()
    legacy, fixed = p284_.records_from_parquet(path, p25)
    records, _ = p284_.prepare_split(legacy, fixed, p28)
    dev_seqs = set()
    for recs in records.values():
        for rec in recs:
            dev_seqs.add(tuple(rec["ids"]))
    candidates = []
    overlap_removed = 0
    for row in table:
        if row["split"] != "test":
            continue
        rec = convert_row(row, p25)
        if rec is None:
            continue
        if tuple(rec["ids"]) in dev_seqs:
            overlap_removed += 1
            continue
        candidates.append(rec)
    rng = random.Random(PANEL_SEED)
    panel = rng.sample(candidates, min(PANEL_N, len(candidates)))
    panel = [{k: rec[k] for k in ("ids", "pairs", "name", "source")} for rec in panel]
    return panel, {"source_split": "test", "n_candidates": len(candidates), "n_selected": len(panel),
                   "seed": PANEL_SEED, "parquet_sha256": sha(path),
                   "dev_overlap_removed": overlap_removed,
                   "length_mean": float(np.mean([len(r["ids"]) for r in panel])),
                   "source_counts": {s: sum(1 for r in panel if r["source"] == s)
                                     for s in sorted({r["source"] for r in panel})}}


def prepare(base, out, device):
    p284_, p25, p26, v9, p28, p31 = p286.load_modules(SRC)
    p2_84_accel.patch(p25, p26)
    out.mkdir(parents=True, exist_ok=True)
    panel, meta = load_panel(base, p25, p284_, p28)
    dump(out / "panel_records.json", panel)
    dump(out / "panel_meta.json", meta)
    print(f"P290 panel selected n={len(panel)} mean_len={meta['length_mean']:.1f}", flush=True)
    teacher_dir = base / "results/P2_84_budget_readout"
    teacher_info = json.loads((teacher_dir / "teacher.json").read_text())
    if sha(teacher_dir / "teacher.pt") != teacher_info["checkpoint_sha256"]:
        raise RuntimeError("teacher hash mismatch")
    teacher = p25.JointMLP(int(teacher_info["dim"])).to(device)
    teacher.load_state_dict(torch.load(teacher_dir / "teacher.pt", map_location=device, weights_only=True))
    teacher.eval()
    from rna_sc.probe import load_encoder
    run_dir = base / "weights" / "RNA-Sc-650M_s17"
    model, ck = load_encoder(str(run_dir))
    model = model.to(device).half().eval()
    layers = [int(ck["cfg"]["arch"]["n_layers"]) // 3, int(ck["cfg"]["arch"]["n_layers"]) // 2,
              (2 * int(ck["cfg"]["arch"]["n_layers"])) // 3, int(ck["cfg"]["arch"]["n_layers"]) - 1]
    teacher_hidden = p25.collect_hidden(model, panel, layers, device)
    del model
    torch.cuda.empty_cache()
    pools = v9.make_pools(teacher, teacher_hidden, panel, device)
    dump(out / "panel_pools.json", [sorted(p) for p in pools])
    meta["pool_recall"] = v9.pool_recall(panel, pools)
    meta["no_true_count"] = sum(1 for rec, pool in zip(panel, pools)
                                if not (p284_.normalized(rec, p25) & pool))
    meta["teacher_sha256"] = teacher_info["checkpoint_sha256"]
    dump(out / "panel_meta.json", meta)
    print(f"P290 pools built pool_recall={meta['pool_recall']:.4f} no_true={meta['no_true_count']}", flush=True)


def run_scale(scale, base, out, device, args):
    p284_, p25, p26, v9, p28, p31 = p286.load_modules(SRC)
    p2_84_accel.patch(p25, p26)
    panel = json.loads((out / "panel_records.json").read_text())
    for rec in panel:
        rec["pairs"] = [tuple(p) for p in rec["pairs"]]
    pools = [{tuple(p) for p in pool} for pool in json.loads((out / "panel_pools.json").read_text())]
    results = out / "results"
    results.mkdir(parents=True, exist_ok=True)
    rows_path = results / f"per_sequence_{scale}.csv"
    if rows_path.exists():
        print(f"P290 {scale}: per_sequence exists, skipping", flush=True)
        return
    from rna_sc.probe import load_encoder
    from p2_87_bilinear_baseline import Bilinear
    all_rows = []
    for budget in BUDGETS:
        run_name = p286.SCALE_RUNS[scale][0 if budget == "2B" else 1]
        hidden_cache = out / f"panel_hidden_{scale}_{budget}.npz"
        meta_path = out / f"panel_hidden_{scale}_{budget}.json"
        ck_dir = base / "weights" / run_name
        ck = sorted(ck_dir.glob("ckpt_*.pt"), key=lambda p: int(p.name.split("_nt")[1].split("_")[0]))[-1]
        meta = {"run": run_name, "checkpoint": ck.name, "sha256": sha(ck), "panel_size": len(panel)}
        if hidden_cache.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == meta:
            with np.load(hidden_cache) as data:
                hidden = [data[f"seq_{i}"] for i in range(len(panel))]
        else:
            model, ckpt = load_encoder(str(ck_dir))
            model = model.to(device).half().eval()
            n_layers = int(ckpt["cfg"]["arch"]["n_layers"])
            layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3, n_layers - 1]
            print(f"P290 extracting {scale} {budget} hidden layers={layers}", flush=True)
            hidden = p25.collect_hidden(model, panel, layers, device)
            del model
            torch.cuda.empty_cache()
            tmp = hidden_cache.with_suffix(".npz.tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **{f"seq_{i}": h for i, h in enumerate(hidden)})
            tmp.replace(hidden_cache)
            dump(meta_path, meta)
        budget_key = "2B" if budget == "2B" else "5.9B"
        freeze = json.loads((p286.scale_dirs(base, scale) / "freeze_manifest.json").read_text())
        dir_map = {"mined": p286.scale_dirs(base, scale), "pool": p286.scale_dirs(base, scale),
                   "fullpool": base / "results/P2_86_fullpool" / scale,
                   "bilinear": base / "results/P2_87_bilinear" / scale}
        freeze_map = {"mined": freeze, "pool": freeze,
                      "fullpool": json.loads((dir_map["fullpool"] / "freeze_manifest.json").read_text()),
                      "bilinear": json.loads((dir_map["bilinear"] / "freeze_manifest.json").read_text())}
        for arm in ARMS:
            for seed in SEEDS:
                if arm == "bilinear":
                    path = dir_map[arm] / f"head_{budget_key}_bilinear_seed{seed}.pt"
                    cal_key = f"{budget_key}_bilinear_{seed}"
                    net = Bilinear(hidden[0].shape[1]).to(device)
                else:
                    path = dir_map[arm] / f"head_{budget_key}_{arm}_seed{seed}.pt"
                    cal_key = f"{budget_key}_fullpool_{seed}" if arm == "fullpool" else f"{budget_key}_{arm}_{seed}"
                    net = p25.JointMLP(hidden[0].shape[1]).to(device)
                net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                net.eval()
                params = freeze_map[arm]["calibration"][cal_key]
                if arm == "bilinear":
                    raw = []
                    with torch.no_grad():
                        for h in hidden:
                            H = torch.tensor(np.asarray(h), device=device)
                            raw.append(net.score(H).float().cpu().numpy())
                    bonus = [p26.bonus_matrix(rec["ids"]) for rec in panel]
                else:
                    raw, bonus = v9.arm_scores(net, hidden, panel, device)
                metrics = p26.evaluate(raw, bonus, panel, pools, **params)
                for i, (rec, scores) in enumerate(zip(panel, raw)):
                    truth = p284_.normalized(rec, p25)
                    all_rows.append({"scale": scale, "arm": arm, "budget": budget_key, "seed": seed, "index": i,
                                     "AP": p284_.average_precision(truth, pools[i], scores),
                                     "f1": float(metrics["per_sequence"]["f1"][i]),
                                     "precision": float(metrics["per_sequence"]["precision"][i]),
                                     "recall": float(metrics["per_sequence"]["recall"][i])})
                print(f"P290 {scale} {budget} {arm} seed={seed} F1={metrics['f1']:.6f}", flush=True)
                del net
                torch.cuda.empty_cache()
    with rows_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"P290_SCALE_DONE {scale} rows={len(all_rows)}", flush=True)


def main():
    global SRC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--scale", choices=SCALES)
    args = parser.parse_args()
    SRC = str(args.src)
    if args.prepare:
        prepare(args.base, Path(args.out), args.device)
    elif args.scale:
        run_scale(args.scale, args.base, Path(args.out), args.device, args)
    else:
        raise SystemExit("specify --prepare or --scale")


if __name__ == "__main__":
    main()
