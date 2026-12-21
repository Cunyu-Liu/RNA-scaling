#!/usr/bin/env python3
"""P2.91 external family-annotated confirmation panel from ArchiveII.

Builds a stratified external panel from ArchiveII (<=256 nt, exact-sequence
non-overlap with all bpRNA rows, families with >=10 eligible RNAs, cap 100 per
family), generates candidate pools with the frozen P2.84 teacher, and evaluates
all 96 frozen readout heads with the frozen validation calibrations using the
same scoring/evaluation code as P2.90.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

import p2_84_budget_readout as p284
import p2_86_full_pool_readout as p286
import p2_84_accel
import p2_90_heldout_test as p290

PANEL_CAP_PER_FAMILY = 100
PANEL_SEED = 20261223
MIN_FAMILY_N = 10


def parse_pairs(structure):
    pairs = []
    stacks = {")": "(", "]": "[", "}": "{", ">": "<"}
    open_stack = {v: [] for v in stacks.values()}
    for idx, ch in enumerate(structure):
        if ch in open_stack:
            open_stack[ch].append(idx)
        elif ch in stacks:
            if not open_stack[stacks[ch]]:
                raise ValueError(f"unbalanced structure char {ch} at {idx}")
            left = open_stack[stacks[ch]].pop()
            if left < idx:
                pairs.append((left, idx))
    if any(open_stack[k] for k in open_stack):
        raise ValueError("unclosed structure bracket")
    return sorted(pairs)


def prepare(base, out, device):
    p284_, p25, p26, v9, p28, p31 = p286.load_modules(p290.SRC)
    p2_84_accel.patch(p25, p26)
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    bp_rows = pq.read_table(base / "data/bpRNA_parsed.parquet").to_pylist()
    bp_seq = set("".join(ch for ch in r["seq"].upper().replace("T", "U") if ch in "ACGU") for r in bp_rows)
    ar = pq.read_table(base / "data/archiveii.parquet").to_pylist()
    eligible = []
    overlap_removed = 0
    invalid = 0
    for row in ar:
        seq = "".join(ch for ch in row["sequence"].upper().replace("T", "U") if ch in "ACGU")
        if len(seq) < 8 or len(seq) > p25.MAXNT:
            continue
        if seq in bp_seq:
            overlap_removed += 1
            continue
        try:
            pairs = parse_pairs(row["secondary_structure"])
        except ValueError:
            invalid += 1
            continue
        if not pairs:
            continue
        mapping = {}
        ids = []
        for original_index, base_char in enumerate(row["sequence"].upper().replace("T", "U"), start=1):
            if base_char in "ACGU":
                mapping[original_index] = len(ids)
                ids.append("ACGU".index(base_char))
        pairs0 = sorted({(min(mapping[i + 1], mapping[j + 1]), max(mapping[i + 1], mapping[j + 1]))
                         for i, j in pairs if (i + 1) in mapping and (j + 1) in mapping})
        if not pairs0:
            continue
        eligible.append({"ids": ids, "pairs": pairs0, "name": row["id"], "source": row["family"],
                         "family": row["family"]})
    fam_counts = {}
    for rec in eligible:
        fam_counts.setdefault(rec["family"], []).append(rec)
    selected = []
    rng = random.Random(PANEL_SEED)
    family_summary = {}
    for family in sorted(fam_counts):
        rows = fam_counts[family]
        if len(rows) < MIN_FAMILY_N:
            family_summary[family] = {"eligible": len(rows), "selected": 0, "excluded_small": True}
            continue
        rng.shuffle(rows)
        chosen = rows[:PANEL_CAP_PER_FAMILY]
        selected.extend(chosen)
        family_summary[family] = {"eligible": len(rows), "selected": len(chosen)}
    order = sorted(range(len(selected)), key=lambda i: (selected[i]["family"], selected[i]["name"]))
    panel = [selected[i] for i in order]
    p286.dump(out / "panel_records.json", panel)
    meta = {"source": "ArchiveII (archiveii.parquet) filtered <=256 nt and exact ACGU non-overlap with all bpRNA rows",
            "seed": PANEL_SEED, "n_selected": len(panel), "n_eligible": len(eligible),
            "overlap_removed": overlap_removed, "invalid_structure": invalid,
            "families": family_summary,
            "length_mean": float(np.mean([len(r["ids"]) for r in panel])),
            "archiveii_sha256": p286.sha(base / "data/archiveii.parquet")}
    p286.dump(out / "panel_meta.json", meta)
    print(f"P291 panel selected={len(panel)} families={[(k,v) for k,v in family_summary.items() if v.get('selected')]}", flush=True)
    teacher_dir = base / "results/P2_84_budget_readout"
    teacher_info = json.loads((teacher_dir / "teacher.json").read_text())
    teacher = p25.JointMLP(int(teacher_info["dim"])).to(device)
    teacher.load_state_dict(torch.load(teacher_dir / "teacher.pt", map_location=device, weights_only=True))
    teacher.eval()
    from rna_sc.probe import load_encoder
    model, ck = load_encoder(str(base / "weights" / "RNA-Sc-650M_s17"))
    model = model.to(device).half().eval()
    n = int(ck["cfg"]["arch"]["n_layers"])
    layers = [n // 3, n // 2, (2 * n) // 3, n - 1]
    teacher_hidden = p25.collect_hidden(model, panel, layers, device)
    del model
    torch.cuda.empty_cache()
    pools = v9.make_pools(teacher, teacher_hidden, panel, device)
    p286.dump(out / "panel_pools.json", [sorted(p) for p in pools])
    meta["pool_recall"] = v9.pool_recall(panel, pools)
    meta["no_true_count"] = sum(1 for rec, pool in zip(panel, pools)
                                if not (p284_.normalized(rec, p25) & pool))
    meta["teacher_sha256"] = teacher_info["checkpoint_sha256"]
    p286.dump(out / "panel_meta.json", meta)
    print(f"P291 pools built recall={meta['pool_recall']:.4f} no_true={meta['no_true_count']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("/teams/HoulabData_1788502323/liucunyu/rna-sc-p2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--scale", choices=("30M", "100M", "300M", "650M"))
    args = parser.parse_args()
    p290.SRC = str(args.src)
    if args.prepare:
        prepare(args.base, Path(args.out), args.device)
    elif args.scale:
        p290.run_scale(args.scale, args.base, Path(args.out), args.device, args)
    else:
        raise SystemExit("specify --prepare or --scale")


if __name__ == "__main__":
    main()
