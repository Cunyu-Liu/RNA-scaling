#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G1：多数据集统一解析为 bpRNA 一致 records（CPU 轻量）。

约定（与训练域 p2_25 一致）：ids=encode(seq)（ACGU，T→U，≤MAXNT=256），8≤len≤256；
pairs 0-indexed 嵌套、滤 ≤len(ids)；0-crossing 自检。源 jsonl 已含 0-indexed pairs。
索引对齐：用 keep-mask 重映射原始位置→编码位置（无丢字符时与 p2_25 naive 逐字一致），
报告 dropped_char 诊断。产物 results/P2_65_generalize/<ds>/records.json + summary.json。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402

SRC = Path("/root/rna_jepa_data/ss_data/jsonl")
OUT_ROOT = p25.BASE / "results" / "P2_65_generalize"
ALPHABET = "ACGU"
DATASETS = {
    "bprna_ts0": "bprna_ts0.jsonl",
    "archiveii": "archiveii.jsonl",
    "testsetb": "testsetb.jsonl",
    "rfam_temporal": "rfam_temporal.jsonl",
    "rfam_fam": "rfam_fam.jsonl",
    "pdb_ts1": "ref_pdb_ts1.jsonl",
    "pdb_ts2": "ref_pdb_ts2.jsonl",
    "pdb_ts3": "ref_pdb_ts3.jsonl",
    "pdb_ts_hard": "ref_pdb_ts_hard.jsonl",
}
COHORT = {
    "bprna_ts0": "in_domain_extended (bpRNA TS0, same corpus as test150; NOT independent)",
    "archiveii": "independent",
    "testsetb": "independent (e2efold/RNAStralign-style; verify official split before paper claim)",
    "rfam_temporal": "independent (temporal split; primary Rfam representative)",
    "rfam_fam": "independent (large; optional/subset)",
    "pdb_ts1": "independent_experimental",
    "pdb_ts2": "independent_experimental",
    "pdb_ts3": "independent_experimental",
    "pdb_ts_hard": "independent_experimental_hard",
}


def encode_remap(seq: str):
    """返回 (ids, old2new)。keep ACGU（T→U），截断 256；old2new 映射原始 0-indexed 位置。"""
    raw = seq.upper().replace("T", "U")
    ids, old2new = [], {}
    for old, ch in enumerate(raw):
        if ch in ALPHABET:
            if len(ids) >= p25.MAXNT:
                break
            old2new[old] = len(ids)
            ids.append(ALPHABET.index(ch))
    n_drop = sum(1 for ch in raw if ch not in ALPHABET)
    return ids, old2new, n_drop


def crossing_count(pairs):
    ps = sorted(pairs)
    c = 0
    for a in range(len(ps)):
        i, j = ps[a]
        for b in range(a + 1, len(ps)):
            k, l = ps[b]
            if i < k < j < l:
                c += 1
    return c


def parse_one(name, fn):
    rows = [json.loads(l) for l in (SRC / fn).read_text().splitlines() if l.strip()]
    records = []
    n_short = n_long = n_drop_total = n_cross_sample = 0
    for ri, row in enumerate(rows):
        seq = row["seq"]
        ids, old2new, n_drop = encode_remap(seq)
        n_drop_total += n_drop
        if len(ids) < 8:
            n_short += 1
            continue
        if len(seq) > p25.MAXNT:
            n_long += 1
            continue
        pairs = []
        for a, b in row["pairs"]:
            a, b = int(a), int(b)
            if a in old2new and b in old2new:
                na, nb = old2new[a], old2new[b]
                if na != nb:
                    pairs.append(tuple(sorted((na, nb))))
        pairs = sorted(set(pairs))
        if ri < 300:
            n_cross_sample += crossing_count(pairs)
        records.append({"id": row.get("name", f"{name}_{ri}"), "family": name,
                        "ids": ids, "pairs": pairs})
    lens = [len(r["ids"]) for r in records]
    npairs = [len(r["pairs"]) for r in records]
    summary = {
        "dataset": name, "source": str(SRC / fn), "source_rows": len(rows),
        "cohort": COHORT[name], "n_records": len(records),
        "filtered_short_lt8": n_short, "filtered_long_gt256": n_long,
        "dropped_nonACGU_chars_total": n_drop_total,
        "pair_convention": "0-indexed nested; keep-mask remap (== p2_25 naive when 0 drops); filtered to len(ids)",
        "crossing_self_check_first300": n_cross_sample,
        "len_min_med_max": [min(lens), int(np.median(lens)), max(lens)],
        "pairs_min_med_max": [min(npairs), int(np.median(npairs)), max(npairs)],
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.json").write_text(json.dumps(records))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"G1_PARSED {name} {json.dumps({k: summary[k] for k in ['n_records','filtered_short_lt8','filtered_long_gt256','dropped_nonACGU_chars_total','crossing_self_check_first300','len_min_med_max']})}", flush=True)
    return summary


def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else list(DATASETS)
    summaries = {}
    for name in only:
        summaries[name] = parse_one(name, DATASETS[name])
    (OUT_ROOT / "parse_summary.json").write_text(json.dumps(summaries, indent=1))
    print("G1_DONE", json.dumps({k: v["n_records"] for k, v in summaries.items()}), flush=True)


if __name__ == "__main__":
    main()