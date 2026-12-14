#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 层B 前置：testsetB → bpRNA 一致 records（零样本测试集#2，CPU 轻量）。

testsetB（e2efold/RNAStralign 风格独立 bpseq 测试集，源 /root/rna_jepa_data/ss_data/jsonl/testsetb.jsonl，
428 条，name=testsetb_*.bpseq）已含 seq + 0-indexed pairs + n_crossing=0 + is_pseudoknot=false。
ids=encode(seq)≤256；pairs 已 0-indexed，过滤 ≤len(ids)。全部 428 条 8≤len≤256（无需长度过滤）。
嵌套自检 0 crossing。与 bpRNA 训练域独立，作跨数据集零样本测试集#2（与 ArchiveII#1 合计≥2）。
 provenance 备注：testsetB 命名/格式与 e2efold RNAStralign testsetB 一致；论文主张前需对 e2efold 官方 split 复核。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402

SRC = Path("/root/rna_jepa_data/ss_data/jsonl/testsetb.jsonl")
OUT = p25.BASE / "results" / "P2_42_generalize" / "layerB_testsetb"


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


def main():
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    records = []
    n_cross = 0
    n_short = 0
    for row in rows:
        ids = p25.encode(row["seq"])
        if len(ids) < 8:
            n_short += 1
            continue
        pairs = [(int(a), int(b)) for a, b in row["pairs"] if a < len(ids) and b < len(ids)]
        if crossing_count(pairs) > 0:
            n_cross += 1
        records.append({"id": row["name"], "family": "testsetB", "ids": ids, "pairs": pairs})
    lens = [len(r["ids"]) for r in records]
    npairs = [len(r["pairs"]) for r in records]
    summary = {
        "source": str(SRC), "source_rows": len(rows),
        "dataset": "testsetB (e2efold/RNAStralign-style independent bpseq test set; verify vs official split before paper claim)",
        "n_records": len(records), "filtered_short_lt8": n_short,
        "pair_convention": "source pairs already 0-indexed nested (n_crossing=0, is_pseudoknot=false); filtered to len(ids)",
        "crossing_self_check": n_cross,
        "len_min_med_max": [min(lens), int(np.median(lens)), max(lens)],
        "pairs_min_med_max": [min(npairs), int(np.median(npairs)), max(npairs)],
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps(records))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"P2_42_TESTSETB_PARSED {json.dumps({k: summary[k] for k in ['n_records','filtered_short_lt8','crossing_self_check','len_min_med_max','pairs_min_med_max']})}", flush=True)


if __name__ == "__main__":
    main()