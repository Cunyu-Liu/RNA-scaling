#!/usr/bin/env python3
from __future__ import annotations

"""P2.42 层B 前置：ArchiveII → bpRNA 一致 records（零样本测试集准备，CPU 轻量）。

bpRNA 约定（已核：12317 条 0 crossing pairs，全嵌套）：ids=encode(seq)≤MAXNT(256)，
pairs 为 0-indexed 嵌套对。ArchiveII 含假结（[]{}<>），为公平对齐**只取 canonical () 嵌套对**
（假结字符视为未配对），与 bpRNA 去假结约定一致。长度过滤 8≤len(ids)≤256（避免截断伪影）。
产出 records.json（ids+pairs+id+family）+ summary（计数/长度/对数/家族分布/嵌套自检 0 crossing）。
零样本 GPU 评测（RNA-Sc-650M 前向 + 已训 v15 头）待授权后接续。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2_25_solver_candidate_recall as p25  # noqa: E402

ARCHIVEII = Path("/teams/HoulabData_1788502323/liucunyu/sysdisk_moved/rnaft_restore/03_RNA迁移学习_rna-sc/data_corpus/archiveii.parquet")
OUT = p25.BASE / "results" / "P2_42_generalize" / "layerB_archiveii"


def dotbracket_nested_pairs(db: str):
    """canonical () 嵌套对（1-indexed）；假结 []{}<> 及字母视为未配对。"""
    stack = []
    pairs = []
    for i, ch in enumerate(db):
        if ch == "(":
            stack.append(i + 1)
        elif ch == ")":
            if stack:
                a = stack.pop()
                pairs.append((a, i + 1))
    return pairs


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
    t = pq.read_table(ARCHIVEII).to_pylist()
    records = []
    n_cross = 0
    n_long = 0
    n_short = 0
    for row in t:
        seq = row["sequence"]
        db = row["secondary_structure"]
        ids = p25.encode(seq)
        if len(ids) < 8:
            n_short += 1
            continue
        if len(seq) > p25.MAXNT:
            n_long += 1
            continue
        pr1 = dotbracket_nested_pairs(db)
        pairs = [(a - 1, b - 1) for a, b in pr1 if a <= len(ids) and b <= len(ids)]
        if crossing_count(pairs) > 0:
            n_cross += 1
        records.append({"id": row["id"], "family": row["family"], "ids": ids, "pairs": pairs})
    lens = [len(r["ids"]) for r in records]
    npairs = [len(r["pairs"]) for r in records]
    fams = {}
    for r in records:
        fams[r["family"]] = fams.get(r["family"], 0) + 1
    summary = {
        "source": str(ARCHIVEII), "source_rows": len(t),
        "n_records": len(records), "filtered_short_lt8": n_short, "filtered_long_gt256": n_long,
        "pair_convention": "canonical () nested only; pseudoknot []{}<> treated unpaired (matches bpRNA 0-crossing)",
        "crossing_self_check": n_cross,
        "len_min_med_max": [min(lens), int(np.median(lens)), max(lens)],
        "pairs_min_med_max": [min(npairs), int(np.median(npairs)), max(npairs)],
        "n_families": len(fams), "family_counts": dict(sorted(fams.items(), key=lambda x: -x[1])),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps(records))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"P2_42_ARCHIVEII_PARSED {json.dumps({k: summary[k] for k in ['n_records','filtered_short_lt8','filtered_long_gt256','crossing_self_check','len_min_med_max','pairs_min_med_max','n_families']})}", flush=True)


if __name__ == "__main__":
    main()