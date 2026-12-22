"""Prepare the bpRNA-new confirmation panel and cache frozen P2.92 inputs."""
import argparse
import csv
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

import p2_84_budget_readout as p84


def read(path):
    return json.loads(path.read_text())


def family_map(seed_file, wanted):
    """Join by accession and oriented coordinates. Require the ungapped sequence too."""
    hits = defaultdict(set)
    with gzip.open(seed_file, "rt", encoding="latin-1") as f:
        for line in f:
            if line.startswith("#=GF AC"):
                accession = line.split()[2]
            elif line.startswith("#=GF TP"):
                kind = line.split(maxsplit=2)[2].strip()
            elif line.strip() and not line.startswith(("#", "/")):
                name, aligned = line.split()
                if name in wanted:
                    seq = aligned.upper().replace(".", "").replace("-", "").replace("T", "U")
                    hits[(name, seq)].add((accession, kind))
    return hits


def sample_panel(args):
    with args.source.open() as f:
        raw = [json.loads(line) for line in f if line.strip()]
    def seed_name(r):
        name, span = r["name"].removesuffix(".bpseq").rsplit("_", 1)
        return name + "/" + span
    hits = family_map(args.rfam_seed, {seed_name(r) for r in raw})
    with gzip.open(args.old_families, "rt", encoding="latin-1") as f:
        old = {line.split("\t", 1)[0] for line in f}
    bp = pq.read_table(args.base / "data/bpRNA_parsed.parquet", columns=["seq"]).column("seq").to_pylist()
    forbidden = {"".join(c for c in s.upper().replace("T", "U") if c in "ACGU")[:256] for s in bp}
    archive = read(args.base / "results/P2_91_external_family/panel_records.json")
    forbidden.update("".join("ACGU"[i] for i in r["ids"]) for r in archive)
    reasons = Counter()
    typed = defaultdict(list)
    for r in raw:
        seq = r["seq"].upper().replace("T", "U")
        if not 8 <= len(seq) <= 256 or set(seq) - set("ACGU"):
            reasons["length_or_alphabet"] += 1
            continue
        matches = hits[(seed_name(r), seq)]
        if len(matches) != 1:
            reasons["unmapped_or_ambiguous"] += 1
            continue
        family, kind = next(iter(matches))
        if family in old or not (set(kind.replace(";", " ").split()) & {"snRNA", "rRNA", "tRNA"}):
            reasons["old_family_or_other_class"] += 1
            continue
        if seq in forbidden:
            reasons["overlap_with_bpRNA_or_ArchiveII"] += 1
            continue
        pairs = sorted(map(tuple, r["pairs"]))
        if any(not 0 <= i < j < len(seq) for i, j in pairs):
            raise ValueError(f"invalid zero-based coordinates for {r['name']}")
        typed[seq].append(dict(name=r["name"], family=family, kind=kind,
                               ids=["ACGU".index(c) for c in seq], pairs=pairs))
    families = defaultdict(list)
    for rows in typed.values():
        first = min(rows, key=lambda x: x["name"])
        if any(r["family"] != first["family"] or r["pairs"] != first["pairs"] for r in rows):
            reasons["conflicting_sequence_group"] += len(rows)
        else:
            reasons["duplicate_sequence"] += len(rows) - 1
            families[first["family"]].append(first)
    rng = random.Random(9201)
    chosen = sorted(rng.sample(sorted(families), min(200, len(families))))
    panel = []
    for family in chosen:
        rows = sorted(families[family], key=lambda r: r["name"])
        panel.extend(sorted(rng.sample(rows, min(5, len(rows))), key=lambda r: r["name"]))
    if not panel:
        raise ValueError("no bpRNA-new sequences passed the frozen family and sequence filters")
    reasons["family_or_record_cap"] = sum(map(len, families.values())) - len(panel)
    if sum(reasons.values()) + len(panel) != len(raw):
        raise ValueError("panel exclusions do not account for all input records")
    meta = dict(source_records=len(raw), excluded=dict(reasons), eligible_families=len(families),
                selected_families=len(chosen), selected_records=len(panel), seed=9201,
                source=args.source.name, seed_alignment="Rfam 14.2", prior_family_list="Rfam 12.2")
    return panel, meta


def hidden_for(run, panel, args, p25):
    from rna_sc.probe import load_encoder
    model, ck = load_encoder(str(args.base / "weights" / run))
    n = ck["cfg"]["arch"]["n_layers"]
    hidden = p25.collect_hidden(model.to(args.device).half().eval(), panel,
                                [n // 3, n // 2, 2 * n // 3, n - 1], args.device)
    del model, ck
    torch.cuda.empty_cache()
    return hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("src", "base", "out", "source", "rfam-seed", "old-families"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    p25, _, v9, _, _ = p84.load_modules(args.src)
    args.out.mkdir(parents=True, exist_ok=True)
    panel, meta = sample_panel(args)
    records_path = args.out / "panel_records.json"
    serializable = json.loads(json.dumps(panel))
    if records_path.exists() and read(records_path) != serializable:
        raise ValueError("cached inputs belong to another panel")
    p84.dump(records_path, panel)
    print(f"selected {len(panel)} RNAs in {meta['selected_families']} families", flush=True)
    for scale in ("650M", "100M", "30M", "300M"):
        for budget, run in zip(("2B", "5.9B"), p84.SCALE_RUNS[scale]):
            cache = args.out / f"panel_hidden_{scale}_{budget}.npz"
            # The historical caches retain the identity of the exact encoder checkpoint.
            old_dir = args.base / "results" / ("P2_84_budget_readout" if scale == "100M" else f"P2_85_cross_scale/{scale}")
            filename = read(old_dir / f"hidden_{budget}.json")["checkpoint"]
            latest = max((args.base / "weights" / run).glob("ckpt_*.pt"),
                         key=lambda p: int(p.name.split("_nt")[1].split("_")[0]))
            if latest.name != filename:
                raise ValueError(f"{run}: default encoder loader would select another checkpoint")
            if not cache.exists():
                hidden = hidden_for(run, panel, args, p25)
                tmp = cache.with_suffix(".npz.tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **{f"seq_{i}": h for i, h in enumerate(hidden)})
                tmp.replace(cache)
            if scale == "650M" and budget == "2B":
                teacher_dir = args.base / "results/P2_84_budget_readout"
                teacher = p25.JointMLP(read(teacher_dir / "teacher.json")["dim"]).to(args.device)
                teacher.load_state_dict(torch.load(teacher_dir / "teacher.pt", map_location=args.device, weights_only=True))
                with np.load(cache) as f:
                    teacher_hidden = [f[f"seq_{i}"] for i in range(len(panel))]
                pools = v9.make_pools(teacher.eval(), teacher_hidden, panel, args.device)
                p84.dump(args.out / "panel_pools.json", [sorted(p) for p in pools])
                meta["pool_recall"] = v9.pool_recall(panel, pools)
                rows = []
                for i, (rec, pool) in enumerate(zip(panel, pools)):
                    truth = p25.normalize_pairs(rec["pairs"])
                    rows.append(dict(index=i, name=rec["name"], family=rec["family"], kind=rec["kind"],
                                     length=len(rec["ids"]), reference_pairs=len(truth), candidates=len(pool),
                                     positives_in_pool=len(pool & truth)))
                meta["rna_without_pool_positive"] = sum(r["positives_in_pool"] == 0 for r in rows)
                with (args.out / "panel_index.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                p84.dump(args.out / "panel_meta.json", meta)
            print(f"cached {scale} {budget}", flush=True)


if __name__ == "__main__":
    main()
