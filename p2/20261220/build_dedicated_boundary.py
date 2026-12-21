#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GIGA = ROOT / "p2/20261220/results_reproduction_gate/giga_summary/summary.json"
BPFOLD = ROOT / "p2/20261216/results_p265_generalize/bpfold"
RNAFOLD = ROOT / "p2/20261216/results_p265_generalize/rnafold"
OUT = ROOT / "p2/20261220/results_protocol_audit/dedicated_boundary.json"
REPORT = OUT.with_suffix(".md")
DATASETS = (
    ("archiveii", "ArchiveII"),
    ("testsetb", "testsetB"),
    ("rfam_temporal", "Rfam-temporal"),
    ("bprna_ts0", "bpRNA-TS0"),
    ("pdb_ts1", "PDB-TS1"),
    ("pdb_ts2", "PDB-TS2"),
    ("pdb_ts3", "PDB-TS3"),
    ("pdb_ts_hard", "PDB-TS-hard"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    giga = json.loads(GIGA.read_text())
    rows = []
    sources = {str(GIGA.relative_to(ROOT)): sha256(GIGA)}
    for dataset, label in DATASETS:
        bp_path = BPFOLD / f"{dataset}.json"
        rf_path = RNAFOLD / f"{dataset}.json"
        bp = json.loads(bp_path.read_text())
        rf = json.loads(rf_path.read_text())
        if bp["dataset"] != dataset or rf["dataset"] != dataset:
            raise ValueError(f"dataset mismatch: {dataset}")
        giga_f1 = float(giga["datasets"][dataset]["K20+GC"]["S2_bilinear_DP"]["solver_mean"])
        bp_f1 = float(bp["f1"])
        rf_f1 = float(rf["arms"]["mfe"]["f1"])
        rows.append({
            "dataset": dataset,
            "label": label,
            "n": int(bp["n_records"]),
            "giga_k20_gc": giga_f1,
            "rnafold_mfe": rf_f1,
            "bpfold": bp_f1,
            "giga_minus_rnafold": giga_f1 - rf_f1,
            "giga_minus_bpfold": giga_f1 - bp_f1,
            "bpfold_ci95": bp["f1_ci95"],
            "rnafold_mfe_ci95": rf["arms"]["mfe"]["f1_ci95"],
        })
        sources[str(bp_path.relative_to(ROOT))] = sha256(bp_path)
        sources[str(rf_path.relative_to(ROOT))] = sha256(rf_path)
    keys = ("giga_k20_gc", "rnafold_mfe", "bpfold", "giga_minus_rnafold", "giga_minus_bpfold")
    macro = {key: sum(row[key] for row in rows) / len(rows) for key in keys}
    result = {
        "protocol": "Current corrected RiNALMo-giga K20+GC three-seed means versus dedicated-model per-dataset F1; RNAfold uses MFE.",
        "per_dataset": rows,
        "macro_mean": macro,
        "wins": {
            "giga_over_rnafold": sum(row["giga_minus_rnafold"] > 0 for row in rows),
            "giga_over_bpfold": sum(row["giga_minus_bpfold"] > 0 for row in rows),
            "total": len(rows),
        },
        "source_sha256": sources,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Dedicated-model boundary by dataset",
        "",
        "Current corrected RiNALMo-giga K20+GC values are three-seed means. RNAfold is the deterministic MFE baseline; BPfold is the reported dedicated-model baseline. Deltas are descriptive and do not constitute a paired test against deterministic external models.",
        "",
        "| Dataset | n | Giga K20+GC | RNAfold-MFE | BPfold | Giga−RNAfold | Giga−BPfold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['n']} | {row['giga_k20_gc']:.4f} | {row['rnafold_mfe']:.4f} | "
            f"{row['bpfold']:.4f} | {row['giga_minus_rnafold']:+.4f} | {row['giga_minus_bpfold']:+.4f} |"
        )
    lines += [
        "",
        f"Macro means: giga {macro['giga_k20_gc']:.4f}, RNAfold-MFE {macro['rnafold_mfe']:.4f}, BPfold {macro['bpfold']:.4f}.",
        f"Giga exceeds RNAfold in {result['wins']['giga_over_rnafold']}/8 datasets and BPfold in {result['wins']['giga_over_bpfold']}/8 datasets.",
        "",
    ]
    REPORT.write_text("\n".join(lines))
    print(json.dumps({"output": str(OUT), "report": str(REPORT), "macro_mean": macro, "wins": result["wins"]}, indent=2))


if __name__ == "__main__":
    main()
