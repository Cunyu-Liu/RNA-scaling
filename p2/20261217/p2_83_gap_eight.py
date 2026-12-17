from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DATASETS = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
KEYS = ["eligible_oracle_f1", "candidate_oracle_f1", "no_stack_f1", "mea_f1",
        "protocol_loss", "ranking_basic_decode_loss", "global_decode_loss"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--giga-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    per_dataset = {}
    for name in DATASETS:
        path = args.giga_dir / f"{name}.json"
        obj = json.loads(path.read_text())
        gap = obj["solvers"]["gap_decomposition"]["per_seed"]
        if set(gap) != {"2701", "2702", "2703"}:
            raise RuntimeError(f"seed coverage mismatch: {name}")
        vals = {k: float(np.mean([gap[s][k] for s in gap])) for k in KEYS}
        if abs((vals["protocol_loss"] + vals["ranking_basic_decode_loss"] + vals["global_decode_loss"]) -
               (vals["eligible_oracle_f1"] - vals["mea_f1"])) > 1e-9:
            raise RuntimeError(f"decomposition does not sum: {name}")
        per_dataset[name] = vals
    macro = {k: float(np.mean([per_dataset[d][k] for d in DATASETS])) for k in KEYS}
    gap = macro["eligible_oracle_f1"] - macro["mea_f1"]
    macro["shares_of_eligible_oracle_gap"] = {
        "candidate_recall": macro["protocol_loss"] / gap,
        "scoring_basic_decode": macro["ranking_basic_decode_loss"] / gap,
        "global_decode": macro["global_decode_loss"] / gap,
    }
    macro["decision"] = {
        "scoring_priority": bool(macro["shares_of_eligible_oracle_gap"]["scoring_basic_decode"] >= 0.70),
        "recall_parallel_priority": bool(macro["shares_of_eligible_oracle_gap"]["candidate_recall"] >= 0.20),
        "global_decoder_gain": macro["global_decode_loss"] < 0,
    }
    result = {"task": "T-P2.83 eight-dataset giga gap decomposition", "datasets": DATASETS,
              "per_dataset": per_dataset, "macro_mean": macro}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eight_dataset.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = ["# T-P2.83 eight-dataset giga gap decomposition", "",
             "| Dataset | Eligible oracle | Candidate oracle | No-stack | MEA | Recall loss | Scoring loss | Global decode loss |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in DATASETS:
        r = per_dataset[name]
        lines.append(f"| {name} | {r['eligible_oracle_f1']:.4f} | {r['candidate_oracle_f1']:.4f} | {r['no_stack_f1']:.4f} | {r['mea_f1']:.4f} | {r['protocol_loss']:.4f} | {r['ranking_basic_decode_loss']:.4f} | {r['global_decode_loss']:.4f} |")
    lines += ["", "## Macro mean", "",
              f"Eligible oracle {macro['eligible_oracle_f1']:.4f}; candidate oracle {macro['candidate_oracle_f1']:.4f}; no-stack {macro['no_stack_f1']:.4f}; MEA {macro['mea_f1']:.4f}.",
              f"Recall loss {macro['protocol_loss']:.4f} ({macro['shares_of_eligible_oracle_gap']['candidate_recall']:.1%}); scoring/basic decode loss {macro['ranking_basic_decode_loss']:.4f} ({macro['shares_of_eligible_oracle_gap']['scoring_basic_decode']:.1%}); global decode loss {macro['global_decode_loss']:.4f} ({macro['shares_of_eligible_oracle_gap']['global_decode']:.1%}).",
              "", "Negative global-decoding loss indicates a decoder gain."]
    (args.out / "eight_dataset_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(macro, indent=1))


if __name__ == "__main__":
    main()
