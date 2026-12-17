from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

EXPECTED = {
    "p28_650M.json": "a7e6b904eec5fb4b5d39a4e294516fd41a4babc3d009168c91c054b465a83700",
    "p28_650M_randinit17.json": "ef08293d829a2c7aa2c6d21136508438391d75e556d911c8ebb473a3f8d19ccd",
    "pair_probe_v4.json": "6e0a18a6b2c2e7367d718ccb59f2cc8780bbe823dc8f8bab68b230f76d58ca9d",
    "pair_probe_baseline.json": "7b69562a41a703ad8cba2ec756615344396ad71ae12b603a6a1b2bd122390458",
    "s7_multiset_floor.json": "8b1756ec275bc4984caa3d0259079050f2661b2a9d59ddda18951a8065a1f963",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for name, expected in EXPECTED.items():
        path = args.evidence / name
        if sha256(path) != expected:
            raise RuntimeError(f"hash mismatch: {path}")
    trained = json.loads((args.evidence / "p28_650M.json").read_text())
    randinit = json.loads((args.evidence / "p28_650M_randinit17.json").read_text())
    pair = json.loads((args.evidence / "pair_probe_v4.json").read_text())
    prior = json.loads((args.evidence / "pair_probe_baseline.json").read_text())
    floor_evidence = json.loads((args.evidence / "s7_multiset_floor.json").read_text())

    raw = float(trained["positions"]["resid_post"]["f1"])
    rot = float(trained["positions"]["resid_rot17"]["f1"])
    ri = float(randinit["positions"]["resid_post"]["f1"])
    empirical_floor = (rot + ri) / 2
    paired_rate = float(trained["paired_rate_eval"])
    majority_floor = 2 * paired_rate / (1 + paired_rate)
    auc = float(pair["models"]["650M"]["auc"])
    prior_auc = float(prior["modes"]["dist_ident"])
    result = {
        "task": "T-P2.80 floor-corrected readout table",
        "raw_per_token_f1": raw,
        "randinit_f1": ri,
        "random_rotation_f1": rot,
        "empirical_floor": empirical_floor,
        "defloor_f1": (raw - empirical_floor) / (1 - empirical_floor),
        "paired_rate": paired_rate,
        "majority_class_floor": majority_floor,
        "defloor_majority_sensitivity": (raw - majority_floor) / (1 - majority_floor),
        "pair_auc": auc,
        "matched_prior_auc": prior_auc,
        "net_auc": auc - prior_auc,
        "gc_floor_macro_f1": float(floor_evidence["floors"]["bpRNA-TS0"]["gc_floor_macro_f1"]),
        "interpretation": "The per-token metric has limited discriminability; random rotation does not separate from trained readout. Use pair AUC with matched-prior subtraction and the solver benchmark for structural-readout claims.",
        "input_sha256": {name: EXPECTED[name] for name in EXPECTED},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    with (args.out / "numbers.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in result.items():
            if isinstance(value, (int, float)):
                writer.writerow([key, value])
    report = f"""# T-P2.80 floor-corrected readout table

| Metric | Value |
|---|---:|
| Raw per-token paired-position F1 | {raw:.4f} |
| Randinit F1 | {ri:.4f} |
| Random-rotation F1 | {rot:.4f} |
| Empirical floor (mean of randinit and rotation) | {empirical_floor:.4f} |
| De-floor F1 | {result['defloor_f1']:.4f} |
| Paired rate | {paired_rate:.4f} |
| Theoretical majority-class floor | {majority_floor:.4f} |
| De-floor F1 using majority floor | {result['defloor_majority_sensitivity']:.4f} |
| Pair AUC | {auc:.4f} |
| Matched prior AUC | {prior_auc:.4f} |
| Net AUC | {result['net_auc']:+.4f} |

The raw per-token F1 is slightly below the theoretical majority-class floor and only about 0.032 above the empirical floor. Random rotation does not separate from the trained readout. This protocol is therefore reported as a high-floor, low-discriminability caliber; it is not the solver benchmark baseline.
"""
    (args.out / "report.md").write_text(report)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
