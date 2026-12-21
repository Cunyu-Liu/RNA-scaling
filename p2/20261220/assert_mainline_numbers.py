#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
AUDIT = ROOT / "p2/20261220/results_protocol_audit"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-pending", action="store_true")
    args = ap.parse_args()
    text = (PAPER / "NMI_MainText_主线重构_20261220.md").read_text()
    supplement = (PAPER / "SUPPLEMENT_主线重构_20261220.md").read_text()
    overlap = json.loads((AUDIT / "sequence_overlap_audit.json").read_text())
    ci = json.loads((AUDIT / "giga_paired_ci.json").read_text())
    calib = json.loads((AUDIT / "calibration_sensitivity/calibration_sensitivity_summary.json").read_text())
    boundary = json.loads((AUDIT / "dedicated_boundary.json").read_text())
    abstract = text.split("## Abstract\n\n", 1)[1].split("\n\n## Introduction", 1)[0]

    require(len(abstract.split()) <= 200, "abstract exceeds 200 words")
    require("\u2014" not in text, "em-dash found in manuscript")
    require("Bibliographic details to be verified" not in text, "BPfold placeholder remains")
    require("10.1038/s41467-025-60048-1" in text, "BPfold DOI missing")
    require("zero ID, exact-sequence or reverse-complement overlap" in text, "zero-overlap statement missing")
    require("[+0.0470, +0.0757]" in text and "[+0.0200, +0.0420]" in text, "paired CI statements missing")
    require("[+0.0470, +0.0757]" in supplement and "[+0.0200, +0.0420]" in supplement, "supplement CI statements missing")
    require("0.8022 ± 0.0152" in text and "0.8114 ± 0.0090" in text, "calibration values missing")
    require("+0.0092 ± 0.0075" in text, "calibration paired effect missing")

    require(overlap["pass"] is True, "sequence-overlap audit failed")
    require(overlap["id_overlap"] == 0, "ID overlap is nonzero")
    require(overlap["exact_sequence_overlap"] == 0, "exact sequence overlap is nonzero")
    require(overlap["reverse_complement_overlap_test_to_ts0"] == 0, "reverse-complement overlap is nonzero")
    require(overlap["reverse_complement_overlap_ts0_to_test"] == 0, "reverse-complement overlap is nonzero")

    require(ci["pass"] is True, "giga paired-CI macro gate failed")
    require(ci["macro"]["K20+GC_minus_S2"]["wins"] == 8, "S2 win count is not 8")
    require(ci["macro"]["K20+GC_minus_naive"]["wins"] == 8, "naive win count is not 8")
    require(ci["macro"]["K20+GC_minus_S2"]["ci95_dataset_bootstrap"][0] > 0, "S2 macro CI crosses zero")
    require(ci["macro"]["K20+GC_minus_naive"]["ci95_dataset_bootstrap"][0] > 0, "naive macro CI crosses zero")
    require(ci["all_per_dataset_ci_positive"] is False, "expected small-sample naive CIs to cross zero")
    require(calib["pass"] is True, "calibration sensitivity audit failed")
    require(abs(calib["aggregate"]["K20+GC_val25"]["mean"] - 0.8022294974006461) < 1e-12, "calibration val25 mean mismatch")
    require(abs(calib["aggregate"]["K20+GC_full_val"]["mean"] - 0.811423882540808) < 1e-12, "calibration full-val mean mismatch")
    require(abs(calib["paired_full_val_minus_val25_K20"]["mean_of_seed_means"] - 0.009194385140161925) < 1e-12, "calibration delta mismatch")

    require(len(boundary["per_dataset"]) == 8, "dedicated boundary must cover eight datasets")
    require(boundary["wins"] == {"giga_over_rnafold": 3, "giga_over_bpfold": 0, "total": 8}, "dedicated boundary win counts mismatch")
    require(abs(boundary["macro_mean"]["giga_k20_gc"] - 0.6549724680838875) < 1e-12, "dedicated boundary giga macro mismatch")
    require(abs(boundary["macro_mean"]["rnafold_mfe"] - 0.7077999759285231) < 1e-12, "dedicated boundary RNAfold macro mismatch")
    require(abs(boundary["macro_mean"]["bpfold"] - 0.7916937298811512) < 1e-12, "dedicated boundary BPfold macro mismatch")
    for row in boundary["per_dataset"]:
        for key in ("giga_k20_gc", "rnafold_mfe", "bpfold"):
            require(f"{row[key]:.4f}" in supplement, f"dedicated boundary value missing from supplement: {row['dataset']} {key}")
    require("0.7917" in text and "0.7078" in text, "dedicated-model macro boundary missing from manuscript")

    joint_path = ROOT / "p2/20261217/results_p8182_joint/analysis.json"
    if not joint_path.exists() and not args.allow_pending:
        raise SystemExit("Q1/Q6 joint analysis missing; final release gate requires completed results")
    q1q6_status = "not_yet_present"
    if joint_path.exists():
        joint = json.loads(joint_path.read_text())
        q1 = joint["q1_recovered_split"]
        q6 = joint["q6_training_seed_budget"]
        scales = {r["scale"] for r in q1["scales"]}
        seeds = {str(r["seed"]) for r in q6["per_seed"]}
        require(scales == {"1M", "10M", "30M", "100M"}, "Q1 scale set mismatch")
        require(seeds == {"17", "29", "43"}, "Q6 training-seed set mismatch")
        slope = q1["endpoints"]["slopes"]["30M->100M"]
        require(math.isfinite(float(slope["delta"])), "Q1 slope is non-finite")
        require(float(slope["ci95_t2"][0]) <= float(slope["ci95_t2"][1]), "Q1 slope CI is not ordered")
        require(bool(slope["above_epsilon"]) == bool(float(slope["ci95_t2"][0]) > 0.03), "Q1 slope flag disagrees with CI")
        plateau_deltas = [float(q1["endpoints"]["slopes"][key]["delta"]) for key in ("100M->300M", "300M->650M")]
        plateau_pass = all(v >= 0 for v in plateau_deltas)
        require(bool(q1["plateau_direction_pass"]) == plateau_pass, "Q1 plateau flag disagrees with increments")
        require(bool(q1["unified_curve_pass"]) == bool(slope["above_epsilon"] and plateau_pass), "Q1 unified-curve flag disagrees with slope and plateau gates")
        fixed = q1.get("fixed_layer_sensitivity")
        if fixed:
            fixed_slope = fixed["paired_30M_to_100M"]
            require(math.isfinite(float(fixed_slope["delta"])), "Q1 fixed-layer slope is non-finite")
            require(float(fixed_slope["ci95_t2"][0]) <= float(fixed_slope["ci95_t2"][1]), "Q1 fixed-layer CI is not ordered")
            require(bool(fixed_slope["above_epsilon"]) == bool(float(fixed_slope["ci95_t2"][0]) > 0.03), "Q1 fixed-layer flag disagrees with CI")
            require(f"{fixed_slope['delta']:.4f}" in text and f"{fixed_slope['delta']:.4f}" in supplement, "Q1 fixed-layer slope missing from manuscript")
        require(all(math.isfinite(float(r["locked_mean"])) and math.isfinite(float(r["locked_sd"])) for r in q6["per_seed"]), "Q6 effect is non-finite")
        q6_values = [float(r["locked_mean"]) for r in q6["per_seed"]]
        q6_recomputed = all(v < 0 for v in q6_values) or (float(q6["mean"]) > 0 and float(q6["mean_ci95_t2"][0]) > 0)
        require(bool(q6["causal_gate_pass"]) == q6_recomputed, "Q6 causal-gate flag disagrees with recomputed decision")
        require(f"{q6['mean']:+.4f}" in text and f"{q6['mean']:+.4f}" in supplement, "Q6 mean missing from manuscript")
        require(f"{slope['delta']:.4f}" in text and f"{slope['delta']:.4f}" in supplement, "Q1 slope missing from manuscript")
        require("Ongoing unified-split and 30M training-seed experiments" not in text, "stale Q1/Q6 pending statement remains")
        require("in progress; not used in current claims" not in supplement, "stale supplement pending status remains")
        for stem in ("fig_q1_recovered_split", "fig_q6_training_seed_budget"):
            for ext in ("png", "pdf"):
                require((joint_path.parent / f"{stem}.{ext}").exists(), f"missing joint figure: {stem}.{ext}")
        q1q6_status = "PASS"

    print(json.dumps({
        "abstract_words": len(abstract.split()),
        "manuscript_words": len(text.split()),
        "sequence_overlap": "PASS",
        "giga_paired_ci": "PASS",
        "calibration_sensitivity": "PASS",
        "dedicated_boundary": "PASS",
        "q1_q6_joint": q1q6_status,
        "bpfold_citation": "PASS",
        "em_dash": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
