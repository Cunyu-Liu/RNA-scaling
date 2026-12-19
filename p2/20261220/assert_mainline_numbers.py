#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
AUDIT = ROOT / "p2/20261220/results_protocol_audit"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    text = (PAPER / "NMI_MainText_主线重构_20261220.md").read_text()
    supplement = (PAPER / "SUPPLEMENT_主线重构_20261220.md").read_text()
    overlap = json.loads((AUDIT / "sequence_overlap_audit.json").read_text())
    ci = json.loads((AUDIT / "giga_paired_ci.json").read_text())
    calib = json.loads((AUDIT / "calibration_sensitivity/calibration_sensitivity_summary.json").read_text())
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

    print(json.dumps({
        "abstract_words": len(abstract.split()),
        "manuscript_words": len(text.split()),
        "sequence_overlap": "PASS",
        "giga_paired_ci": "PASS",
        "calibration_sensitivity": "PASS",
        "bpfold_citation": "PASS",
        "em_dash": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
