#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/RELEASE_MANIFEST_20261220.json"
PATTERNS = (
    "paper/NMI_MainText_主线重构_20261220.md",
    "paper/NMI_MainText_主线重构_20261220.tex",
    "paper/NMI_MainText_主线重构_20261220.pdf",
    "paper/NMI_Preprint_Review_20261220.pdf",
    "paper/NMI_Preprint_FullPackage_20261220.pdf",
    "paper/SUPPLEMENT_主线重构_20261220.md",
    "paper/SUPPLEMENT_主线重构_20261220.pdf",
    "paper/ARXIV_SUBMISSION_METADATA_20261220.md",
    "paper/PREPRINT_CHECKLIST_20261220.md",
    "paper/规模的两道门_组会汇报_主线重构_20261220.pptx",
    "paper/规模的两道门_组会汇报_主线重构_20261220.pdf",
    "paper/main_figures_20261220/*.png",
    "paper/main_figures_20261220/*.pdf",
    "p2/20261220/*.py",
    "p2/20261220/*.sh",
    "p2/20261220/results_reproduction_gate/reproduction_gate.json",
    "p2/20261220/results_reproduction_gate/reproduction_gate.md",
    "p2/20261220/results_protocol_audit/*.json",
    "p2/20261220/results_protocol_audit/calibration_sensitivity/*.json",
    "p2/20261217/prereg/T_P2_81_q6_trainseed_locked.md",
    "p2/20261217/prereg/T_P2_82_recovered_lowscale.md",
    "p2/20261217/run_p2_81_82_after_p80.sh",
    "p2/20261217/p2_82_probe.py",
    "p2/20261217/q6_layer_lock.py",
    "p2/20261217/q6_layer_lock_pair.py",
    "p2/20261217/p2_81_82_analysis.py",
    "p2/20261217/p2_81_82_update_maintext.py",
    "p2/20261217/results_p8182_joint/*.json",
    "p2/20261217/results_p8182_joint/*.csv",
    "p2/20261217/results_p8182_joint/*.md",
    "p2/20261217/results_p8182_joint/*.png",
    "p2/20261217/results_p8182_joint/*.pdf",
    "p2/20261217/results_p281_q6_trainseed_locked/**/*",
    "p2/20261217/results_p282_recovered_lowscale/**/*",
    "rna_sc/*.py",
    "LICENSE",
    "README.md",
    "REPRODUCE.md",
)
REQUIRED_Q1Q6_FILES = (
    "p2/20261217/results_p8182_joint/analysis.json",
    "p2/20261217/results_p8182_joint/numbers.csv",
    "p2/20261217/results_p8182_joint/report.md",
    "p2/20261217/results_p8182_joint/fig_q1_recovered_split.png",
    "p2/20261217/results_p8182_joint/fig_q1_recovered_split.pdf",
    "p2/20261217/results_p8182_joint/fig_q6_training_seed_budget.png",
    "p2/20261217/results_p8182_joint/fig_q6_training_seed_budget.pdf",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-pending", action="store_true")
    args = ap.parse_args()
    for rel in REQUIRED_Q1Q6_FILES:
        if not (ROOT / rel).is_file() and not args.allow_pending:
            raise SystemExit(f"missing required Q1/Q6 release artifact: {rel}")
    assert_command = [sys.executable, str(ROOT / "p2/20261220/assert_mainline_numbers.py")]
    if args.allow_pending:
        assert_command.append("--allow-pending")
    subprocess.run(assert_command, check=True)
    files = set()
    for pattern in PATTERNS:
        files.update(ROOT.glob(pattern))
    entries = []
    for path in sorted(files):
        if path.is_file():
            entries.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    report = {"release": "RNA-LM transfer mechanism preprint package", "date": datetime.now().strftime("%Y-%m-%d"), "n_files": len(entries), "files": entries}
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"n_files": len(entries), "manifest": str(OUT.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
