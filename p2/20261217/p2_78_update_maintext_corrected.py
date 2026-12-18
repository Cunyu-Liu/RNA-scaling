from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPO = ROOT / "backup_mirror/code_git_p228_sync"
TEXT = ROOT / "论文/NMI_MainText_20261211.md"
REPO_TEXT = REPO / "paper/NMI_MainText_20261211.md"
GIGA = REPO / "p2/20261217/results_p278_probe_solver/giga_summary.json"
ANALYSIS = REPO / "p2/20261217/results_p278_probe_solver/analysis/analysis.json"


def main() -> None:
    giga = json.loads(GIGA.read_text())["datasets"]
    analysis = json.loads(ANALYSIS.read_text())
    datasets = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
    means = {
        "baseline": sum(giga[d]["baseline_frozen"]["S2_bilinear_DP"]["solver_mean"] for d in datasets) / 8,
        "S2": sum(giga[d]["K20+GC"]["S2_bilinear_DP"]["probe_mean"] for d in datasets) / 8,
        "naive": sum(giga[d]["K20+GC"]["naive_pair_MLP"]["probe_mean"] for d in datasets) / 8,
        "K10": sum(giga[d]["K10+GC"]["S2_bilinear_DP"]["solver_mean"] for d in datasets) / 8,
        "K20": sum(giga[d]["K20+GC"]["S2_bilinear_DP"]["solver_mean"] for d in datasets) / 8,
        "MEA": sum(giga[d]["K20+GC+MEA"]["S2_bilinear_DP"]["solver_mean"] for d in datasets) / 8,
    }
    expected = {"baseline": 0.6070881152874124, "S2": 0.5928355135672255, "naive": 0.6234506027526375,
                "K10": 0.6435909950455498, "K20": 0.6549724680838876, "MEA": 0.6123810661988406}
    for key in means:
        if abs(means[key] - expected[key]) > 1e-12:
            raise RuntimeError(f"macro assertion failed: {key}")
    if not analysis["pass"]["giga_secondary_K20_all"] or analysis["pass"]["giga_primary_all"]:
        raise RuntimeError("unexpected T-P2.78 pass state")
    text = TEXT.read_text()
    old_results = "NucleicBERT +0.0691 [0.0548,0.0847])."
    new_results = ("NucleicBERT +0.0691 [0.0548,0.0847]). Under representation-matched zero-shot evaluation across eight datasets, "
                   "giga baseline, S2, naive pair-MLP and K20+GC score 0.6071, 0.5928, 0.6235 and 0.6550, respectively. "
                   "K20+GC exceeds S2 and naive pair-MLP on 8/8 datasets (macro Δ +0.0621 and +0.0315), whereas K20+GC+MEA scores 0.6124 and is not used as the primary solver. "
                   "These values supersede the earlier 0.3713→0.5895 report, which used mismatched target-representation layers.")
    if text.count(old_results) != 1:
        raise RuntimeError("results insertion point mismatch")
    text = text.replace(old_results, new_results, 1)
    old_discussion = "Cross-model v15 gains are consistent across four models, while cross-sequence zero-shot evidence is reported separately with representation and calibration caveats."
    new_discussion = ("Cross-model v15 gains are consistent across four models. Representation-matched cross-sequence evidence supports K20+GC over ordinary probes on eight datasets; "
                      "the MEA arm underperforms and is retained as a negative result rather than the headline solver.")
    if text.count(old_discussion) != 1:
        raise RuntimeError("discussion replacement point mismatch")
    text = text.replace(old_discussion, new_discussion, 1)
    backup = TEXT.with_name(f"{TEXT.stem}_before_giga_corrected_{time.strftime('%Y%m%d_%H%M%S')}.md")
    shutil.copy2(TEXT, backup)
    TEXT.write_text(text); shutil.copy2(TEXT, REPO_TEXT)
    print("NMI_GIGA_CORRECTED_OK", backup, means)


if __name__ == "__main__":
    main()
