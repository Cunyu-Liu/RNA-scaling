#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "paper/figs_v6"
RESULT_FIG = ROOT / "p2/20261217/results_p8182_joint"
OUT = ROOT / "p2/20261220/results_protocol_audit/figure_manifest.json"
GROUPS = {
    "Figure 1": ["fig1_q1q2_transfer_controls", "fig1d_3seed"],
    "Figure 2": ["fig2_q3_dualworld"],
    "Figure 3": ["fig3_q4", "fig3d_depth_recovered_multiseed", "fig_q4_locked_layer"],
    "Figure 4": ["fig4_q5_readout_chain", "fig4d_solver_ladder", "fig_solver_gap_decomposition"],
    "Figure 5": ["fig5_q6_supply_p237", "fig_giga_solver_heads_corrected", "fig_cov_training_seeds"],
}
if (RESULT_FIG / "fig_q1_recovered_split.png").exists():
    GROUPS["Figure 1"][1] = "fig_q1_recovered_split"
if (RESULT_FIG / "fig_q6_training_seed_budget.png").exists():
    GROUPS["Figure 5"].append("fig_q6_training_seed_budget")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    report = {}
    for figure, stems in GROUPS.items():
        report[figure] = {}
        for stem in stems:
            entry = {}
            for ext in ("png", "pdf"):
                candidates = [
                    FIG / f"{stem}.{ext}",
                    ROOT / "figures" / f"{stem}.{ext}",
                    RESULT_FIG / f"{stem}.{ext}",
                ]
                path = next((p for p in candidates if p.exists()), None)
                if path is None:
                    raise SystemExit(f"missing figure asset: {stem}.{ext}")
                entry[ext] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "bytes": path.stat().st_size}
                if ext == "png":
                    with Image.open(path) as im:
                        entry[ext]["dimensions"] = list(im.size)
            report[figure][stem] = entry
    report["Composed main figures"] = {}
    for idx in range(1, 6):
        stem = f"NMI_Figure_{idx}"
        entry = {}
        for ext in ("png", "pdf"):
            path = ROOT / "paper/main_figures_20261220" / f"{stem}.{ext}"
            if not path.exists():
                raise SystemExit(f"missing composed figure: {path}")
            entry[ext] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "bytes": path.stat().st_size}
            if ext == "png":
                with Image.open(path) as im:
                    entry[ext]["dimensions"] = list(im.size)
        report["Composed main figures"][stem] = entry
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: list(v) for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
