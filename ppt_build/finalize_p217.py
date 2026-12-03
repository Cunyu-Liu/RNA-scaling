#!/usr/bin/env python3
"""Finalize P2.17 structure/random remeasurement: fig8 + sec46 paragraph + csv + assert.
Run when 补证_P2_20261125/results/P2_17_struct_random_remeasure/struct_random_remeasure.json exists."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_17_struct_random_remeasure/struct_random_remeasure.json"
d = json.loads(SRC.read_text())
arms, deltas = d["per_arm"], d["budget_deltas"]
scales = ["30M", "100M", "300M", "650M"]

subprocess.run([sys.executable, str(ROOT / "figs_v6/fig8_struct_random_delta.py")], check=True)

def fmt(ch):
    return " / ".join(f"{deltas[s][f'{ch}_delta_pp_mean']:+.2f} ± {deltas[s][f'{ch}_delta_pp_sd']:.2f}" for s in scales)

para = (
    "\n**Repeated measurement of the structure and random channels (P2.17).** "
    "The structure/random budget contrasts were remeasured with five probe seeds {17,29,43,61,79} per arm "
    "(structure: fixed-layer paired-F1; random: mean-pool best-layer family macro-F1), paired 5.9B − 2B at matched seed. "
    f"Structure-channel budget effects are {fmt('struct')} pp at 30M/100M/300M/650M (mean ± sample SD); "
    f"random-channel effects are {fmt('random')} pp. "
    "These probe-seed repeats bound measurement noise on the single-seed budget headlines; they are not training-seed replicates. "
    "Figure 8 shows both channels as error bands.\n\n"
    "![Figure 8](../figs_v6/fig8_struct_random_delta.png)\n"
)
sec = ROOT / "论文重写_P1_20261125/sections/sec46_q6.md"
t = sec.read_text()
anchor = "**Rfam enrichment supplies an orthogonal but deliberately bounded test.**"
if anchor in t and "P2.17" not in t:
    sec.write_text(t.replace(anchor, para + "\n" + anchor))
    print("SEC46_UPDATED")
else:
    print("SEC46_ANCHOR_MISSING_OR_ALREADY_PRESENT")

csv = ROOT / "论文重写_P1_20261125/sections/sec46_q6_numbers.csv"
rows = []
for s in scales:
    for ch in ("struct", "random"):
        m = deltas[s][f"{ch}_delta_pp_mean"]; sd = deltas[s][f"{ch}_delta_pp_sd"]
        rows.append(f"P2.17 {s} {ch} budget delta mean,{m:+.2f} pp,补证_P2_20261125/results/P2_17_struct_random_remeasure/struct_random_remeasure.json:budget_deltas.{s}.{ch}_delta_pp_mean,paired 5.9B-2B; 5 probe seeds")
        rows.append(f"P2.17 {s} {ch} budget delta SD,{sd:.2f} pp,补证_P2_20261125/results/P2_17_struct_random_remeasure/struct_random_remeasure.json:budget_deltas.{s}.{ch}_delta_pp_sd,sample SD ddof1 across 5 probe seeds")
with open(csv, "a") as f:
    f.write("\n".join(rows) + "\n")
print("CSV_REGISTERED", len(rows))

subprocess.run([sys.executable, str(ROOT / "补证_P2_20261125/staging/reassemble_draft.py")], check=True, capture_output=True)
r = subprocess.run([sys.executable, str(ROOT / "发布_P4_20261126/assert_numbers.py")], capture_output=True, text=True)
print(r.stdout[-400:])
print("FINALIZE_P217_DONE")