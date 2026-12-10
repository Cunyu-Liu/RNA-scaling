# -*- coding: utf-8 -*-
"""Fail-closed depth paper integration: add fig3d + recovered-cohort multi-seed depth caption to sec44.

Reads P2.33 depth_profiles.json (validated, P2.18 consistency), inserts a Figure 3d block after
the Figure 3 caption, appends registry rows, reassembles DRAFT and runs assert_numbers. Rolls
back sec44 + csv if the numeric gate regresses beyond the two pre-existing exemptions.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_33_depth_profiles"
SEC = ROOT / "论文重写_P1_20261125/sections/sec44_q4.md"
CSV = ROOT / "论文重写_P1_20261125/sections/sec44_q4_numbers.csv"
REASSEMBLE = ROOT / "补证_P2_20261125/staging/reassemble_draft.py"
ASSERT = ROOT / "发布_P4_20261126/assert_numbers.py"
SCALES = ["300M", "650M"]; SEEDS = ["s17", "s29", "s43"]


def die(m, c=3):
    print(m); raise SystemExit(c)


for n in ("depth_profiles.json", "provenance.json"):
    if not (RES / n).exists():
        die(f"P233_NOT_READY {n}", 2)
d = json.loads((RES / "depth_profiles.json").read_text())
prov = json.loads((RES / "provenance.json").read_text())
if prov.get("status") != "validated" or "summary" not in d:
    die("P233_INVALID")
for k, v in prov.get("p218_consistency", {}).items():
    if not v.get("match"):
        die(f"P218_CONSISTENCY_FAIL {k}")

anchor = "single-seed s17 for 300M/650M, no fabricated error bars)."
text = SEC.read_text()
if anchor not in text:
    die("SEC44_ANCHOR_NOT_FOUND")
if "Figure 3d" in text:
    die("SEC44_ALREADY_HAS_FIG3D")

m3 = d["summary"]["300M"]; m6 = d["summary"]["650M"]
block = (
    "\n\n![Figure 3d: Recovered-split multi-seed readout depth at 300M/650M]"
    "(../figs_v6/fig3d_depth_recovered_multiseed.png)\n\n"
    "**Figure 3d caption.** The recovered-split extension (P2.33) probes every layer of the 300M and "
    "650M terminal checkpoints for three training seeds (s17, s29, s43) under the same 20,000/4,000 "
    "protocol, reproducing the P2.18 best-layer values exactly (fail-closed consistency gate). The "
    "best-layer relative depth is seed-dependent: mean ± sample SD is "
    f"{m3['rel_depth_mean']:.4f} ± {m3['rel_depth_sd']:.4f} at 300M and "
    f"{m6['rel_depth_mean']:.4f} ± {m6['rel_depth_sd']:.4f} at 650M "
    f"(per-seed 300M {m3['rel_depth_per_seed']['s17']:.4f}/{m3['rel_depth_per_seed']['s29']:.4f}/"
    f"{m3['rel_depth_per_seed']['s43']:.4f}; 650M {m6['rel_depth_per_seed']['s17']:.4f}/"
    f"{m6['rel_depth_per_seed']['s29']:.4f}/{m6['rel_depth_per_seed']['s43']:.4f}). "
    "The original-split s17 optima (0.957 at 300M, 0.296 at 650M; hollow points) differ from the "
    "recovered-cohort means, so the best-layer coordinate is a protocol- and seed-dependent readout "
    "location rather than a stable model property — the motivation for the locked-layer reanalysis in "
    "§4.6. This figure is a split-qualified cohort and is not merged with the original-split 1M–100M curve.")

SRC = "project:补证_P2_20261125/results/P2_33_depth_profiles/depth_profiles.json"
rows = []
for s in SCALES:
    sm = d["summary"][s]
    rows.append(f"{s} recovered rel_depth three-seed mean,{sm['rel_depth_mean']:.4f},{SRC}:summary.{s}.rel_depth_mean,Mean over s17/s29/s43 best-layer rel_depth; recovered split; split-qualified")
    rows.append(f"{s} recovered rel_depth three-seed sample SD,{sm['rel_depth_sd']:.4f},{SRC}:summary.{s}.rel_depth_sd,Sample SD ddof=1 over three seeds")
    for seed in SEEDS:
        rows.append(f"{s} recovered {seed} rel_depth,{sm['rel_depth_per_seed'][seed]:.4f},{SRC}:summary.{s}.rel_depth_per_seed.{seed},Per-seed best-layer rel_depth; recovered split")

sec_b = SEC.with_suffix(".md.bak_depth"); csv_b = CSV.with_suffix(".csv.bak_depth")
shutil.copy2(SEC, sec_b); shutil.copy2(CSV, csv_b)
try:
    SEC.write_text(text.replace(anchor, anchor + block))
    with CSV.open("a") as f:
        f.write("\n".join(rows) + "\n")
    subprocess.run([sys.executable, str(REASSEMBLE)], check=True, capture_output=True, text=True)
    proc = subprocess.run([sys.executable, str(ASSERT)], capture_output=True, text=True)
    out = proc.stdout.strip()
    stats = json.loads(out[out.index("{"):])
    if stats["registry_failures"] > 2 or stats["blacklist_hits"] > 0:
        raise RuntimeError(f"numeric gate regressed: {stats}")
    print("DEPTH_PAPER_INTEGRATED", json.dumps(stats))
except Exception as e:
    shutil.copy2(sec_b, SEC); shutil.copy2(csv_b, CSV)
    subprocess.run([sys.executable, str(REASSEMBLE)], check=False, capture_output=True, text=True)
    die(f"DEPTH_PAPER_ROLLBACK {e}")
finally:
    sec_b.unlink(missing_ok=True); csv_b.unlink(missing_ok=True)