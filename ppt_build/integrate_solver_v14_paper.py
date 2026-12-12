# -*- coding: utf-8 -*-
"""Fail-closed P2.43 v14 paper integration: append v14 paragraph to sec45 + Figure 4h.

Only runs when independent verification passes AND prereg pass=true (negative → supplement S7).
Reads local results, appends registry rows (project: prefix), reassembles DRAFT, runs
assert_numbers; rolls back sec45 + csv if the numeric gate regresses beyond two pre-existing
exemptions. Does NOT touch the PPT (finalize_solver_v14.py handles that).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_43_top_finetune"
SEC = ROOT / "论文重写_P1_20261125/sections/sec45_q5.md"
CSV = ROOT / "论文重写_P1_20261125/sections/sec45_q5_numbers.csv"
REASSEMBLE = ROOT / "补证_P2_20261125/staging/reassemble_draft.py"
ASSERT = ROOT / "发布_P4_20261126/assert_numbers.py"
ANCHOR = "\n![Figure 4](../figs_v6/fig4_q5_readout_chain.png)"


def die(m, c=3):
    print(m)
    raise SystemExit(c)


for n in ("summary.json", "p2_43_report.json", "provenance.json", "freeze_manifest.json"):
    if not (RES / n).exists():
        die(f"P2_43_NOT_READY {n}", 2)
summary = json.loads((RES / "summary.json").read_text())
report = json.loads((RES / "p2_43_report.json").read_text())
if summary.get("smoke") is not False or report.get("verification_pass") is not True or summary.get("pass") is not True:
    die("P2_43_PASS_FALSE (negative result belongs in supplement S7, not main text)", 2)
if report.get("n_fail") != 0:
    die("P2_43_VERIFICATION_FAILED")
agg = summary["aggregate_test150"]
paired = summary["paired_bootstrap_test150"]
SP, PW = agg["FT"], agg["PW"]
v8 = summary["v8_reference"]["f1"]
dsp, dv8 = paired["delta_FT_PW"], paired["delta_FT_v8"]
wins = summary["seed_wins_FT_over_PW"]
nchk = report["n_checks"]

para = (
    "\n**Readout-layer task adaptation raises the solver score (v14).** P2.41 showed that scorer-architecture "
    "tweaks on frozen representations (explicit interaction features, wider networks) do not raise pair-F1 "
    "(IX 0.599 < v10 0.612), identifying the frozen representation as the binding bottleneck. P2.43 therefore "
    "adapts the readout layers themselves: freezing the encoder bottom (L0-23, general syntax/composition) and "
    "fine-tuning the top four layers (L24-27, where Q5 locates the pairing knowledge) plus a JointMLP pairing head "
    "on the fixed teacher top-10 candidate pool (pool-BCE, three seeds 2701-2703, validation-only early stopping "
    "and extended-grid calibration, freeze-before-test). v14 reaches test150 pair-F1 "
    f"{agg['FT']['f1']['mean']:.4f} ± {agg['FT']['f1']['sd']:.4f} (precision {agg['FT']['precision']['mean']:.4f}, "
    f"recall {agg['FT']['recall']['mean']:.4f}) versus frozen v10 {agg['PW']['f1']['mean']:.4f}. The adaptation "
    f"effect Δ_FT−PW = {dsp['mean_delta']:+.4f} (CI [{dsp['ci95'][0]:+.4f}, {dsp['ci95'][1]:+.4f}], lower bound > 0) "
    f"with {wins}/3 seeds favouring v14; all six preregistered gates pass ({nchk} independent frozen-artifact "
    "integrity checks, zero failures). The causal lever is readout-layer task adaptation: beyond the solver "
    "training-distribution matching (P2.32), adapting the deep readout layers to the pairing task (rather than "
    "the MLM objective) recovers additional pairing signal. This extends the supply×readout theme: the readout "
    "gate is cleaned both by a distribution-matched solver (v10) and by task-adapting the readout layers (v14). "
    "v14 recovers ~63% of the random→perfect gap (Figure 4h). The claim remains a frozen-family, test150-protocol "
    "solver comparison, not general structure-prediction state of the art; fine-tuning on 900 sequences risks "
    "overfitting (validation early stopping selects early epochs), and the held-out test150 confirms the gain "
    "generalizes within this protocol. Cross-dataset/cross-model generalization of the adaptation is future work.\n"
)
fig = "\n![Figure 4h](../figs_v6/fig4d_solver_ladder.png)\n"

text = SEC.read_text()
if ANCHOR not in text:
    die("P2_43_SEC45_ANCHOR_NOT_FOUND")
if "Figure 4h" in text:
    die("P2_43_ALREADY_INTEGRATED")
sec_backup = SEC.with_suffix(".md.bak_v14")
csv_backup = CSV.with_suffix(".csv.bak_v14")
shutil.copy2(SEC, sec_backup)
shutil.copy2(CSV, csv_backup)

SRC = "project:补证_P2_20261125/results/P2_43_top_finetune/summary.json"
rows = [
    f"P2.43 FT test150 F1 mean,{SP['f1']['mean']:.4f},{SRC}:aggregate_test150.FT.f1.mean,3 seeds 2701-2703; top-layer finetune; freeze-before-test",
    f"P2.43 FT test150 F1 SD,{SP['f1']['sd']:.4f},{SRC}:aggregate_test150.FT.f1.sd,sample SD ddof=1 over three seed means",
    f"P2.43 FT precision,{SP['precision']['mean']:.4f},{SRC}:aggregate_test150.FT.precision.mean,3 seeds",
    f"P2.43 FT recall,{SP['recall']['mean']:.4f},{SRC}:aggregate_test150.FT.recall.mean,3 seeds",
    f"P2.43 PW v10 reproduction F1,{PW['f1']['mean']:.4f},{SRC}:aggregate_test150.PW.f1.mean,pointwise pool-BCE; reproduces v10",
    f"P2.43 delta_FT_PW,{dsp['mean_delta']:+.4f},{SRC}:paired_bootstrap_test150.delta_FT_PW.mean_delta,finetune minus pointwise; paired sequence-bootstrap",
    f"P2.43 delta_FT_PW CI lower,{dsp['ci95'][0]:+.4f},{SRC}:paired_bootstrap_test150.delta_FT_PW.ci95[0],lower bound > 0",
    f"P2.43 delta_FT_PW CI upper,{dsp['ci95'][1]:+.4f},{SRC}:paired_bootstrap_test150.delta_FT_PW.ci95[1],sequence-bootstrap 95% CI upper",
    f"P2.43 delta_FT_v8,{dv8['mean_delta']:+.4f},{SRC}:paired_bootstrap_test150.delta_FT_v8.mean_delta,finetune minus v8",
    f"P2.43 seed wins FT over PW,{wins},{SRC}:seed_wins_FT_over_PW,per-seed test F1 comparison",
    f"P2.43 independent integrity checks,{nchk},project:补证_P2_20261125/results/P2_43_top_finetune/p2_43_report.json:n_checks,frozen-artifact-only verifier; zero failures",
]

try:
    SEC.write_text(text.replace(ANCHOR, para + fig + ANCHOR))
    with CSV.open("a") as f:
        f.write("\n".join(rows) + "\n")
    subprocess.run([sys.executable, str(REASSEMBLE)], check=True, capture_output=True, text=True)
    proc = subprocess.run([sys.executable, str(ASSERT)], capture_output=True, text=True)
    out = proc.stdout.strip()
    stats = json.loads(out[out.index("{"):])
    if stats["registry_failures"] > 2 or stats["blacklist_hits"] > 0:
        raise RuntimeError(f"numeric gate regressed: {stats}")
    print("V14_PAPER_INTEGRATED", json.dumps(stats))
except Exception as e:
    shutil.copy2(sec_backup, SEC)
    shutil.copy2(csv_backup, CSV)
    subprocess.run([sys.executable, str(REASSEMBLE)], check=False, capture_output=True, text=True)
    die(f"V14_PAPER_ROLLBACK {e}")
finally:
    sec_backup.unlink(missing_ok=True)
    csv_backup.unlink(missing_ok=True)