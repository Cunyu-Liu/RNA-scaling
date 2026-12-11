# -*- coding: utf-8 -*-
"""Fail-closed P2.39 v12 paper integration: append v12 paragraph to sec45 + Figure 4g.

Only runs when independent verification passes AND prereg pass=true (negative → supplement S7).
Reads local results, appends registry rows (project: prefix), reassembles DRAFT, runs
assert_numbers; rolls back sec45 + csv if the numeric gate regresses beyond two pre-existing
exemptions. Does NOT touch the PPT (finalize_solver_v12.py handles that).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_39_structured_dp"
SEC = ROOT / "论文重写_P1_20261125/sections/sec45_q5.md"
CSV = ROOT / "论文重写_P1_20261125/sections/sec45_q5_numbers.csv"
REASSEMBLE = ROOT / "补证_P2_20261125/staging/reassemble_draft.py"
ASSERT = ROOT / "发布_P4_20261126/assert_numbers.py"
ANCHOR = "\n![Figure 4](../figs_v6/fig4_q5_readout_chain.png)"


def die(m, c=3):
    print(m)
    raise SystemExit(c)


for n in ("summary.json", "p2_39_report.json", "provenance.json", "freeze_manifest.json"):
    if not (RES / n).exists():
        die(f"P2_39_NOT_READY {n}", 2)
summary = json.loads((RES / "summary.json").read_text())
report = json.loads((RES / "p2_39_report.json").read_text())
if summary.get("smoke") is not False or report.get("verification_pass") is not True or summary.get("pass") is not True:
    die("P2_39_PASS_FALSE (negative result belongs in supplement S7, not main text)", 2)
if report.get("n_fail") != 0:
    die("P2_39_VERIFICATION_FAILED")
agg = summary["aggregate_test150"]
paired = summary["paired_bootstrap_test150"]
SP, PW = agg["SP"], agg["PW"]
v8 = summary["v8_reference"]["f1"]
dsp, dv8 = paired["delta_SP_PW"], paired["delta_SP_v8"]
wins = summary["seed_wins_SP_over_PW"]
nchk = report["n_checks"]

para = (
    "\n**Structured DP-aware training (v12).** P2.39 tests whether the residual oracle gap lives in the "
    "*granularity* of the training objective: v10's pointwise pool-BCE optimizes each candidate pair "
    "independently and is blind to the global non-crossing DP constraint applied at inference. With a "
    "preregistered two-arm contrast (three new seeds 2707–2709), fixing avg4 representations, the seed-17 "
    "split, the teacher top-10 pool, seeds, and validation-only extended-grid calibration, we compare "
    "pointwise pool-BCE (PW, reproducing v10) against a structured perceptron (SP) that optimizes the DP "
    "matching outcome directly via cost-augmented inference and a structured hinge subgradient "
    "(κ=1.0, margin=1.0 fixed a priori). SP reaches test150 pair-F1 "
    f"{SP['f1']['mean']:.4f} ± {SP['f1']['sd']:.4f} (precision {SP['precision']['mean']:.4f}, "
    f"recall {SP['recall']['mean']:.4f}) versus PW {PW['f1']['mean']:.4f} and v8 {v8:.4f}. The structure "
    f"effect Δ_SP−PW = {dsp['mean_delta']:+.4f} (CI [{dsp['ci95'][0]:+.4f}, {dsp['ci95'][1]:+.4f}], lower "
    f"bound > 0) with {wins}/3 seeds favouring SP; Δ_SP−v8 = {dv8['mean_delta']:+.4f} "
    f"(CI [{dv8['ci95'][0]:+.4f}, {dv8['ci95'][1]:+.4f}]). All six preregistered gates pass ({nchk} "
    "independent frozen-artifact integrity checks, zero failures). The causal variable is therefore the "
    "structural granularity of the training objective: matching the global DP decision at training time "
    "cleans a pointwise-vs-global-matching mismatch that pool-distribution matching (P2.32) alone does not "
    "address. We accordingly propose v12 = structured DP-aware JointMLP + avg4 ensemble + non-crossing DP "
    "+ decision calibration as the protocol-internal state of the art (Figure 4g), superseding v10. This "
    "extends the supply×readout theme to a fourth mismatch locus — beyond evaluation-end family overlap "
    "(Q3) and solver-training distribution (P2.32), the *structural granularity* of the readout training "
    "objective is itself a gate that can be cleaned. The claim remains a frozen-family, test150-protocol "
    "solver comparison, not general structure-prediction state of the art; κ/margin are fixed a priori and "
    "the structured-perceptron subgradient is an approximation whose sensitivity is future work.\n"
)
fig = "\n![Figure 4g](../figs_v6/fig4d_solver_v12.png)\n"

text = SEC.read_text()
if ANCHOR not in text:
    die("P2_39_SEC45_ANCHOR_NOT_FOUND")
if "Figure 4g" in text:
    die("P2_39_ALREADY_INTEGRATED")
sec_backup = SEC.with_suffix(".md.bak_v12")
csv_backup = CSV.with_suffix(".csv.bak_v12")
shutil.copy2(SEC, sec_backup)
shutil.copy2(CSV, csv_backup)

SRC = "project:补证_P2_20261125/results/P2_39_structured_dp/summary.json"
rows = [
    f"P2.39 SP test150 F1 mean,{SP['f1']['mean']:.4f},{SRC}:aggregate_test150.SP.f1.mean,3 new seeds; structured perceptron; freeze-before-test",
    f"P2.39 SP test150 F1 SD,{SP['f1']['sd']:.4f},{SRC}:aggregate_test150.SP.f1.sd,sample SD ddof=1 over three seed means",
    f"P2.39 SP precision,{SP['precision']['mean']:.4f},{SRC}:aggregate_test150.SP.precision.mean,3 seeds",
    f"P2.39 SP recall,{SP['recall']['mean']:.4f},{SRC}:aggregate_test150.SP.recall.mean,3 seeds",
    f"P2.39 PW v10 reproduction F1,{PW['f1']['mean']:.4f},{SRC}:aggregate_test150.PW.f1.mean,pointwise pool-BCE; reproduces v10",
    f"P2.39 delta_SP_PW,{dsp['mean_delta']:+.4f},{SRC}:paired_bootstrap_test150.delta_SP_PW.mean_delta,structured minus pointwise; paired sequence-bootstrap",
    f"P2.39 delta_SP_PW CI lower,{dsp['ci95'][0]:+.4f},{SRC}:paired_bootstrap_test150.delta_SP_PW.ci95[0],lower bound > 0",
    f"P2.39 delta_SP_PW CI upper,{dsp['ci95'][1]:+.4f},{SRC}:paired_bootstrap_test150.delta_SP_PW.ci95[1],sequence-bootstrap 95% CI upper",
    f"P2.39 delta_SP_v8,{dv8['mean_delta']:+.4f},{SRC}:paired_bootstrap_test150.delta_SP_v8.mean_delta,structured minus v8",
    f"P2.39 seed wins SP over PW,{wins},{SRC}:seed_wins_SP_over_PW,per-seed test F1 comparison",
    f"P2.39 independent integrity checks,{nchk},project:补证_P2_20261125/results/P2_39_structured_dp/p2_39_report.json:n_checks,frozen-artifact-only verifier; zero failures",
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
    print("V12_PAPER_INTEGRATED", json.dumps(stats))
except Exception as e:
    shutil.copy2(sec_backup, SEC)
    shutil.copy2(csv_backup, CSV)
    subprocess.run([sys.executable, str(REASSEMBLE)], check=False, capture_output=True, text=True)
    die(f"V12_PAPER_ROLLBACK {e}")
finally:
    sec_backup.unlink(missing_ok=True)
    csv_backup.unlink(missing_ok=True)