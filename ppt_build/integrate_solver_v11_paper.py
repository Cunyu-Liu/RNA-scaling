# -*- coding: utf-8 -*-
"""Fail-closed P2.36 v11 paper integration: append v11 paragraph to sec45 + Figure 4f.

Only runs when independent verification passes AND prereg pass=true (negative results go to
supplement S5 via integrate_enhancements.py, not the main text). Reads local results,
appends registry rows (project: prefix), reassembles DRAFT, runs assert_numbers; rolls back
sec45 + csv if the numeric gate regresses beyond the two pre-existing exemptions.
Does NOT touch the PPT (finalize_solver_v11.py handles that).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_36_solver_v11"
SEC = ROOT / "论文重写_P1_20261125/sections/sec45_q5.md"
CSV = ROOT / "论文重写_P1_20261125/sections/sec45_q5_numbers.csv"
REASSEMBLE = ROOT / "补证_P2_20261125/staging/reassemble_draft.py"
ASSERT = ROOT / "发布_P4_20261126/assert_numbers.py"
ANCHOR = "\n![Figure 4](../figs_v6/fig4_q5_readout_chain.png)"
MECH = {
    "R2K10": "self-consistent iteration: retraining the decision head on the candidate pool its own frozen round-1 student generates (training distribution = its own inference distribution)",
    "R1K20": "candidate-pool expansion under the pool-aware objective: training and inferring on the teacher's top-20 pool converts the recall headroom (eligible recall 0.893 at K=10 to 0.944 at K=20) into pair-F1",
    "R2K20": "the combination of self-consistent iteration and K=20 expansion: retraining on the student's own top-20 pool with self-consistent deployment",
}


def die(m, c=3):
    print(m)
    raise SystemExit(c)


for n in ("summary.json", "p2_36_report.json", "provenance.json", "freeze_manifest.json"):
    if not (RES / n).exists():
        die(f"P2_36_NOT_READY {n}", 2)
summary = json.loads((RES / "summary.json").read_text())
report = json.loads((RES / "p2_36_report.json").read_text())
if summary.get("smoke") is not False or report.get("verification_pass") is not True or summary.get("pass") is not True:
    die("P2_36_PASS_FALSE (negative result belongs in supplement S5, not main text)", 2)
if report.get("n_fail") != 0:
    die("P2_36_VERIFICATION_FAILED")
cand = summary["candidate_arm"]
if cand not in MECH:
    die(f"P2_36_BAD_CANDIDATE {cand}")
agg = summary["aggregate_test150"]
paired = summary["paired_bootstrap_test150"]
C, B = agg[cand], agg["R1K10"]
v8 = summary["v8_reference"]["f1"]
dc, ds, dk = paired["delta_cand"], paired["delta_self10"], paired["delta_K20"]
wins = summary["seed_wins_cand_over_R1K10"]
nchk = report["n_checks"]

para = (
    "\n**Pool self-consistency and candidate-pool expansion (v11).** P2.36 extends the causal lever beyond v10 "
    "with a preregistered 2×2 factorial (rounds {1, 2} × K {10, 20}, three seeds), fixing avg4 representations, "
    "the seed-17 split, the pool-BCE objective, seeds, and validation-only extended-grid calibration. R1K10 "
    "reproduces v10 exactly (teacher top-10 pool throughout; per-seed test F1 within 0.001 of the P2.32 registry). "
    "Round-2 arms regenerate the training pool with the frozen round-1 student and deploy on the final student's "
    "own pool, testing whether the residual teacher-student pool mismatch and the K=10 recall truncation bound "
    f"the remaining loss. The candidate arm, selected by mean validation F1 before any test evaluation, is {cand}: "
    f"test150 pair-F1 {C['f1']['mean']:.4f} ± {C['f1']['sd']:.4f} (precision {C['precision']['mean']:.4f}, "
    f"recall {C['recall']['mean']:.4f}), versus v10 {B['f1']['mean']:.4f} and v8 {v8:.4f}. The claim endpoint "
    f"Δ_cand = {dc['mean_delta']:+.4f} (CI [{dc['ci95'][0]:+.4f}, {dc['ci95'][1]:+.4f}], lower bound > 0) with "
    f"{wins}/3 seeds favouring the candidate; the self-consistency contrast at K=10 is Δ_self10 = {ds['mean_delta']:+.4f} "
    f"(CI [{ds['ci95'][0]:+.4f}, {ds['ci95'][1]:+.4f}]) and the K-expansion contrast Δ_K20 = {dk['mean_delta']:+.4f} "
    f"(CI [{dk['ci95'][0]:+.4f}, {dk['ci95'][1]:+.4f}]). All six preregistered gates pass ({nchk} independent "
    f"frozen-artifact integrity checks, zero failures). The mechanism is {MECH[cand]} — extending the P2.25 "
    "decision-layer bottleneck and the P2.32 training-distribution-matching lever: v10's residual mismatch between "
    "the teacher-generated pool and the stronger student's own inference pool is a further readout-end training "
    "mismatch that can be iteratively cleaned. We accordingly propose v11 as the protocol-internal state of the art "
    "(Figure 4f), superseding v10. The claim remains a frozen-family, test150-protocol solver comparison, not "
    "general structure-prediction state of the art; round-1 arms deploy on the teacher pool and round-2 arms on "
    "their own pool, so the primary contrasts are deployment-pipeline comparisons, with pool-source effects "
    "separated by the secondary descriptive evaluations.\n"
)
fig = "\n![Figure 4f](../figs_v6/fig4d_solver_v11.png)\n"

text = SEC.read_text()
if ANCHOR not in text:
    die("P2_36_SEC45_ANCHOR_NOT_FOUND")
if "Figure 4f" in text:
    die("P2_36_ALREADY_INTEGRATED")
csv_orig = CSV.read_text()
sec_backup = SEC.with_suffix(".md.bak_v11")
csv_backup = CSV.with_suffix(".csv.bak_v11")
shutil.copy2(SEC, sec_backup)
shutil.copy2(CSV, csv_backup)

SRC = "project:补证_P2_20261125/results/P2_36_solver_v11/summary.json"
rows = [
    f"P2.36 candidate arm {cand} test150 F1 mean,{C['f1']['mean']:.4f},{SRC}:aggregate_test150.{cand}.f1.mean,3 seeds; freeze-before-test; deployment-pool protocol",
    f"P2.36 candidate arm {cand} test150 F1 SD,{C['f1']['sd']:.4f},{SRC}:aggregate_test150.{cand}.f1.sd,sample SD ddof=1 over three seed means",
    f"P2.36 candidate precision,{C['precision']['mean']:.4f},{SRC}:aggregate_test150.{cand}.precision.mean,3 seeds",
    f"P2.36 candidate recall,{C['recall']['mean']:.4f},{SRC}:aggregate_test150.{cand}.recall.mean,3 seeds",
    f"P2.36 R1K10 v10 reproduction F1,{B['f1']['mean']:.4f},{SRC}:aggregate_test150.R1K10.f1.mean,teacher top-10 pool throughout; reproduces P2.32 P",
    f"P2.36 delta_cand,{dc['mean_delta']:+.4f},{SRC}:paired_bootstrap_test150.delta_cand.mean_delta,candidate minus R1K10; paired sequence-bootstrap",
    f"P2.36 delta_cand CI lower,{dc['ci95'][0]:+.4f},{SRC}:paired_bootstrap_test150.delta_cand.ci95[0],lower bound > 0",
    f"P2.36 delta_cand CI upper,{dc['ci95'][1]:+.4f},{SRC}:paired_bootstrap_test150.delta_cand.ci95[1],sequence-bootstrap 95% CI upper",
    f"P2.36 delta_self10,{ds['mean_delta']:+.4f},{SRC}:paired_bootstrap_test150.delta_self10.mean_delta,R2K10 minus R1K10",
    f"P2.36 delta_K20,{dk['mean_delta']:+.4f},{SRC}:paired_bootstrap_test150.delta_K20.mean_delta,R1K20 minus R1K10",
    f"P2.36 seed wins candidate over v10,{wins},{SRC}:seed_wins_cand_over_R1K10,per-seed test F1 comparison",
    f"P2.36 independent integrity checks,{nchk},project:补证_P2_20261125/results/P2_36_solver_v11/p2_36_report.json:n_checks,frozen-artifact-only verifier; zero failures",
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
    print("V11_PAPER_INTEGRATED", json.dumps(stats))
except Exception as e:
    shutil.copy2(sec_backup, SEC)
    shutil.copy2(csv_backup, CSV)
    subprocess.run([sys.executable, str(REASSEMBLE)], check=False, capture_output=True, text=True)
    die(f"V11_PAPER_ROLLBACK {e}")
finally:
    sec_backup.unlink(missing_ok=True)
    csv_backup.unlink(missing_ok=True)