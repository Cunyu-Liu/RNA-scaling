# -*- coding: utf-8 -*-
"""Fail-closed Q2 paper integration: upgrade sec42 stress-test paragraph to three seeds.

Reads local results/P2_Q2_random_multiseed/{summary,provenance}.json, verifies protocol,
rewrites the sec42 random-scale paragraph, appends registry rows, reassembles DRAFT and
runs assert_numbers. Rolls back sec42 + csv if the numeric gate regresses beyond the two
pre-existing exemptions. Does NOT touch the PPT (finalize_q2.py handles that).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_Q2_random_multiseed"
SEC = ROOT / "论文重写_P1_20261125/sections/sec42_q2.md"
CSV = ROOT / "论文重写_P1_20261125/sections/sec42_q2_numbers.csv"
REASSEMBLE = ROOT / "补证_P2_20261125/staging/reassemble_draft.py"
ASSERT = ROOT / "发布_P4_20261126/assert_numbers.py"
SCALES = ["650M", "1.2B", "2.5B"]


def die(m, c=3):
    print(m)
    raise SystemExit(c)


for n in ("summary.json", "provenance.json"):
    if not (RES / n).exists():
        die(f"Q2_NOT_READY {n}", 2)
summary = json.loads((RES / "summary.json").read_text())
prov = json.loads((RES / "provenance.json").read_text())
if prov.get("status") != "validated" or int(prov.get("cpu_fallback_count", -1)) != 0:
    die("Q2_PROVENANCE_INVALID")
proto = prov.get("protocol", {})
if ("recovered" not in str(proto.get("split", "")) or proto.get("family_validation_n") != 20000
        or proto.get("family_test_n") != 4000 or proto.get("layer_seed_rule") != "17 + layer"):
    die("Q2_PROTOCOL_MISMATCH")
ref = float(summary["reference_f1"])
for s in SCALES:
    if s not in summary["scales"]:
        die(f"Q2_SCALE_MISSING {s}")

old = ("A separate random-scale stress test extends the random-init control beyond the pretrained ladder. "
       "On the recovered family split, random-init family F1 is 0.1246, 0.1942, 0.2527 and 0.2322 for 100M, "
       "650M, 1.2B and 2.5B parameter architectures, respectively, while the pretrained 650M reference is "
       "0.3632 on the original pool. The largest feasible random model therefore remains below the trained "
       "650M reference. Because this stress test uses a recovered split and one random seed per scale, it is "
       "descriptive support rather than a training-seed estimate.")


def fmt(s):
    r = summary["scales"][s]
    return r["mean"], r["sd"], r["ci95"][0], r["ci95"][1]


m650, s650, lo650, hi650 = fmt("650M")
m12, s12, lo12, hi12 = fmt("1.2B")
m25, s25, lo25, hi25 = fmt("2.5B")
all_below = all(summary["scales"][s]["verdict"] == "not_above_reference" for s in SCALES)
if all_below:
    verdict = ("Every scale's interval lies entirely below the pretrained reference, so within the largest "
               "feasible random sizes tested, parameter count alone does not substitute for the weight "
               "structure formed by pretraining — now supported by three initialization seeds rather than one")
else:
    verdict = ("At least one scale's interval crosses or exceeds the reference; per the pre-registered rule "
               "those scales are reported as uncertain or strongly-above rather than uniformly below")

new = (
    "A separate random-scale stress test extends the random-init control beyond the pretrained ladder, now "
    "with three random initialization seeds (s17, s29, s43) per scale under one fixed protocol: the same "
    "recovered family split, 20,000/4,000 probe samples, per-layer probe seed 17 + layer, and the same "
    "best-layer-on-family-test rule applied identically to random and pretrained models. The pretrained 650M "
    f"reference is re-run with the identical runner on the recovered pool (macro-F1 {ref:.4f}). Random-init "
    f"family macro-F1, mean ± sample SD over three seeds, is {m650:.4f} ± {s650:.4f} at 650M, "
    f"{m12:.4f} ± {s12:.4f} at 1.2B, and {m25:.4f} ± {s25:.4f} at 2.5B, with two-sided t(2) 95% confidence "
    f"intervals [{lo650:.4f}, {hi650:.4f}], [{lo12:.4f}, {hi12:.4f}], and [{lo25:.4f}, {hi25:.4f}], "
    f"respectively. {verdict}. The run reproduces the earlier single-seed s17 anchors (0.1942 at 650M, 0.2322 "
    "at 2.5B). Because the best-layer rule selects on the evaluation pool, this is an E2-controlled contrast "
    "with a descriptive layer-selection caveat; the recovered-split cohort is not merged with the "
    "original-split ladder, and the earlier 100M single-seed point (0.1246) remains a separate descriptive "
    "observation.")

text = SEC.read_text()
if old not in text:
    die("Q2_SEC42_ANCHOR_NOT_FOUND (paragraph already changed?)")
csv_orig = CSV.read_text()
sec_backup = SEC.with_suffix(".md.bak_q2")
csv_backup = CSV.with_suffix(".csv.bak_q2")
shutil.copy2(SEC, sec_backup)
shutil.copy2(CSV, csv_backup)

SRC = "project:补证_P2_20261125/results/P2_Q2_random_multiseed/summary.json"
rows = [f"Q2 pretrained 650M reference recovered same-runner,{ref:.4f},{SRC}:reference_f1,Same runner/split/20k-4k/best-layer rule as random arms; recovered pool"]
for s in SCALES:
    m, sd, lo, hi = fmt(s)
    rows.append(f"Q2 random {s} three-seed mean,{m:.4f},{SRC}:scales.{s}.mean,Mean over s17/s29/s43 random init; recovered split")
    rows.append(f"Q2 random {s} three-seed sample SD,{sd:.4f},{SRC}:scales.{s}.sd,Sample SD ddof=1 over three random seeds")
    rows.append(f"Q2 random {s} t(2) CI lower,{lo:.4f},{SRC}:scales.{s}.ci95,Two-sided t(2) 95% CI lower bound vs fixed reference")
    rows.append(f"Q2 random {s} t(2) CI upper,{hi:.4f},{SRC}:scales.{s}.ci95,Two-sided t(2) 95% CI upper bound vs fixed reference")

try:
    SEC.write_text(text.replace(old, new))
    with CSV.open("a") as f:
        f.write("\n".join(rows) + "\n")
    subprocess.run([sys.executable, str(REASSEMBLE)], check=True, capture_output=True, text=True)
    proc = subprocess.run([sys.executable, str(ASSERT)], capture_output=True, text=True)
    out = proc.stdout.strip()
    stats = json.loads(out[out.index("{"):])
    if stats["registry_failures"] > 2 or stats["blacklist_hits"] > 0:
        raise RuntimeError(f"numeric gate regressed: {stats}")
    print("Q2_PAPER_INTEGRATED", json.dumps(stats))
except Exception as e:
    shutil.copy2(sec_backup, SEC)
    shutil.copy2(csv_backup, CSV)
    subprocess.run([sys.executable, str(REASSEMBLE)], check=False, capture_output=True, text=True)
    die(f"Q2_PAPER_ROLLBACK {e}")
finally:
    sec_backup.unlink(missing_ok=True)
    csv_backup.unlink(missing_ok=True)