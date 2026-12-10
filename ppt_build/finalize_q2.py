# -*- coding: utf-8 -*-
"""Fail-closed Q2 random-multiseed finalize: verify frozen products, update PPT slide 18.

Reads local 补证_P2_20261125/results/P2_Q2_random_multiseed/{summary,provenance,arms}.json.
Recomputes per-scale mean/SD/t(2) CI from arms and cross-checks summary. Refuses (nonzero
exit, PPT untouched) on any missing product, schema/protocol mismatch, or stat inconsistency.
Backs up PPT before save and reopens to verify the slide title and a key number.
"""
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_Q2_random_multiseed"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FONT = "Microsoft YaHei"
INK = RGBColor(0x23, 0x2B, 0x38)
SCALES = ["650M", "1.2B", "2.5B"]
SEEDS = ["s17", "s29", "s43"]
T2 = 4.302653  # two-sided t(2) 95%


def die(msg, code=3):
    print(msg)
    raise SystemExit(code)


def sf(r, size, bold=False, color=INK):
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {})
            rPr.append(e)
        e.set("typeface", FONT)


for name in ("summary.json", "provenance.json", "arms.json"):
    if not (RES / name).exists():
        die(f"Q2_NOT_READY {name}", 2)
summary = json.loads((RES / "summary.json").read_text())
prov = json.loads((RES / "provenance.json").read_text())
arms = json.loads((RES / "arms.json").read_text())

if prov.get("status") != "validated":
    die("Q2_PROVENANCE_NOT_VALIDATED")
if int(prov.get("cpu_fallback_count", -1)) != 0:
    die("Q2_CPU_FALLBACK_RECORDED")
proto = prov.get("protocol", {})
if ("recovered" not in str(proto.get("split", ""))
        or proto.get("family_validation_n") != 20000
        or proto.get("family_test_n") != 4000
        or proto.get("layer_seed_rule") != "17 + layer"
        or "max family-test" not in str(proto.get("best_layer_rule", ""))):
    die("Q2_PROTOCOL_MISMATCH")

required = {f"random_{s}_{seed}" for s in SCALES for seed in SEEDS} | {"pretrained_650M_reference"}
if set(arms) != required:
    die("Q2_ARMS_INCOMPLETE")
ref = float(summary["reference_f1"])
if not math.isfinite(ref) or not 0.0 <= ref <= 1.0:
    die("Q2_REFERENCE_INVALID")
if not math.isclose(ref, float(arms["pretrained_650M_reference"]["best"]["f1"]), abs_tol=1e-4):
    die("Q2_REFERENCE_MISMATCH")

for s in SCALES:
    vals = []
    for seed in SEEDS:
        f1 = float(arms[f"random_{s}_{seed}"]["best"]["f1"])
        if not math.isfinite(f1) or not 0.0 <= f1 <= 1.0:
            die(f"Q2_PER_SEED_INVALID {s} {seed}")
        vals.append(f1)
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    half = T2 * sd / math.sqrt(len(vals))
    row = summary["scales"][s]
    if not math.isclose(float(row["mean"]), round(mean, 4), abs_tol=1e-4):
        die(f"Q2_MEAN_MISMATCH {s}")
    if not math.isclose(float(row["sd"]), round(sd, 4), abs_tol=1e-4):
        die(f"Q2_SD_MISMATCH {s}")
    if not math.isclose(float(row["ci95"][0]), round(mean - half, 4), abs_tol=1e-4):
        die(f"Q2_CI_LO_MISMATCH {s}")
    if not math.isclose(float(row["ci95"][1]), round(mean + half, 4), abs_tol=1e-4):
        die(f"Q2_CI_HI_MISMATCH {s}")
    if row["verdict"] not in ("not_above_reference", "uncertain", "strongly_above_reference"):
        die(f"Q2_VERDICT_INVALID {s}")

VERDICT_ZH = {
    "not_above_reference": "未超过参考（CI 上界≤参考）",
    "uncertain": "不确定（点估计超但 CI 跨参考）",
    "strongly_above_reference": "强超过（CI 下界>参考，须撤回强表述）",
}

prs = Presentation(PPT)
target = None
for slide in prs.slides:
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith("硬件可行性：1T"):
            target = sh
            break
    if target is not None:
        break
if target is None:
    die("Q2_SLIDE_NOT_FOUND")

lines = [
    "硬件可行性：1T 参数需 ~2–4TB 显存，远超 2×32GB，不可行；用最大可行随机对照（Q2 严格三种子）。",
    f"协议：同一 recovered split、20,000/4,000 样本、probe seed=17+layer、best-layer on family-test（随机与预训练完全同规则；E2 限制已注明）。预训练 650M 参考用同一 runner 重跑 = {ref:.4f}（恢复池）。",
    "随机初始化三种子（s17/s29/s43）家族 macro-F1，mean±SD（ddof=1）与双侧 t(2) 95% CI：",
]
for s in SCALES:
    row = summary["scales"][s]
    ps = row["per_seed"]
    seed_str = "/".join(f"{ps[k]:.4f}" for k in SEEDS)
    lines.append(
        f"  {s}：{row['mean']:.4f}±{row['sd']:.4f}，CI[{row['ci95'][0]:.4f},{row['ci95'][1]:.4f}]，"
        f"超参考 {row['n_above_reference']}/3 种子（逐种子 {seed_str}）→ {VERDICT_ZH[row['verdict']]}。")
all_not_above = all(summary["scales"][s]["verdict"] == "not_above_reference" for s in SCALES)
if all_not_above:
    lines.append("结论：在已测试最大可行随机规模内，三种子均值 CI 上界均不高于预训练 650M 参考——参数量本身不能替代预训练形成的权重结构（Q2 主文证据，三种子）。")
else:
    lines.append("结论：存在不确定/强超过档，按预注册判据逐档表述（见上），不得一概写为“未超过”。")
lines.append("边界：recovered split 队列，不与原始 split 1M–100M 主曲线混合；best-layer on family-test 为描述性协议（E2）。1T 趋势外推不改变该结论。")

tf = target.text_frame
tf.clear()
for i, t in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.line_spacing = 1.25
    p.space_after = Pt(5)
    r = p.add_run()
    r.text = t
    sf(r, 13, i == 0, INK)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = PPT.with_name(f"{PPT.stem}_before_q2_{stamp}{PPT.suffix}")
shutil.copy2(PPT, backup)
prs.save(PPT)
check = Presentation(str(PPT))
ok = False
for slide in check.slides:
    for sh in slide.shapes:
        if sh.has_text_frame and "严格三种子" in sh.text_frame.text and f"{ref:.4f}" in sh.text_frame.text:
            ok = True
if not ok:
    raise RuntimeError("Q2 saved PPT verification failed")
print("Q2_SLIDE_UPDATED", "reference", ref,
      {s: (summary["scales"][s]["mean"], summary["scales"][s]["verdict"]) for s in SCALES},
      "backup", str(backup))