# -*- coding: utf-8 -*-
"""Fail-closed depth-figure finalize: add recovered-cohort multi-seed depth slide (fig3d).

Requires P2.33 depth_profiles.json + provenance.json (validated, P2.18 consistency) and the
generated fig3d PNG. Adds/updates a PPT slide with fig3d + per-scale rel_depth mean±SD text.
Backs up PPT before save and reopens to verify. Refuses (nonzero exit, PPT untouched) on any
missing product or failed gate.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results/P2_33_depth_profiles"
FIG = ROOT / "figs_v6/fig3d_depth_recovered_multiseed.png"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38)
SCALES = ["300M", "650M"]; SEEDS = ["s17", "s29", "s43"]
TITLE = "补充 · 高尺度读出深度多种子（recovered）"


def die(m, c=3):
    print(m); raise SystemExit(c)


def sf(r, size, bold=False, color=INK):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {}); rPr.append(e)
        e.set("typeface", FONT)


if not FIG.exists():
    die("FIG3D_NOT_READY", 2)
for n in ("depth_profiles.json", "provenance.json"):
    if not (RES / n).exists():
        die(f"P233_NOT_READY {n}", 2)
d = json.loads((RES / "depth_profiles.json").read_text())
prov = json.loads((RES / "provenance.json").read_text())
if prov.get("status") != "validated":
    die("PROVENANCE_NOT_VALIDATED")
need = {f"{s}_{seed}" for s in SCALES for seed in SEEDS}
if set(prov.get("p218_consistency", {})) != need:
    die("P233_RUNS_INCOMPLETE")
for k, v in prov["p218_consistency"].items():
    if not v.get("match"):
        die(f"P218_CONSISTENCY_FAIL {k}")
if "summary" not in d:
    die("P233_SUMMARY_MISSING")

prs = Presentation(PPT)
existing = None
for s in prs.slides:
    if any(sh.has_text_frame and sh.text_frame.text.strip().startswith(TITLE) for sh in s.shapes):
        existing = s; break
if existing is not None:
    for sh in list(existing.shapes):
        if sh.shape_type == 13:
            sh._element.getparent().remove(sh._element)
        elif sh.has_text_frame and sh.text_frame.text.strip().startswith("300M/650M 读出深度"):
            sh._element.getparent().remove(sh._element)
    ns = existing
else:
    ns = prs.slides.add_slide(prs.slide_layouts[6])
    tb = ns.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.5))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = TITLE; sf(r, 24, True, NAVY)
ns.shapes.add_picture(str(FIG), Inches(0.5), Inches(1.4), Inches(8.0), Inches(3.2))
tb = ns.shapes.add_textbox(Inches(8.7), Inches(1.5), Inches(4.3), Inches(5.0))
tf = tb.text_frame; tf.word_wrap = True
lines = ["300M/650M 读出深度（3 training seeds s17/s29/s43，recovered split，split-qualified）。",
         "best-layer 相对深度 mean±SD（ddof=1）："]
for s in SCALES:
    sm = d["summary"][s]
    ps = "/".join(f"{sm['rel_depth_per_seed'][k]:.3f}" for k in SEEDS)
    lines.append(f"  {s}：{sm['rel_depth_mean']:.3f}±{sm['rel_depth_sd']:.3f}（逐种子 {ps}）。")
lines += ["best-layer 坐标强种子/协议敏感：原始 split s17 为 300M 0.957 / 650M 0.296（空心点），与 recovered 多种子均值不同。",
          "P2.33 best-layer 逐位复现 P2.18（fail-closed 一致性闸）；不与原始 split 1M–100M 曲线合并。",
          "回扣 Q6：argmax 层不稳定正是 layer-lock 重分析的动机。"]
for i, t in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.line_spacing = 1.3; p.space_after = Pt(7)
    r = p.add_run(); r.text = t; sf(r, 13, i == 0, INK)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = PPT.with_name(f"{PPT.stem}_before_depth_{stamp}{PPT.suffix}")
shutil.copy2(PPT, backup)
prs.save(PPT)
check = Presentation(str(PPT))
if not any(any(sh.has_text_frame and sh.text_frame.text.strip().startswith(TITLE) for sh in sl.shapes) for sl in check.slides):
    raise RuntimeError("saved PPT verification failed")
print("DEPTH_SLIDE_ADDED", {s: (d["summary"][s]["rel_depth_mean"], d["summary"][s]["rel_depth_sd"]) for s in SCALES},
      "n_slides", len(check.slides), "backup", str(backup))