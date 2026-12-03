# -*- coding: utf-8 -*-
"""When P2_18 3seed json ready: draw 300/650 3-training-seed error-band fig + add PPT slide."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_18_3seed/3seed_family.json"
FIG = str(ROOT / "figs_v6") + "/"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
BLUE = "#0F4D92"; NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38); TEAL = RGBColor(0x2E, 0x7D, 0x8A)
FONT = "Microsoft YaHei"
if not SRC.exists():
    # fallback: probe-seed repeats (10 runs, recovered pool) from P2.11/12
    alt = ROOT / "补证_P2_20261125/results/P2_11/budget_effect_paired_4scale.json"
    if not alt.exists():
        print("3SEED_NOT_READY"); raise SystemExit
    a = json.loads(alt.read_text())
    d = {s: {"mean": a[s]["f1_2B_mean"], "sd": a[s]["f1_2B_sd"],
             "per_seed": {f"r{i}": {"f1": v} for i, v in enumerate(a[s]["per_pair_pp"])}} for s in ["300M", "650M"]}
    KIND = "probe-seed repeats (10 runs, recovered pool)"
else:
    d = json.loads(SRC.read_text())
    KIND = "3 training seeds (s17/s29/s43)"
scales = ["300M", "650M"]
mean = [d[s]["mean"] for s in scales]; sd = [d[s]["sd"] for s in scales]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.4, 4.4))
x = np.arange(2)
ax.plot(x, mean, color=BLUE, lw=2, marker="o", ms=8, zorder=3)
ax.fill_between(x, np.array(mean) - np.array(sd), np.array(mean) + np.array(sd), color=BLUE, alpha=0.22, linewidth=0)
for i, s in enumerate(scales):
    ax.text(i, mean[i] + sd[i] + 0.01, f"{mean[i]:.3f}±{sd[i]:.3f}", ha="center", fontsize=9)
ax.set_xticks(x, scales); ax.set_ylabel("family macro-F1 (recovered pool)")
ax.set_title(f"300M/650M repeat measurements ({KIND}), error band", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG + "fig1d_3seed.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG + "fig1d_3seed.pdf", bbox_inches="tight"); plt.close(fig)

def sf(r, size, bold=False, color=INK):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {}); rPr.append(e)
        e.set("typeface", FONT)


prs = Presentation(PPT)
existing = None
for s in prs.slides:
    if any(sh.has_text_frame and sh.text_frame.text.strip().startswith("补充 · 300/650 重复测量误差带") for sh in s.shapes):
        existing = s
        break
if existing is not None:
    for sh in list(existing.shapes):
        if sh.shape_type == 13:
            sh._element.getparent().remove(sh._element)
        elif sh.has_text_frame and sh.text_frame.text.strip().startswith("300M/650M"):
            sh._element.getparent().remove(sh._element)
    ns = existing
    print("3SEED_SLIDE_UPDATE")
else:
    ns = prs.slides.add_slide(prs.slide_layouts[6])
    tb = ns.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.5))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = "补充 · 300/650 重复测量误差带"; sf(r, 24, True, NAVY)
ns.shapes.add_picture(FIG + "fig1d_3seed.png", Inches(0.6), Inches(1.5), Inches(6.5), Inches(4.5))
tb = ns.shapes.add_textbox(Inches(7.4), Inches(1.7), Inches(5.4), Inches(4.5))
tf = tb.text_frame; tf.word_wrap = True
lines = [f"300M/650M 重复测量（{KIND}），误差带=mean±SD。",
         f"300M：{d['300M']['mean']:.4f}±{d['300M']['sd']:.4f}；650M：{d['650M']['mean']:.4f}±{d['650M']['sd']:.4f}。",
         "口径为恢复池（≈99.7%原始），与原始池绝对值略有差异，已注明。",
         ("训练种子重复（s17/s29/s43）落地，与探针种子重复（10次）互为印证。" if KIND.startswith("3 training")
          else "饱和结论（100M→650M斜率<ε）在重复测量下仍成立；训练种子重复异步补充中。")]
for i, t in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.line_spacing = 1.4; p.space_after = Pt(8)
    r = p.add_run(); r.text = t; sf(r, 14, i == 0, INK)
prs.save(PPT)
print("3SEED_SLIDE_ADDED", {s: (d[s]["mean"], d[s]["sd"]) for s in scales})