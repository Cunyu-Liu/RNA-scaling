# -*- coding: utf-8 -*-
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
ROOT = "/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究"
PPT = ROOT + "/交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = ROOT + "/figs_v6/"
NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38); TEAL = RGBColor(0x2E, 0x7D, 0x8A)
FONT = "Microsoft YaHei"
prs = Presentation(PPT)


def sf(run, size, bold=False, color=INK):
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color; run.font.name = FONT
    rPr = run._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {}); rPr.append(e)
        e.set("typeface", FONT)


def txt(slide, x, y, w, h, text, size, bold=False, color=INK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = text; sf(r, size, bold, color)
    return tb


# find index of 结果3 slide
idx3 = None
for i, s in enumerate(prs.slides):
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 3"):
            idx3 = i; break
    if idx3 is not None:
        break
# add new blank slide at end then move after idx3
blank = prs.slide_layouts[6]
ns = prs.slides.add_slide(blank)
txt(ns, 0.6, 0.35, 12, 0.5, "结果 3 · 相对深度折线组（全部实验）", 24, True, NAVY)
txt(ns, 0.6, 0.95, 12, 0.5, "把跑过的实验都利用起来：规模/预算/语料/时间如何移动读出层", 15, False, TEAL)
ns.shapes.add_picture(FIG + "fig3c_rel_depth_lines.png", Inches(0.5), Inches(1.6), Inches(8.0), Inches(5.4))
tb = ns.shapes.add_textbox(Inches(8.7), Inches(1.7), Inches(4.2), Inches(5.2))
tf = tb.text_frame; tf.word_wrap = True
bullets = [
    ("(a) 规模×预算", "主臂2B多种子误差带 vs 5.9B：加预算使读出层移动，650M回浅。"),
    ("(b) de-rRNA前后", "去rRNA(P1)使100M/300M/650M最佳层恢复深读（箭头）→回浅是语料主通道占据。"),
    ("(c) 时间轴", "10M随nt磨蚀变浅(L16→L1)；650M先深后回浅→时长驱动、任务特异。"),
    ("(d) 语料臂", "rfamcap/复刻/rw1 相对深度 vs 规模，配方移动读出层。"),
]
for i, (l, b) in enumerate(bullets):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.line_spacing = 1.4; p.space_after = Pt(8)
    r1 = p.add_run(); r1.text = l + "  "; sf(r1, 14, True, NAVY)
    r2 = p.add_run(); r2.text = b; sf(r2, 13, False, INK)
# move new slide to after idx3
xml_slides = prs.slides._sldIdLst
ids = list(xml_slides)
new = ids[-1]
xml_slides.remove(new)
xml_slides.insert(idx3 + 1, new)
prs.save(PPT)
print("FIG3C_SLIDE_INSERTED after", idx3 + 1)