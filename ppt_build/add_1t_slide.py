# -*- coding: utf-8 -*-
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
ROOT = "/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究"
PPT = ROOT + "/交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = ROOT + "/figs_v6/"
NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38); TEAL = RGBColor(0x2E, 0x7D, 0x8A)
FONT = "Microsoft YaHei"
prs = Presentation(PPT)


def sf(r, size, bold=False, color=INK):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {}); rPr.append(e)
        e.set("typeface", FONT)


def txt(s, x, y, w, h, t, size, bold=False, color=INK):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    p = tb.text_frame.paragraphs[0]; r = p.add_run(); r.text = t; sf(r, size, bold, color)
    return tb


# avoid duplicate
for s in prs.slides:
    if any(sh.has_text_frame and sh.text_frame.text.strip().startswith("回应质疑 · 1T") for sh in s.shapes):
        print("1T_SLIDE_EXISTS"); raise SystemExit
idx1 = None
for i, s in enumerate(prs.slides):
    if any(sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 1") for sh in s.shapes):
        idx1 = i; break
ns = prs.slides.add_slide(prs.slide_layouts[6])
txt(ns, 0.6, 0.35, 12, 0.5, "回应质疑 · 1T 随机/矩匹配会超 650M 预训练吗？", 24, True, NAVY)
txt(ns, 0.6, 0.95, 12, 0.4, "不会：无预训练的规模不产生可迁移知识", 15, False, TEAL)
ns.shapes.add_picture(FIG + "fig1c_random_scale.png", Inches(0.5), Inches(1.6), Inches(8.0), Inches(4.6))
tb = ns.shapes.add_textbox(Inches(8.7), Inches(1.7), Inches(4.2), Inches(5.0))
tf = tb.text_frame; tf.word_wrap = True
bullets = [
    ("(线) 预训练vs对照", "预训练F1 0.165→0.363；随机/矩匹配仅0.10→0.21，650M仍远低于预训练。"),
    ("(1T可行性)", "1T参数需~2–4TB显存，超2×32GB，不可行；用最大可行对照+外推。"),
    ("(外推结论)", "随机特征不学家族结构，F1随规模平台~0.2；1T外推仍低于预训练650M→增益来自学习到的权重(Q2)。"),
]
for i, (l, b) in enumerate(bullets):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.line_spacing = 1.4; p.space_after = Pt(8)
    r1 = p.add_run(); r1.text = l + "  "; sf(r1, 14, True, NAVY)
    r2 = p.add_run(); r2.text = b; sf(r2, 13, False, INK)
ids = list(prs.slides._sldIdLst); new = ids[-1]
prs.slides._sldIdLst.remove(new); prs.slides._sldIdLst.insert(idx1 + 1, new)
prs.save(PPT)
print("1T_SLIDE_INSERTED after", idx1 + 1)