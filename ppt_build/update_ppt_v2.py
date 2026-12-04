# -*- coding: utf-8 -*-
"""Update ONLY the complained figures + right panels in the user-edited deck.
Preserves user comment boxes, headlines, footers. Right panels follow figure panel letters."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
import copy, sys

ROOT = "/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究"
PPT = ROOT + "/交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = ROOT + "/figs_v6/"
INK = RGBColor(0x23, 0x2B, 0x38); NAVY = RGBColor(0x1F, 0x38, 0x64)
FONT = "Microsoft YaHei"

prs = Presentation(PPT)


def set_font(run, size, bold=False, color=INK):
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    run.font.name = FONT
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set("typeface", FONT)


def replace_image(slide, png):
    pic = None
    for sh in slide.shapes:
        if sh.shape_type == 13:
            pic = sh; break
    if pic is None:
        return False
    l, t, w, h = pic.left, pic.top, pic.width, pic.height
    pic._element.getparent().remove(pic._element)
    slide.shapes.add_picture(png, l, t, w, h)
    return True


def set_panel(slide, first_lead, bullets):
    target = None
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith(first_lead):
            target = sh; break
    if target is None:
        return False
    tf = target.text_frame
    # clear all paragraphs except first
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for i, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        p.line_spacing = 1.4; p.space_after = Pt(8)
        r1 = p.add_run(); r1.text = lead + "  "; set_font(r1, 14.5, True, NAVY)
        r2 = p.add_run(); r2.text = body; set_font(r2, 13.5, False, INK)
    return True


S = prs.slides
# slide 5 (idx4) fig1
replace_image(S[4], FIG + "fig1_q1q2_transfer_controls.png")
set_panel(S[4], "阶梯", [
    ("(a) 阶梯+双对照", "六档家族F1 0.165→0.363；100M→650M斜率0.029<ε0.03判饱和。随机/矩匹配虚线远低于实线→排除架构先验与好初始化。前四档3训练种子误差带；300/650补种子训练中。"),
    ("(b) 层迁移", "最佳读出层相对深度先深后回浅（300M 0.957→650M 0.296）；去rRNA(P1)恢复深读1.00→回浅是语料主通道占据，非表征退化。"),
])
# slide 6 (idx5) fig2
replace_image(S[5], FIG + "fig2_q3_dualworld.png")
set_panel(S[5], "双世界", [
    ("(a) 双世界红利", "random−family Δ；Balanced=类别平衡采样探针，Mean-pool=均值池化+自然频率探针（见框），二者差=协议依赖；30M后平台。"),
    ("(b) 家族+组成地板", "balanced家族F1贴k-mer/LightGBM组成地板。"),
    ("(c) 协议依赖", "100M balanced对LightGBM仍负、mean-pool转正。"),
    ("(d) 归因三角", "k-mer吃105%红利、随机/矩匹配仅11–18%→红利本体是组成层家族记忆。"),
])
# slide 7 (idx6) fig3b
replace_image(S[6], FIG + "fig3b_depth_scale_heatmap.png")
set_panel(S[6], "深度×规模", [
    ("(热图) 深度×规模", "家族F1随相对深度×规模，数值越大颜色越深；最佳层1M 0.471→10M 0.141(谷)→300M 0.957(深峰)→650M 0.296(回浅)。"),
    ("(折线组) 见下页", "fig3c 用全部实验画相对深度折线：主臂2B vs 5.9B、de-rRNA前后、10M/650M随nt、语料臂。"),
])
# slide 10 (idx9) external cov -> fig4c
replace_image(S[9], FIG + "fig4c_external_cov_band.png")
set_panel(S[9], "协议", [
    ("(线) 外部梯度", "RiNALMo micro/mega/giga COV−CTRL 0.133/0.205/0.256，5种子误差带，随规模单调升；NucleicBERT 0.013。"),
    ("(零线) 预训练来源", "各randinit≈0→配对知识100%来自预训练；RNA-Sc-650M 0.094介于micro/mega之间（红虚线）。"),
    ("(边界) 观察性", "外部架构/语料/曝光混杂，仅作观察性锚点，非受控归因。"),
])
# slide 11 (idx10) fig5
replace_image(S[10], FIG + "fig5_q6_supply.png")
set_panel(S[10], "预算析因", [
    ("(a) 预算×尺度", "family多种子误差带：30M −5.86、100M −1.65(负稳健)、650M +3.06(正稳健)、300M不确定→小档过训大档欠训；structure/random多种子对照（P2.17 8/8）。"),
    ("(b) 语料杠杆", "复刻+7.93/+2.33/+0.63、rfamcap+4.14/+0.34，随容量衰减。"),
    ("(c) 时间轴背离", "random随曝光涨、family降→记忆兑现。"),
    ("(d) RNS/P5", "零监督通道仍用预算→30M平台仅family通道。"),
])
prs.save(PPT)
print("PPT_UPDATED slides 5,6,7,10,11")