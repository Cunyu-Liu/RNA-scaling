# -*- coding: utf-8 -*-
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
ROOT = "/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究"
PPT = ROOT + "/交接文档/规模的两道门_组会汇报_20261127.pptx"
NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38)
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


def set_panel(slide, first_lead, bullets):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith(first_lead):
            tf = sh.text_frame
            for p in list(tf.paragraphs)[1:]:
                p._p.getparent().remove(p._p)
            for i, (l, b) in enumerate(bullets):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                for r in list(p.runs):
                    r._r.getparent().remove(r._r)
                p.line_spacing = 1.4; p.space_after = Pt(8)
                r1 = p.add_run(); r1.text = l + "  "; sf(r1, 14, True, NAVY)
                r2 = p.add_run(); r2.text = b; sf(r2, 13, False, INK)
            return True
    return False


S = prs.slides


def find(headline):
    for s in S:
        for sh in s.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip().startswith(headline):
                return s
    return None


# slide 结构知识 fig4 chain
set_panel(find("结果 4 · 结构知识"), "组成地板", [
    ("(1) 组成地板", "GC/trigram 无模型基线 0.59–0.62；线性探针净增量小（650M 超 trigram +0.03–0.05）。"),
    ("(2) 前向共变", "COV−CTRL 650M +0.096（100M 4.7×），多种子5/5正；randinit≈0→知识100%预训练来源。"),
    ("(3) 读出墙", "需找伙伴的读出撞~0.64；换Q/K/FFN位置不解锁（净增量≤0.021）→墙在求解器。"),
    ("(4) Oracle+先验", "给伙伴答案0.998；配对探针扣先验0.922后净+0.030→缺配对求解器（见下页对照）。"),
])
# slide 12 (收敛 fig7 a/b/c)
set_panel(find("回应质疑"), "轨迹", [
    ("(a) 轨迹", "2B主臂末端val仍缓降(~−0.003/100M)；5.9B近平台(~−0.0005/100M，平一个数量级)。"),
    ("(b) 末端斜率", "5.9B比2B平一个数量级→近收敛。"),
    ("(c) 反转散点", "100M val更低但F1反降（反转象限）；650M近收敛仍仅+1.15pp→饱和非欠训假象。"),
])
# slide 13 (边界 fig6)
set_panel(find("诚实边界"), "RNS", [
    ("(a) RNS规模轴", "0.172→0.062改善但30M平台而F1仍升→表征组织≠下游有用性。"),
    ("(b) 相关", "RNS×random-F1 ρ=−0.60（模型级）；RNS×COV ρ=−0.297弱→不作强结构代理。"),
    ("(c) 钟形", "S13b NOT-BELL：峰在NLL范围外，RNA域内无过度自信区间（负结果配机制解释）。"),
])
prs.save(PPT)
print("RIGHT_PANELS_8_12_13_UPDATED")