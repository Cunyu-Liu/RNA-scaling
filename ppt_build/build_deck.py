# -*- coding: utf-8 -*-
"""组会 PPT 构建：规模的两道门。YaHei / 1.5 倍行距 / 16:9 / 精确排版+审计。"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from PIL import Image, ImageFont

ROOT = "/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究"
FIG = os.path.join(ROOT, "figs_v6")
P2 = os.path.join(ROOT, "补证_P2_20261125")
OUT = os.path.join(ROOT, "交接文档", "规模的两道门_组会汇报_20261127.pptx")

# palette
NAVY = RGBColor(0x1F, 0x38, 0x64)
INK  = RGBColor(0x23, 0x2B, 0x38)
BLUE = RGBColor(0x2F, 0x55, 0x97)
TEAL = RGBColor(0x2E, 0x7D, 0x8A)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT= RGBColor(0xF2, 0xF4, 0xF7)
LINE = RGBColor(0xD7, 0xDC, 0xE3)
RED  = RGBColor(0xB4, 0x43, 0x3A)
WHITE= RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"
FONT_PATH = "/Users/liucunyu/Library/Fonts/msyh.ttc"
FONT_BOLD = "/Users/liucunyu/Library/Fonts/msyh_bold.ttf"

EMU_IN = 914400
SW, SH = 13.333, 7.5

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]

# ---------- helpers ----------
def _set_font(run, size, bold=False, color=INK, font=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {})
            rPr.append(e)
        e.set("typeface", font)

def _para(tf, text, size, bold=False, color=INK, align=PP_ALIGN.LEFT,
          space_after=6, line=1.5, first=False, bullet=False):
    p = tf.paragraphs[0] if first and not tf.paragraphs[0].runs else tf.add_paragraph()
    p.alignment = align
    p.line_spacing = line
    p.space_after = Pt(space_after)
    p.space_before = Pt(0)
    r = p.add_run(); r.text = text
    _set_font(r, size, bold, color)
    return p

def textbox(slide, x, y, w, h, lines, anchor=MSO_ANCHOR.TOP, wrap=True):
    """lines: list of dicts(text,size,bold,color,align,space_after,line,bullet)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = 0; tf.margin_right = 0
    tf.margin_top = 0; tf.margin_bottom = 0
    for i, ln in enumerate(lines):
        _para(tf, ln["text"], ln.get("size", 18), ln.get("bold", False),
              ln.get("color", INK), ln.get("align", PP_ALIGN.LEFT),
              ln.get("space_after", 6), ln.get("line", 1.5), first=(i == 0))
    return tb

def rect(slide, x, y, w, h, fill=None, line=None, line_w=1.0, shadow=False):
    sp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(line_w)
    sp.shadow.inherit = False
    return sp

def bar(slide, x, y, w, h, color):
    return rect(slide, x, y, w, h, fill=color)

# text width measurement (inches) for overflow audit
_fc = {}
def text_w_in(text, size_pt, bold=False):
    key = (size_pt, bold)
    if key not in _fc:
        _fc[key] = ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, int(size_pt * 4))
    f = _fc[key]
    return f.getlength(text) / 4.0 / 72.0

AUDIT = []
def audit_text(slide_idx, label, text, size, box_w_in, bold=False, lines=1):
    w = text_w_in(text, size, bold)
    # account wrap: available width per line
    if w > box_w_in * lines + 0.02:
        AUDIT.append((slide_idx, label, f"width {w:.2f}in > box {box_w_in:.2f}x{lines}", text[:30]))

def fit_image(path, max_w, max_h):
    im = Image.open(path); ar = im.size[0] / im.size[1]
    w = max_w; h = w / ar
    if h > max_h:
        h = max_h; w = h * ar
    return w, h

def add_image(slide, path, cx, cy, max_w, max_h):
    w, h = fit_image(path, max_w, max_h)
    x = cx - w / 2; y = cy - h / 2
    slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    return x, y, w, h

PAGE = [0]
def footer(slide, dark=False):
    PAGE[0] += 1
    c = RGBColor(0xB9, 0xC2, 0xD0) if dark else GRAY
    textbox(slide, 0.6, 7.08, 8, 0.3,
            [{"text": "规模的两道门 · RNA-Sc 迁移机理", "size": 10, "color": c}])
    textbox(slide, 12.0, 7.08, 0.73, 0.3,
            [{"text": str(PAGE[0]), "size": 10, "color": c, "align": PP_ALIGN.RIGHT}])

def header(slide, kicker, headline, hsize=27, hcolor=NAVY, hlines=1):
    bar(slide, 0.6, 0.55, 0.12, 0.62, TEAL)
    textbox(slide, 0.85, 0.5, 11.8, 0.35,
            [{"text": kicker, "size": 14, "bold": True, "color": TEAL}])
    textbox(slide, 0.85, 0.86, 11.9, 0.95,
            [{"text": headline, "size": hsize, "bold": True, "color": hcolor, "line": 1.15}])
    audit_text(PAGE[0]+1, "headline", headline, hsize, 11.9, True, hlines)

def takeaway(slide, text, y=6.35, color=TEAL, size=17):
    bar(slide, 0.6, y, 12.13, 0.62, LIGHT)
    bar(slide, 0.6, y, 0.09, 0.62, color)
    textbox(slide, 0.85, y + 0.06, 11.7, 0.5,
            [{"text": text, "size": size, "color": INK, "line": 1.2}],
            anchor=MSO_ANCHOR.MIDDLE)
    audit_text(PAGE[0]+1, "takeaway", text, size, 11.7, False, 1)

def new_slide():
    return prs.slides.add_slide(BLANK)

def fig_slide(kicker, headline, img, bullets, hcolor=NAVY, panel_title="怎么读这张图"):
    s = new_slide()
    header(s, kicker, headline, hcolor=hcolor)
    add_image(s, img, 4.15, 4.4, 7.1, 5.0)
    px, py, pw, ph = 8.0, 1.75, 4.73, 5.15
    rect(s, px, py, pw, ph, fill=LIGHT)
    bar(s, px, py, pw, 0.1, TEAL)
    textbox(s, px + 0.25, py + 0.2, pw - 0.5, 0.4,
            [{"text": panel_title, "size": 15, "bold": True, "color": TEAL}])
    tb = s.shapes.add_textbox(Inches(px + 0.25), Inches(py + 0.68), Inches(pw - 0.5), Inches(ph - 0.9))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    for i, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.4; p.space_after = Pt(9); p.space_before = Pt(0)
        r1 = p.add_run(); r1.text = lead + "  "; _set_font(r1, 15, True, NAVY)
        r2 = p.add_run(); r2.text = body; _set_font(r2, 14.5, False, INK)
        audit_text(PAGE[0]+1, "panel-"+lead, lead + "  " + body, 14.5, pw - 0.5, False, 3)
    footer(s)
    return s

# ================= SLIDE 1 : TITLE =================
s = new_slide()
rect(s, 0, 0, SW, SH, fill=NAVY)
bar(s, 0, 5.95, SW, 0.06, TEAL)
textbox(s, 0.9, 0.7, 11.5, 0.4,
        [{"text": "浙江大学 · 大组会汇报 · 2026 年 11 月", "size": 15, "color": RGBColor(0xB9,0xC2,0xD0)}])
textbox(s, 0.9, 1.75, 11.5, 1.3,
        [{"text": "规模的两道门", "size": 54, "bold": True, "color": WHITE, "line": 1.0}])
textbox(s, 0.9, 3.0, 11.5, 0.7,
        [{"text": "RNA 语言模型预训练，到底迁移了什么？", "size": 26, "color": RGBColor(0xD6,0xDE,0xEA), "line": 1.2}])
textbox(s, 0.9, 4.0, 11.5, 1.4,
        [{"text": "更大的模型，不等于更强的迁移。", "size": 22, "bold": True, "color": WHITE, "space_after": 8, "line": 1.3},
         {"text": "我们用一组受控实验，拆开“规模红利”里真实的知识与评测的假象。", "size": 19, "color": RGBColor(0xC4,0xCE,0xDD), "line": 1.4}])
textbox(s, 0.9, 6.2, 11.5, 0.8,
        [{"text": "RNA-Sc 受控模型家族（1M → 650M）· 迁移学习机理研究", "size": 15, "color": RGBColor(0x9F,0xAD,0xC2), "space_after": 4},
         {"text": "汇报人：刘存宇", "size": 14, "color": RGBColor(0x9F,0xAD,0xC2)}])

# ================= SLIDE 2 : BACKGROUND =================
s = new_slide()
header(s, "研究背景", "领域默认“模型越大越好”，但没人真正拆开看过")
items = [
    ("主流做法", "RNA 语言模型用海量序列预训练，再迁移到结构 / 功能预测，已是领域主流。"),
    ("蛋白的警示", "蛋白领域已发现：大模型的许多“能力”来自评测数据重叠，而非真正的泛化。"),
    ("RNA 的空白", "RNA 缺受控证据——规模到底买到了什么？语料和预算各起什么作用？没人系统回答。"),
]
y = 1.95
for t, d in items:
    bar(s, 0.6, y + 0.05, 0.09, 1.0, TEAL)
    textbox(s, 0.85, y, 2.3, 1.0, [{"text": t, "size": 20, "bold": True, "color": NAVY, "line": 1.2}], anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, 3.2, y, 9.5, 1.0, [{"text": d, "size": 18, "color": INK, "line": 1.5}], anchor=MSO_ANCHOR.MIDDLE)
    audit_text(PAGE[0]+1, "bg-"+t, d, 18, 9.5, False, 2)
    y += 1.18
takeaway(s, "我们的问题：预训练迁移了什么？什么决定这些知识的“供给”与“读出”？", y=6.35, size=18)
footer(s)

# ================= SLIDE 3 : DESIGN =================
s = new_slide()
header(s, "研究思路", "两条设计原则，把“真本事”和“假象”分开")
# two cards
def card(x, title, body, accent):
    rect(s, x, 1.95, 5.95, 3.0, fill=LIGHT)
    bar(s, x, 1.95, 5.95, 0.12, accent)
    textbox(s, x + 0.3, 2.25, 5.35, 0.6, [{"text": title, "size": 21, "bold": True, "color": NAVY, "line": 1.2}])
    textbox(s, x + 0.3, 2.95, 5.35, 1.8, [{"text": body, "size": 17, "color": INK, "line": 1.5}])
card(0.6, "① 受控模型家族", "同一配方训练 1M / 10M / 30M / 100M / 300M / 650M 六个模型，只改变规模，其余全部对齐。", TEAL)
card(6.78, "② 双世界评测", "家族级切分＝真泛化（测试家族训练时没见过）；随机切分＝含家族重叠。两者之差，就是协议制造的假象。", BLUE)
textbox(s, 0.6, 5.25, 12.13, 0.9,
        [{"text": "再叠加随机初始化 / 矩匹配对照、语料替换、预算析因，逐一排除“架构假象、好初始化、数据量”等替代解释。",
          "size": 17, "color": INK, "line": 1.5}])
audit_text(PAGE[0]+1, "design-bottom", "再叠加随机初始化 / 矩匹配对照、语料替换、预算析因，逐一排除“架构假象、好初始化、数据量”等替代解释。", 17, 12.13, False, 2)
takeaway(s, "每个结论都配一个判决实验：证明什么、排除什么、不能证明什么。", y=6.35)
footer(s)

# ================= SLIDE 4 : DATA =================
s = new_slide()
header(s, "数据", "训练语料与测评任务")
rows = [
    ("训练语料", "RNAcentral / Rfam release22：2900 万条序列、336 万同源簇；家族级切分，训练-测试零重叠。"),
    ("主测评任务", "rna_type 家族分类（19 类），家族级 macro-F1；随机 / 家族双切分对照。"),
    ("结构测评", "bpRNA 二级结构配对位点（macro-F1）＋ 接触预测 top-L precision。"),
    ("受控干预臂", "语料：RiNALMo 配方复刻 / Rfam 富集 / 多样性展平；预算：2B → 5.9B token。"),
    ("外部锚点", "RiNALMo micro / mega / giga、NucleicBERT（观察性参考，非受控归因）。"),
]
# table
tx, ty, tw = 0.6, 1.95, 12.13
col1 = 2.5
rowh = 0.86
rect(s, tx, ty, tw, rowh, fill=NAVY)
textbox(s, tx + 0.2, ty, col1 - 0.2, rowh, [{"text": "类别", "size": 17, "bold": True, "color": WHITE}], anchor=MSO_ANCHOR.MIDDLE)
textbox(s, tx + col1 + 0.1, ty, tw - col1 - 0.3, rowh, [{"text": "内容", "size": 17, "bold": True, "color": WHITE}], anchor=MSO_ANCHOR.MIDDLE)
y = ty + rowh
for i, (a, b) in enumerate(rows):
    rect(s, tx, y, tw, rowh, fill=WHITE if i % 2 else LIGHT)
    textbox(s, tx + 0.2, y, col1 - 0.2, rowh, [{"text": a, "size": 17, "bold": True, "color": NAVY, "line": 1.2}], anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, tx + col1 + 0.1, y, tw - col1 - 0.3, rowh, [{"text": b, "size": 16, "color": INK, "line": 1.5}], anchor=MSO_ANCHOR.MIDDLE)
    audit_text(PAGE[0]+1, "data-"+a, b, 16, tw - col1 - 0.3, False, 2)
    y += rowh
footer(s)

# ================= SLIDE 5 : Q1+Q2 (Fig1) =================
fig_slide("结果 1 · 规模与真实性", "增益是真学到的，但规模很快饱和",
    os.path.join(FIG, "fig1_q1q2_transfer_controls.png"),
    [("阶梯", "六档同配方、只变参数量；家族级真泛化 F1 0.165→0.363。100M→650M 斜率 0.029＜预注册阈值 0.03，判定饱和。"),
     ("双对照", "随机初始化（同结构不预训练）与矩匹配（统计量像训练模型但没学过）两条虚线远低于实线——排除架构先验与好初始化。"),
     ("层迁移", "最佳读出层相对深度 300M 0.957→650M 0.296，先深后逆转，引出下一问。"),
     ("10M 谷", "三种子均值级现象（2/3 种子负），不是逐种子普遍规律。")])

# ================= SLIDE 6 : Q3 (Fig2) twist =================
fig_slide("结果 2 · 反转", "大部分“规模红利”，是评测协议制造的假象",
    os.path.join(FIG, "fig2_q3_dualworld.png"),
    [("双世界", "随机切分（含家族重叠）比家族级切分（真泛化）高 +0.44，30M 后进入平台。"),
     ("归因三角", "k-mer 简单基线自身 Δ+0.355、吃满 105% 红利；随机/矩匹配对照仅吃 11–18%——红利本体是序列组成层的家族记忆。"),
     ("真泛化", "家族级切分下 LM 对最强经典基线增量很小（mean-pool 30M+ 才转正），贴着组成地板。"),
     ("含义", "随机口径下“越大越好”是度量伪影，不是真泛化能力。")],
    hcolor=RED)

# ================= SLIDE 7 : Q4 (Fig3b depth x scale) =================
fig_slide("结果 3 · 信号在哪", "家族信号的最佳读出层随规模迁移，650M 回浅",
    os.path.join(FIG, "fig3b_depth_scale_heatmap.png"),
    [("深度×规模", "最佳读出层随规模迁移：1M 0.471→10M 0.141（谷）→300M 0.957（深峰）→650M 0.296（回浅）。"),
     ("磨蚀", "10M 家族 F1 峰 0.255@0.5B→0.173，最佳层 L16→L1；时长驱动（c1Mcs 复现），结构任务无此塌陷。"),
     ("干预 P1", "去 rRNA 后 650M 最佳层回最深 L27（0.30→1.00），de-rRNA F1 0.4585 全档最高——干预级证据。"),
     ("假说 M", "事后假说：链 b 获干预支持，定量形式已证伪，不作已证明机制。")])

# ================= SLIDE 8 : Q5 (Fig4) =================
fig_slide("结果 4 · 结构知识", "两问：读得出吗？用得上吗？——知识在，缺求解器",
    os.path.join(FIG, "fig4_q5_readout_chain.png"),
    [("组成地板", "GC/trigram 无模型基线已到 0.59–0.62；线性探针净增量小（650M 超 trigram +0.03–0.05）。"),
     ("前向共变", "COV−CTRL 650M +0.096（100M 4.7×），多种子 5/5 正（0.0937±0.0097）；randinit≈0——知识来自预训练。"),
     ("读出墙", "需找伙伴的读出都撞 ~0.64；换 Q/K/FFN 位置也不解锁（净增量≤0.021）——墙在求解器；Oracle 0.998。"),
     ("扣先验", "配对探针扣无模型先验 0.922 后净增量 +0.030@650M——缺的是配对求解器，不是预训练。")])

# ================= SLIDE 8b : Q5 readout positions (Fig4b) + probe discipline =================
fig_slide("结果 4 · 读出位置与探针纪律", "墙不在读出位置；探针须训到收敛再比",
    os.path.join(FIG, "fig4b_readout_positions.png"),
    [("位置面板", "绝对 F1 随位置变（attn_query 0.5835＞残差 0.5562），但预训练特异净增量各位置都小（≤0.021）。"),
     ("旋转对照", "随机旋转对照不塌缩（0.5478）；per-token 平凡地板 ~0.54、判别力有限，非 pair-level 墙的直接复现（诚实边界）。"),
     ("探针纪律", "线性头训到收敛再比较：旧 6-epoch 高分 0.5973/0.6101 含拟合伪影，收敛口径 0.5562 为准。"),
     ("擦除因果", "INLP 擦除配对方向 MLM 仅升 +0.003、12 轮后 AUC 仍 0.64（擦除不完全）——弱佐证 E1，不作强因果判决。")])

# ================= SLIDE 9 : Q5 external (P2.3) =================
fig_slide("结果 4 · 跨模型互证", "这不是偶然——外部模型同样成立",
    os.path.join(P2, "results/P2_3/p2_3_external_cov.png"),
    [("协议", "seed17、100 条 TS0、每臂 4920 次突变，测 COV−CTRL（与自训家族同协议）。"),
     ("梯度", "RiNALMo micro/mega/giga +0.113/+0.200/+0.248，随规模单调增强；NucleicBERT +0.011。"),
     ("零基线", "各随机初始化≈0（≤2.2e-5）——配对知识是预训练前向级的普遍产物。"),
     ("定位", "RNA-Sc 650M +0.096 介于 micro 与 mega；外部行为观察性锚点，非受控归因。")])

# ================= SLIDE 10 : Q6 (Fig5) integration =================
fig_slide("结果 5 · 整合", "供给由“语料 × 预算 × 规模”共同决定",
    os.path.join(FIG, "fig5_q6_supply.png"),
    [("预算析因", "多种子重测 n=10：30M −5.86、100M −1.65（负稳健）、650M +3.06（正稳健）、300M 不确定——小档过训大档欠训。"),
     ("三通道", "结构通道 +0.09/+0.85/+1.87pp 三尺度单调正；random 通道 +0.65/−0.60/+4.10pp 近免疫——同一交互的不同投影。"),
     ("语料杠杆", "RiNALMo 配方复刻 +7.93/+2.33/+0.63pp、rfamcap +4.14/+0.34pp，均随容量衰减。"),
     ("含义", "每档尺度有最优预算位（Chinchilla 式交互）；“更大”不如“更配预算与语料”。")])

# ================= SLIDE 10b : convergence (Fig7) =================
fig_slide("回应质疑 · 收敛了吗", "loss 还在降 ≠ 下游更强；近收敛 650M 仍饱和",
    os.path.join(FIG, "fig7_convergence_vs_transfer.png"),
    [("轨迹", "2B 主臂末端 val loss 仍缓降（~−0.003/100M，未完全平台）；5.9B 臂近平台（~−0.0005/100M，平一个数量级）。"),
     ("反转", "val loss 更低不代表迁移更强：100M 加预算 val 更低但家族 F1 反降——预算效应随尺度反转。"),
     ("近收敛", "650M@5.9B val 0.7491、末端斜率 −0.0004，家族 F1 0.3747 仅比 2B 0.3632 高 +1.15pp（单种子）——饱和不是欠训假象。"),
     ("设计", "主线 iso-token 2B 为跨规模公平比较；iso-token 与 iso-convergence 不可兼得，5.9B 臂实证回答收敛问题。")])

# ================= SLIDE 11 : boundaries (Fig6) =================
fig_slide("诚实边界", "我们没证明什么",
    os.path.join(FIG, "fig6_crosscut.png"),
    [("RNS", "随机近邻占比随规模 0.172→0.062 改善，但 30M 平台而 F1 仍升——表征组织质量≠下游有用性。"),
     ("相关", "跨模型 RNS×random-F1 ρ=−0.60（模型级指标）；RNS×COV ρ=−0.297 弱-中等，不作强结构代理。"),
     ("钟形", "S13b 结构版 NOT-BELL：峰值落在数据 NLL 范围外，RNA 域内无过度自信区间（蛋白先决条件不满足）。"),
     ("纪律", "负结果与正结果同等待遇，均配机制解释；组成信号与 LM 不可完全分离，外部语料仍是黑箱。")],
    hcolor=GRAY)

# ================= SLIDE 12 : LOGIC CHAIN =================
s = new_slide()
header(s, "总结 · 论文写作思路", "一条因果链，串起全部结论")
chain = [
    ("Q1", "规模带来增长\n但很快饱和", TEAL),
    ("Q2", "增益真实\n非架构假象", TEAL),
    ("Q3", "红利多为\n协议假象", RED),
    ("Q4", "真信号受\n层位/语料门控", BLUE),
    ("Q5", "结构知识在\n读出通道缺", BLUE),
    ("Q6", "供给受语料×\n预算×规模门控", NAVY),
]
n = len(chain); gap = 0.18
cw = (12.13 - gap * (n - 1)) / n
x = 0.6; y = 2.1; ch = 1.7
for i, (q, t, c) in enumerate(chain):
    rect(s, x, y, cw, ch, fill=LIGHT)
    bar(s, x, y, cw, 0.1, c)
    textbox(s, x, y + 0.18, cw, 0.4, [{"text": q, "size": 18, "bold": True, "color": c, "align": PP_ALIGN.CENTER}])
    textbox(s, x + 0.05, y + 0.62, cw - 0.1, 1.0, [{"text": t, "size": 14.5, "color": INK, "align": PP_ALIGN.CENTER, "line": 1.25}])
    if i < n - 1:
        ar = s.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x + cw + 0.01), Inches(y + ch/2 - 0.11), Inches(gap - 0.02), Inches(0.22))
        ar.fill.solid(); ar.fill.fore_color.rgb = GRAY; ar.line.fill.background(); ar.shadow.inherit = False
    x += cw + gap
# synthesis box
rect(s, 0.6, 4.25, 12.13, 1.0, fill=NAVY)
textbox(s, 0.9, 4.35, 11.5, 0.85,
        [{"text": "收口：RNA LM 迁移 ＝ 真实但受门控的知识供给 × 协议 / 通道决定的读出。",
          "size": 19, "bold": True, "color": WHITE, "line": 1.3}], anchor=MSO_ANCHOR.MIDDLE)
takeaway(s, "实践优先级：先选语料配方与预算位，再选评测协议与读出头，最后才谈参数量。", y=5.6, size=18)
textbox(s, 0.6, 6.35, 12.13, 0.6,
        [{"text": "这条链就是论文 Results 的章节顺序：每一问由上一问的现象逼出，由判决实验的数字支撑。",
          "size": 15, "color": GRAY, "line": 1.3}])
footer(s)

# ================= SLIDE 13 : STATUS =================
s = new_slide()
header(s, "进展与下一步", "做到什么程度")
left = [
    ("已完成", "核心六问证据闭合：受控干预＋预注册斜率规则；五处负结果均配机制解释。"),
    ("可复算", "论文初稿＋六图＋arXiv 提交包就绪；主文每个数字可逐位追溯到证据与账本。"),
]
y = 2.0
for t, d in left:
    bar(s, 0.6, y + 0.05, 0.09, 1.1, TEAL)
    textbox(s, 0.85, y, 2.0, 1.1, [{"text": t, "size": 20, "bold": True, "color": NAVY}], anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, 2.9, y, 9.8, 1.1, [{"text": d, "size": 18, "color": INK, "line": 1.5}], anchor=MSO_ANCHOR.MIDDLE)
    audit_text(PAGE[0]+1, "status-"+t, d, 18, 9.8, False, 2)
    y += 1.3
rect(s, 0.6, 4.75, 12.13, 1.3, fill=LIGHT)
bar(s, 0.6, 4.75, 0.09, 1.3, BLUE)
textbox(s, 0.9, 4.9, 11.5, 1.05,
        [{"text": "下一步", "size": 18, "bold": True, "color": NAVY, "space_after": 4},
         {"text": "四档预算效应多种子重测完成（30M/100M 负稳健、650M 正稳健、300M 不确定）；COV 多种子 5/5 正。下一步：原始池精确复现（需 member→cluster 映射）与投稿。局限已在 Limitations 逐条诚实写明。",
          "size": 17, "color": INK, "line": 1.5}])
footer(s)

prs.save(OUT)
print("saved:", OUT, "slides:", len(prs.slides._sldIdLst))
print("=== AUDIT (overflow warnings) ===")
for a in AUDIT:
    print(a)
print("total warnings:", len(AUDIT))