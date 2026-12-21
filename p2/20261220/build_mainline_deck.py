#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
FIG = ROOT / "paper/figs_v6"
OUTDIR = WORKSPACE / "交接文档"
TARGET = OUTDIR / "规模的两道门_组会汇报_20261127.pptx"
REPO_OUT = ROOT / "paper/规模的两道门_组会汇报_主线重构_20261220.pptx"
NAMED_OUT = OUTDIR / "规模的两道门_组会汇报_主线重构_20261220.pptx"
GIGA_SUMMARY = ROOT / "p2/20261220/results_reproduction_gate/giga_summary/summary.json"
DEDICATED_BOUNDARY = ROOT / "p2/20261220/results_protocol_audit/dedicated_boundary.json"
CALIB_SUMMARY = ROOT / "p2/20261220/results_protocol_audit/calibration_sensitivity/calibration_sensitivity_summary.json"
JOINT_DIR = ROOT / "p2/20261217/results_p8182_joint"
JOINT_ANALYSIS = JOINT_DIR / "analysis.json"
DATASETS = (
    "archiveii",
    "testsetb",
    "rfam_temporal",
    "bprna_ts0",
    "pdb_ts1",
    "pdb_ts2",
    "pdb_ts3",
    "pdb_ts_hard",
)

FONT = "Microsoft YaHei"
NAVY = "12304A"
BLUE = "0F4D92"
BLUE2 = "3775BA"
TEAL = "1F7A8C"
PURPLE = "7B4F9D"
ORANGE = "D97706"
GREEN = "2E7D32"
RED = "B64342"
INK = "1F2937"
GRAY = "5B6573"
LIGHT = "F3F6FA"
LIGHT_BLUE = "E8F0F8"
LIGHT_TEAL = "E6F3F4"
LIGHT_PURPLE = "F0EAF7"
LIGHT_ORANGE = "FBF0E2"
LIGHT_GREEN = "EAF4EA"
WHITE = "FFFFFF"

SW = 13.333
SH = 7.5


def joint_data():
    if not JOINT_ANALYSIS.exists():
        return None
    data = json.loads(JOINT_ANALYSIS.read_text())
    if "q1_recovered_split" not in data or "q6_training_seed_budget" not in data:
        raise ValueError("incomplete Q1/Q6 joint analysis")
    return data


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_bg(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def add_text(slide, x, y, w, h, text, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT,
             valign=MSO_ANCHOR.TOP, margin=0.02, font=FONT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(2)
        p.line_spacing = 1.05
        r = p.add_run()
        r.text = line
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
    return box


def add_bullets(slide, x, y, w, h, items, size=15, color=INK, bullet_color=BLUE, gap=5):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.05
        r = p.add_run()
        r.text = "• "
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = rgb(bullet_color)
        r = p.add_run()
        r.text = item
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.color.rgb = rgb(color)
    return box


def add_rect(slide, x, y, w, h, fill=LIGHT, line=None, radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    return sh


def add_card(slide, x, y, w, h, title, body, accent=BLUE, fill=LIGHT_BLUE, title_size=16, body_size=14):
    add_rect(slide, x, y, w, h, fill=fill)
    add_rect(slide, x, y, 0.08, h, fill=accent, radius=False)
    add_text(slide, x + 0.18, y + 0.12, w - 0.30, 0.34, title, size=title_size, bold=True, color=accent)
    add_text(slide, x + 0.18, y + 0.52, w - 0.30, h - 0.60, body, size=body_size, color=INK)


def add_metric(slide, x, y, w, h, value, label, note="", accent=BLUE, fill=LIGHT_BLUE):
    add_rect(slide, x, y, w, h, fill=fill)
    add_text(slide, x + 0.12, y + 0.08, w - 0.24, 0.46, value, size=27, bold=True, color=accent)
    add_text(slide, x + 0.12, y + 0.56, w - 0.24, 0.30, label, size=12.5, bold=True, color=INK)
    if note:
        add_text(slide, x + 0.12, y + 0.88, w - 0.24, h - 0.94, note, size=10.5, color=GRAY)


def add_badge(slide, x, y, text, fill=BLUE, w=0.62):
    add_rect(slide, x, y, w, 0.28, fill=fill)
    add_text(slide, x, y + 0.01, w, 0.24, text, size=9.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)


def add_header(slide, section, title, subtitle=None):
    add_text(slide, 0.45, 0.22, 2.4, 0.26, section, size=10.5, bold=True, color=BLUE)
    add_text(slide, 0.45, 0.52, 12.35, 0.55, title, size=27, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, 0.47, 1.08, 12.25, 0.34, subtitle, size=13.5, color=GRAY)


def add_footer(slide, idx, appendix=False):
    add_rect(slide, 0.45, 7.12, 12.43, 0.012, fill="D7DEE7", radius=False)
    label = "RNA-LM 迁移机理 · 主线重构版 · 2026.12.20"
    if appendix:
        label = "附录 · " + label
    add_text(slide, 0.47, 7.18, 10.8, 0.20, label, size=8.5, color=GRAY)
    add_text(slide, 12.25, 7.16, 0.55, 0.22, str(idx), size=9, bold=True, color=BLUE, align=PP_ALIGN.RIGHT)


def add_picture_fit(slide, path: Path, x, y, w, h):
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(w / iw, h / ih)
    pw, ph = iw * ratio, ih * ratio
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    return slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))


def new_slide(prs, bg=WHITE):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, bg)
    return slide


def title_slide(prs):
    s = new_slide(prs, NAVY)
    add_text(s, 0.65, 0.48, 11.8, 0.30, "浙江大学 · 大组会汇报 · 2026 年 12 月", size=12, color="B9D2EA")
    add_text(s, 0.65, 1.10, 12.0, 0.78, "RNA 语言模型迁移的三道门", size=38, bold=True, color=WHITE)
    add_text(s, 0.68, 1.98, 11.9, 0.52, "知识供给 × 评测协议 × 读出访问", size=23, color="B9D2EA")
    add_text(s, 0.68, 2.72, 11.7, 0.72,
             "同一个模型，为什么不同切分、不同读出头会得到不同分数？\n我们用受控干预把“真实迁移”与“协议红利”“读出损失”分开。",
             size=16, color=WHITE)
    cards = [
        (0.70, "供给门", "预训练形成了什么可迁移信号", BLUE2),
        (4.63, "协议门", "哪些家族与组成相似性被测试集兑现", TEAL),
        (8.56, "读出门", "候选池与决策头能否访问这些信号", PURPLE),
    ]
    for x, title, body, color in cards:
        add_rect(s, x, 4.25, 3.55, 1.38, fill=color)
        add_text(s, x + 0.18, 4.42, 3.18, 0.34, title, size=19, bold=True, color=WHITE)
        add_text(s, x + 0.18, 4.88, 3.18, 0.56, body, size=13.5, color=WHITE)
    add_text(s, 0.70, 6.28, 11.8, 0.30, "RNA-Sc 受控模型家族 · 1M→650M · 家族分类 + 结构读出 + 供给干预", size=12.5, color="B9D2EA")
    add_text(s, 0.70, 6.78, 11.8, 0.26, "汇报人：刘存宇", size=11.5, color="B9D2EA")


def thesis_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "核心结论", "迁移分数是一个受门控的观测量", "论文只主张：在当前受控协议内，三个因素都能被单独干预并产生可区分结果。")
    gates = [
        (0.55, "01  供给门", "预训练形成真实信号", "trained > randinit / moment-matched\n增益不能由架构与低阶权重统计替代", BLUE, LIGHT_BLUE),
        (4.48, "02  协议门", "切分决定相似性可见性", "random−family 红利约 +0.355\nk-mer 基线即可重现大部分红利", TEAL, LIGHT_TEAL),
        (8.41, "03  读出门", "读出决定信号能否兑现", "pool-aware 训练 Δ=+0.0541\n95% CI [+0.0396, +0.0699]", PURPLE, LIGHT_PURPLE),
    ]
    for x, tag, title, body, accent, fill in gates:
        add_rect(s, x, 1.72, 3.75, 3.20, fill=fill)
        add_badge(s, x + 0.18, 1.90, tag, fill=accent, w=1.32)
        add_text(s, x + 0.18, 2.38, 3.36, 0.72, title, size=20, bold=True, color=accent)
        add_text(s, x + 0.18, 3.25, 3.36, 1.10, body, size=15, color=INK)
    for x in (4.22, 8.15):
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(2.85), Inches(0.34), Inches(0.50))
        ar.fill.solid(); ar.fill.fore_color.rgb = rgb("9AA8B6"); ar.line.fill.background()
    add_rect(s, 0.55, 5.25, 12.20, 1.18, fill=NAVY)
    add_text(s, 0.78, 5.43, 11.75, 0.36, "observed transfer = f(knowledge supply, readout access, evaluation protocol)", size=19, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.78, 5.90, 11.75, 0.28, "每个实验只改变一道门；结论必须写明 split、模型、层策略、重复单位与测试集。", size=12.5, color="C8D8E8", align=PP_ALIGN.CENTER)
    add_footer(s, idx)


def design_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "实验设计", "用四组受控比较拆开分数来源", "同一配方、同一任务、同一读出预算；先排除替代解释，再讨论机制。")
    add_card(s, 0.55, 1.62, 6.00, 2.18, "A. 规模与初始化对照", "1M / 10M / 30M / 100M / 300M / 650M\n trained、randinit、moment-matched 三臂\n回答：规模收益是否来自学习到的权重结构", BLUE, LIGHT_BLUE)
    add_card(s, 6.78, 1.62, 6.00, 2.18, "B. 家族 / 随机双世界", "cluster-isolated family split vs random split\n k-mer、LightGBM、CNN 组成基线\n回答：随机切分兑现了多少相似性红利", TEAL, LIGHT_TEAL)
    add_card(s, 0.55, 4.02, 6.00, 2.18, "C. 结构信号与读出诊断", "COV−CTRL、matched-prior pair-AUC、Partner-Oracle\n candidate recall / candidate-set oracle\n回答：信号不存在，还是普通读出访问失败", PURPLE, LIGHT_PURPLE)
    add_card(s, 6.78, 4.02, 6.00, 2.18, "D. 供给与读出干预", "语料替换、rRNA removal、预算与层锁定\n pool-aware vs mined-negative 训练目标\n回答：供给效应在哪里兑现，读出损失能否修复", ORANGE, LIGHT_ORANGE)
    add_text(s, 0.58, 6.48, 12.1, 0.34, "统计单位分开报告：training seed / probe seed / measurement repeat / sequence bootstrap。", size=12.5, bold=True, color=GRAY, align=PP_ALIGN.CENTER)
    add_footer(s, idx)


def q1_slide(prs, idx):
    s = new_slide(prs)
    data = joint_data()
    if data:
        q1 = data["q1_recovered_split"]
        means = {r["scale"]: r["mean"] for r in q1["scales"]}
        low_text = f"{means['1M']:.3f}→{means['100M']:.3f}"
        slope = q1["endpoints"]["slopes"]["30M->100M"]
        plateau_100_300 = q1["endpoints"]["slopes"]["100M->300M"]["delta"]
        plateau_300_650 = q1["endpoints"]["slopes"]["300M->650M"]["delta"]
        title = "recovered split 已形成统一三训练种子尺度曲线" if q1["unified_curve_pass"] else "recovered split 未通过统一尺度门"
        subtitle = "1M–100M 与 300M/650M 现在共享 recovered split；高尺度仍按 split-qualified extension 解读。"
        figure = JOINT_DIR / "fig_q1_recovered_split.png"
        note = f"30M→100M 斜率 {slope['delta']:+.4f}，t(2) 95% CI [{slope['ci95_t2'][0]:+.4f},{slope['ci95_t2'][1]:+.4f}]；100→300M {plateau_100_300:+.4f}，300→650M {plateau_300_650:+.4f}；统一曲线 pass={q1['unified_curve_pass']}。"
        fixed = q1.get("fixed_layer_sensitivity")
        if fixed:
            fixed_slope = fixed["paired_30M_to_100M"]
            note += f" 固定中层敏感性 {fixed_slope['delta']:+.4f}，CI [{fixed_slope['ci95_t2'][0]:+.4f},{fixed_slope['ci95_t2'][1]:+.4f}]。"
    else:
        low_text = "0.165→0.339"
        title = "规模收益是真实的，但必须分 split 报告"
        subtitle = "原始 split 的 1M–100M 与 recovered split 的 300M/650M 是两个 cohort，不能拼成一条统一因果曲线。"
        figure = FIG / "fig1d_3seed.png"
        note = "10M 下降是均值级现象（2/3 配对种子为负）；高尺度平台限于已测范围。"
    add_header(s, "结果 1 · 供给门", title, subtitle)
    add_picture_fit(s, figure, 0.45, 1.55, 8.25, 4.55)
    add_metric(s, 8.95, 1.62, 3.85, 1.38, low_text, "recovered：1M→100M" if data else "原始 split：1M→100M", "三训练种子 mean±SD", BLUE)
    add_metric(s, 8.95, 3.18, 3.85, 1.38, "0.353→0.364", "recovered：300M→650M", "split-qualified extension", TEAL, LIGHT_TEAL)
    add_card(s, 8.95, 4.74, 3.85, 1.42, "初始化对照", "trained−randinit：+0.059～+0.169\ntrained−moment-matched：+0.029～+0.147", PURPLE, LIGHT_PURPLE, title_size=15, body_size=12.5)
    add_text(s, 0.55, 6.28, 8.10, 0.58, note, size=11.5, color=GRAY)
    add_footer(s, idx)


def q3_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 2 · 协议门", "random-split 红利主要来自组成与家族可见性", "随机切分的高分不能直接解释为家族级泛化；预训练仍保留可分离的真实增量。")
    add_picture_fit(s, FIG / "fig2_q3_dualworld.png", 0.45, 1.52, 7.55, 5.10)
    add_metric(s, 8.28, 1.60, 4.50, 1.38, "+0.355", "k-mer 重现 random−family gap", "约覆盖 105% 的随机红利", TEAL, LIGHT_TEAL)
    add_metric(s, 8.28, 3.16, 4.50, 1.38, "11–18%", "初始化对照可解释的比例", "大部分红利来自协议可见性", BLUE)
    add_card(s, 8.28, 4.72, 4.50, 1.58, "结论", "random split 把组成/家族相似性兑现为分数。\nfamily split + 初始化对照才能识别真实迁移。", PURPLE, LIGHT_PURPLE, title_size=15, body_size=13)
    add_footer(s, idx)


def q4_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 3 · 供给 × 读出位置", "训练暴露与语料通道改变信号的可读位置", "锁定层后，P1 去 rRNA 与 10M 磨蚀保留；650M“回浅”对 seed/split 敏感。")
    add_picture_fit(s, FIG / "fig_q4_locked_layer.png", 0.48, 1.52, 12.35, 3.55)
    add_card(s, 0.55, 5.28, 3.90, 1.28, "P1 深移保留", "de-rRNA L27−L8 = +0.0625\n固定层比较支持语料主通道效应", TEAL, LIGHT_TEAL, title_size=14.5, body_size=12)
    add_card(s, 4.72, 5.28, 3.90, 1.28, "10M 磨蚀保留", "锁 L11：0.5B→1.9B Δ=−0.1398\nown-best Δ=−0.0818", ORANGE, LIGHT_ORANGE, title_size=14.5, body_size=12)
    add_card(s, 8.88, 5.28, 3.90, 1.28, "650M 回浅降级", "L24−L7：+0.0025 / +0.0468 / −0.0180\n只能写 layer-selection sensitivity", PURPLE, LIGHT_PURPLE, title_size=14.5, body_size=12)
    add_footer(s, idx)


def q4b_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 3b · 层位审计", "best-layer 是选择坐标，不是稳定模型属性", "650M 跨训练种子的最佳层从 L7 到 L25，但最佳 F1 的方差很小。")
    add_picture_fit(s, FIG / "fig3d_depth_recovered_multiseed.png", 0.48, 1.58, 8.25, 3.65)
    add_metric(s, 8.98, 1.65, 3.80, 1.35, "0.0092", "650M best-F1 SD", "三训练种子；层位坐标 SD=0.344", BLUE)
    add_metric(s, 8.98, 3.18, 3.80, 1.35, "0.0096", "650M 最好 6 层的 F1 全距", "顶部宽平使 argmax 易受噪声翻转", PURPLE, LIGHT_PURPLE)
    add_card(s, 0.55, 5.48, 12.20, 1.05, "写作与实验含义", "层迁移只作方向性证据；主效应使用 locked-layer、多层平均或预先固定的层策略。", TEAL, LIGHT_TEAL, title_size=15, body_size=13.5)
    add_footer(s, idx)


def q5_signal_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 4 · 结构信号", "结构相关信息存在，普通 probe 低分不能等同于知识缺失", "同域诊断支持 partner-dependent 信息存在；跨域与完整结构预测仍需单独限定。")
    add_picture_fit(s, FIG / "fig4_q5_readout_chain.png", 0.45, 1.52, 7.75, 4.95)
    add_metric(s, 8.45, 1.60, 4.33, 1.32, "+0.0957", "650M COV−CTRL（s17）", "5 个 measurement seeds 全为正", PURPLE, LIGHT_PURPLE)
    add_metric(s, 8.45, 3.08, 4.33, 1.32, "0.9524", "pair-AUC", "matched prior 0.922；净 +0.0304", TEAL, LIGHT_TEAL)
    add_metric(s, 8.45, 4.56, 4.33, 1.32, "≈0.998", "Partner-Oracle", "候选伙伴存在高质量结构信息", BLUE)
    add_text(s, 0.55, 6.58, 7.65, 0.28, "边界：这些结果证明“可检测的同域结构相关信号”，不证明完整跨域结构模型。", size=11.5, color=GRAY)
    add_footer(s, idx)


def q5_probe_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 4b · 同协议读出对照", "普通 probe 低估了冻结表征中可读出的结构信息", "corrected RiNALMo-giga：训练/校准/目标层统一为 [29,30,31,32]；历史错层数字已撤回。")
    add_picture_fit(s, FIG / "fig_giga_solver_heads_corrected.png", 0.48, 1.50, 12.35, 4.55)
    add_card(s, 0.55, 6.18, 3.90, 0.72, "K20+GC vs S2", "8/8 集；宏平均 +0.0621", GREEN, LIGHT_GREEN, title_size=13, body_size=11.5)
    add_card(s, 4.72, 6.18, 3.90, 0.72, "K20+GC vs naive", "8/8 集；宏平均 +0.0315", GREEN, LIGHT_GREEN, title_size=13, body_size=11.5)
    add_card(s, 8.88, 6.18, 3.90, 0.72, "MEA 主臂", "vs S2 5/8；CI 跨 0 → fail", RED, "F8E9E8", title_size=13, body_size=11.5)
    add_footer(s, idx)


def q5_causal_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 4c · 因果读出干预", "按推理候选池训练决策头，可以修复部分读出损失", "固定 650M s17 avg4、同一 900/100/test150 划分、三种子、validation-only 校准、test 一次。")
    add_picture_fit(s, FIG / "fig4d_solver_ladder.png", 0.45, 1.55, 8.15, 4.55)
    add_metric(s, 8.88, 1.62, 3.90, 1.38, "+0.0541", "pool-aware − mined-negative", "95% CI [+0.0396, +0.0699]", PURPLE, LIGHT_PURPLE)
    add_metric(s, 8.88, 3.18, 3.90, 1.38, "3/3", "种子方向一致", "P2.32 预注册六闸全过", GREEN, LIGHT_GREEN)
    add_card(s, 8.88, 4.74, 3.90, 1.42, "机制", "增益来自决策头训练分布与推理候选池匹配；cross-fit、网格、收敛均非主因。", TEAL, LIGHT_TEAL, title_size=15, body_size=12.5)
    add_text(s, 0.55, 6.30, 8.05, 0.40, "v15=0.6588；v16=0.6641 为数值最高，但 v16−v15 CI [−0.0062,+0.0178] 跨零。", size=12.2, bold=True, color=RED)
    add_footer(s, idx)


def gap_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 4d · 选择 gap", "剩余差距主要在候选评分与基础解码，而不是候选召回", "test150 与 8 集分解一致：决策层占主导，继续扩大候选池的预期收益有限。")
    add_picture_fit(s, FIG / "fig_solver_gap_decomposition.png", 0.48, 1.52, 12.35, 4.55)
    add_card(s, 0.55, 6.20, 3.90, 0.70, "召回损失", "test150 9.0% · 8 集 2.3%", TEAL, LIGHT_TEAL, title_size=13, body_size=11.5)
    add_card(s, 4.72, 6.20, 3.90, 0.70, "打分 / 基础解码", "test150 94.7% · 8 集 89.7%", PURPLE, LIGHT_PURPLE, title_size=13, body_size=11.5)
    add_card(s, 8.88, 6.20, 3.90, 0.70, "全局堆叠", "小幅正增益；不是主缺口", ORANGE, LIGHT_ORANGE, title_size=13, body_size=11.5)
    add_footer(s, idx)


def boundary_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "结果 5 · 泛化边界", "同域机制可复现，跨域绝对性能仍受表征与任务限制", "跨模型同域：4/4 CI>0；跨数据集相对普通 probe：8/8 改善；但 BPfold 仍整体领先。")
    add_picture_fit(s, FIG / "fig6_q7_crossmodel_generalize.png", 0.48, 1.52, 12.35, 4.10)
    add_card(s, 0.55, 5.82, 3.90, 0.98, "同域跨模型", "micro / mega / giga / NucleicBERT\nv15−baseline 4/4 CI 下界>0", GREEN, LIGHT_GREEN, title_size=14, body_size=11.5)
    add_card(s, 4.72, 5.82, 3.90, 0.98, "跨集相对增益", "K20+GC vs S2 / naive 均 8/8\n证明读出杠杆，不证明绝对 SOTA", TEAL, LIGHT_TEAL, title_size=14, body_size=11.5)
    add_card(s, 8.88, 5.82, 3.90, 0.98, "绝对性能边界", "BPfold 8 集均值 0.7917\nRNAfold 0.7078；本方 giga 0.6550", RED, "F8E9E8", title_size=14, body_size=11.5)
    add_footer(s, idx)


def q6_slide(prs, idx):
    s = new_slide(prs)
    data = joint_data()
    if data:
        q6 = data["q6_training_seed_budget"]
        seed_lines = [f"s{r['seed']} {r['locked_mean']:+.4f}±{r['locked_sd']:.4f}（{r['n_positive']}/{r['n_pairs']} 正）" for r in q6["per_seed"]]
        seed_lines += ["", f"三 seed 均值 {q6['mean']:+.4f}±{q6['sd']:.4f}", f"t(2) CI [{q6['mean_ci95_t2'][0]:+.4f},{q6['mean_ci95_t2'][1]:+.4f}]", f"因果门：{q6['causal_gate_pass']}"]
        subtitle = "30M 预算臂已完成三训练种子 locked-layer 重测；与 fixed-weight measurement repeats 分开报告。"
        figure = JOINT_DIR / "fig_q6_training_seed_budget.png"
        budget_title = "训练种子预算效应"
        budget_body = "\n".join(seed_lines)
        verdict = "预注册因果门通过，可保留预算门控措辞；仍不写最优预算定律。" if q6["causal_gate_pass"] else "预注册因果门未通过，预算因果措辞降级；只报告逐 seed 精确符号。"
    else:
        subtitle = "现有 locked-layer 结果以 fixed-weight measurement repeats 为主；30M 训练种子臂正在运行。"
        figure = FIG / "fig5_q6_supply_p237.png"
        budget_title = "locked-layer 预算效应"
        budget_body = "30M −3.31±2.15：0/10 正\n100M −2.46±3.90：探索\n300M +4.79±3.07：层选择敏感\n650M +3.60±3.58：CI 跨零"
        verdict = "可以写“尺度与通道依赖”。\n不能写最优预算定律、Chinchilla 定律或语料无条件优于参数。"
    add_header(s, "结果 6 · 供给门", "语料、预算与规模共同决定供给效应的方向与幅度", subtitle)
    add_picture_fit(s, figure, 0.45, 1.52, 8.10, 4.85)
    add_metric(s, 8.82, 1.60, 3.96, 1.32, "+7.93/+2.33/+0.63", "语料复刻：30M/100M/300M", "percentage points；随尺度衰减", TEAL, LIGHT_TEAL)
    add_card(s, 8.82, 3.10, 3.96, 1.55, budget_title, budget_body, PURPLE, LIGHT_PURPLE, title_size=14.5, body_size=11.5)
    add_card(s, 8.82, 4.83, 3.96, 1.55, "当前裁决", verdict, RED, "F8E9E8", title_size=14.5, body_size=12)
    add_footer(s, idx)


def cov_seed_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "加固 · COV 训练种子", "COV 方向跨训练种子为正，幅度对训练种子敏感", "s17 参考幅度较高；s29/s43 仍 5/5 为正，但低于 s17 的 ±2SD 区间。")
    add_picture_fit(s, FIG / "fig_cov_training_seeds.png", 0.48, 1.60, 7.95, 4.35)
    add_metric(s, 8.72, 1.65, 4.05, 1.32, "0.0937±0.0097", "s17 COV−CTRL", "5 measurement seeds", PURPLE, LIGHT_PURPLE)
    add_metric(s, 8.72, 3.15, 4.05, 1.32, "0.0611±0.0062", "s29 COV−CTRL", "95% CI [0.0535,0.0688]", TEAL, LIGHT_TEAL)
    add_metric(s, 8.72, 4.65, 4.05, 1.32, "0.0594±0.0102", "s43 COV−CTRL", "95% CI [0.0468,0.0721]", BLUE)
    add_rect(s, 0.55, 6.18, 12.20, 0.72, fill=LIGHT_ORANGE)
    add_text(s, 0.75, 6.30, 11.80, 0.44, "裁决：direction positive / magnitude seed-sensitive；不写 training-seed robust。", size=15, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
    add_footer(s, idx)


def status_slide(prs, idx):
    s = new_slide(prs)
    complete = joint_data() is not None
    add_header(s, "证据状态", "哪些结论已经成立，哪些仍需新训练" if not complete else "主线实验已闭合，剩余是投稿元数据与边界呈现", "主文只保留能支持机制、排除替代解释或定义边界的结果。")
    add_rect(s, 0.55, 1.62, 6.00, 4.95, fill=LIGHT_GREEN)
    add_text(s, 0.78, 1.82, 5.55, 0.38, "已成立 · 可写入主文", size=20, bold=True, color=GREEN)
    established = [
        "预训练形成真实但有限的家族级信号（trained / randinit / moment-matched）。",
        "random-split 红利主要由组成与家族可见性解释（k-mer +0.355）。",
        "同域结构相关信号可检测（COV、pair-AUC、Partner-Oracle）。",
        "pool-aware 训练分布在冻结表征下产生稳定因果增益（Δ+0.0541）。",
        "同域跨模型 4/4、跨集相对普通 probe 8/8，支持读出杠杆的可复现性。",
    ]
    if complete:
        established.append("recovered 1M–100M 三训练种子曲线与 30M 预算臂已按预注册裁决回填。")
    add_bullets(s, 0.80, 2.38, 5.48, 3.90, established, size=13.6 if complete else 14.2, bullet_color=GREEN, gap=7)
    add_rect(s, 6.78, 1.62, 6.00, 4.95, fill=LIGHT_ORANGE)
    add_text(s, 7.02, 1.82, 5.52, 0.38, "待闭合 · 决定预印本强度", size=20, bold=True, color=ORANGE)
    pending = [
        "作者、单位、ORCID、arXiv 账号与分类。",
        "数据发布政策、竞争利益、贡献声明与致谢。",
    ]
    if not complete:
        pending = [
            "recovered split 1M–100M 三训练种子重测（T-P2.82）：队列运行中。",
            "30M 2B/5.9B 三训练种子预算臂（T-P2.81）：与 Q1 共享 2B 权重。",
            "作者、单位、ORCID、arXiv 账号与分类。",
        ]
    add_bullets(s, 7.04, 2.38, 5.45, 3.90, pending, size=14.2, bullet_color=ORANGE, gap=8)
    add_footer(s, idx)


def timeline_slide(prs, idx):
    s = new_slide(prs)
    add_header(s, "一个月交付路径", "在训练继续运行时，把文稿与复现包同步收口", "目标：2027-01-20 前形成一版证据闭合、可投预印本的结果包。")
    stages = [
        (0.55, "第 1 周", "12.20–12.26", "主线与复现", "重写 PPT / 主文\n冻结数字与图注\n完成冻结产物复现闸", BLUE, LIGHT_BLUE),
        (3.68, "第 2–3 周", "12.27–01.09", "新训练回填", "Q1 recovered 1M–100M\nQ6 30M budget arm\n自动 probe + locked-layer", TEAL, LIGHT_TEAL),
        (6.81, "第 4 周", "01.10–01.16", "终稿与补材料", "主图/附录/数字断言\n逐序列 CI 与边界表\n代码、manifest、哈希", PURPLE, LIGHT_PURPLE),
        (9.94, "提交前", "01.17–01.20", "预印本包", "PDF / LaTeX / 补充材料\n复现实验脚本\n作者信息与投稿检查", ORANGE, LIGHT_ORANGE),
    ]
    for x, tag, date, title, body, accent, fill in stages:
        add_rect(s, x, 1.75, 2.85, 3.55, fill=fill)
        add_badge(s, x + 0.16, 1.92, tag, fill=accent, w=0.92)
        add_text(s, x + 0.16, 2.38, 2.52, 0.28, date, size=11.5, bold=True, color=GRAY)
        add_text(s, x + 0.16, 2.80, 2.52, 0.62, title, size=18, bold=True, color=accent)
        add_text(s, x + 0.16, 3.58, 2.52, 1.35, body, size=13.2, color=INK)
    if joint_data() is not None:
        queue_title = "训练与自动分析：15/15 唯一 run 已完成"
        queue_body = "T-P2.82 recovered-split probe、T-P2.81 三训练种子 budget arm 与联合分析均已落盘；结果已进入主图、主文和本 PPT。"
    else:
        queue_title = "当前训练队列"
        queue_body = "15 个唯一 run 正在自动排队；完成后运行 T-P2.82 probe、T-P2.81 配对分析与联合分析，再回填主图、主文和本 PPT。"
    add_card(s, 0.55, 5.62, 12.20, 1.00, queue_title, queue_body, BLUE, LIGHT_BLUE, title_size=15, body_size=13)
    add_footer(s, idx)


def next_slide(prs, idx):
    s = new_slide(prs)
    complete = joint_data() is not None
    if complete:
        add_header(s, "投稿前收口", "主线实验已闭合，进入可提交预印本打包", "只保留能改变论文裁决或提交完整性的收口项。")
        add_card(s, 0.55, 1.65, 3.90, 4.65, "1. 复现与发布", "主文、补充材料、主图与 PPT 同步\n发布 manifest 与 SHA256 双机核验\nGitHub HEAD 与论文 GIT_HEAD 对齐", BLUE, LIGHT_BLUE, title_size=19, body_size=14)
        add_card(s, 4.72, 1.65, 3.90, 4.65, "2. 投稿元数据", "作者列表、单位、ORCID\n通讯作者与邮箱\narXiv 账号、分类与数据发布政策", TEAL, LIGHT_TEAL, title_size=19, body_size=14)
        add_card(s, 8.88, 1.65, 3.90, 4.65, "3. 边界与声明", "竞争利益、贡献声明与致谢\n逐集专用模型边界表\n最终 PDF/LaTeX 提交检查", PURPLE, LIGHT_PURPLE, title_size=19, body_size=14)
        add_text(s, 0.58, 6.52, 12.05, 0.30, "提交前：冻结产物 → 数字断言 → PDF/PPT 哈希 → 29375 共享盘 → GitHub。", size=12.5, bold=True, color=GRAY, align=PP_ALIGN.CENTER)
    else:
        add_header(s, "下一步实验", "只补能改变论文裁决的实验", "停止无决策价值的 solver 细节堆叠；把算力用于闭合主结论与复现门。")
        add_card(s, 0.55, 1.65, 3.90, 4.65, "1. Q1 统一 split", "recovered 1M/10M/30M/100M × 3 seeds\n\n输出：统一 cohort 的规模曲线、30→100M 斜率 CI、100M 以上平台检验。\n\n改变裁决：能否把高尺度扩展写为同一 split 的连续证据。", BLUE, LIGHT_BLUE, title_size=19, body_size=14)
        add_card(s, 4.72, 1.65, 3.90, 4.65, "2. Q6 训练种子", "30M budget {2B,5.9B} × 3 seeds\n\n输出：selection/locked 半集配对效应、best-full 敏感性。\n\n改变裁决：预算效应是训练种子稳健，还是仅 fixed-weight 测量重复。", TEAL, LIGHT_TEAL, title_size=19, body_size=14)
        add_card(s, 8.88, 1.65, 3.90, 4.65, "3. 复现与边界", "LaTeX PDF 编译、逐集专用模型边界、作者与 arXiv 投稿信息。\n\n输出：可提交的预印本包与最终边界表。\n\n改变裁决：哪些数字可进入 headline，哪些只能作 exploratory。", PURPLE, LIGHT_PURPLE, title_size=19, body_size=14)
        add_text(s, 0.58, 6.52, 12.05, 0.30, "所有新实验：先冻结预注册 → 共享 NFS 落盘 → sha256 拉回 → 更新账本/图/PPT → GitHub。", size=12.5, bold=True, color=GRAY, align=PP_ALIGN.CENTER)
    add_footer(s, idx)


def summary_slide(prs, idx):
    s = new_slide(prs, NAVY)
    add_text(s, 0.60, 0.42, 12.0, 0.30, "总结", size=12, bold=True, color="B9D2EA")
    add_text(s, 0.60, 0.92, 12.1, 0.70, "把迁移分数拆成三个可干预的因素", size=32, bold=True, color=WHITE)
    items = [
        (0.70, "供给", "预训练产生了真实、可读但有限的信号。", BLUE2),
        (4.63, "协议", "random split 的大部分红利来自相似性可见性。", TEAL),
        (8.56, "读出", "候选池匹配的决策训练能恢复部分结构读出损失。", PURPLE),
    ]
    for x, title, body, color in items:
        add_rect(s, x, 2.05, 3.55, 2.30, fill=color)
        add_text(s, x + 0.20, 2.25, 3.15, 0.48, title, size=25, bold=True, color=WHITE)
        add_text(s, x + 0.20, 2.95, 3.15, 1.00, body, size=16, color=WHITE)
    add_rect(s, 0.70, 4.85, 11.90, 1.15, fill="1B4062")
    add_text(s, 0.95, 5.05, 11.40, 0.38, "论文贡献：一套能区分协议红利、知识供给与读出访问的评测和机制诊断框架。", size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.95, 5.55, 11.40, 0.28, "边界同样清楚：不宣称普适 scaling law、通用结构预测 SOTA 或跨域绝对优势。", size=12.8, color="C8D8E8", align=PP_ALIGN.CENTER)
    next_text = "接下来：完成投稿元数据、发布包双机核验与最终提交检查。" if joint_data() is not None else "接下来：等 Q1/Q6 训练收口，完成预印本主图、补充材料与复现包。"
    add_text(s, 0.70, 6.55, 11.90, 0.30, next_text, size=14, color="B9D2EA", align=PP_ALIGN.CENTER)
    add_footer(s, idx)


def reproduction_appendix(prs, idx):
    s = new_slide(prs)
    add_header(s, "附录 A1 · 复现闸", "冻结产物复现闸：1393/1393 项通过", "只消费已有 predictions 与 per-sequence F1 caches；不重训、不重新编码、不触碰 test 选参。")
    add_metric(s, 0.55, 1.70, 3.90, 1.45, "1393/1393", "检查通过", "v15/v16 + corrected giga", GREEN, LIGHT_GREEN)
    add_metric(s, 4.72, 1.70, 3.90, 1.45, "900", "v15/v16 预测行", "2 臂 × 3 seeds × 150 seq", BLUE)
    add_metric(s, 8.88, 1.70, 3.90, 1.45, "8×5×3", "giga 缓存矩阵", "8 datasets × 5 arms × 3 seeds", PURPLE, LIGHT_PURPLE)
    add_card(s, 0.55, 3.45, 6.00, 2.70, "已精确复算", "v15/v16 逐序列 macro-F1 / precision / recall\ncorrected giga 每集每臂均值、SD、宏平均\nv16−v15 与 K20+GC−baseline 配对 bootstrap\ntest150/TS0 零重叠与 giga 逐序列 CI\nval[:25] vs full-val 校准敏感性", GREEN, LIGHT_GREEN, title_size=17, body_size=13)
    add_card(s, 6.78, 3.45, 6.00, 2.70, "提交前外部检查", "LaTeX PDF 编译\n作者、单位、ORCID 与 arXiv 信息\n最终投稿许可与数据发布政策", ORANGE, LIGHT_ORANGE, title_size=17, body_size=13.5)
    add_text(s, 0.58, 6.45, 12.0, 0.30, "代码：p2/20261220/reproduction_gate.py · 报告：results_reproduction_gate/reproduction_gate.md · 精确提交见发布包 GIT_HEAD.txt", size=11.5, color=GRAY, align=PP_ALIGN.CENTER)
    add_footer(s, idx, appendix=True)


def giga_table_appendix(prs, idx):
    s = new_slide(prs)
    add_header(s, "附录 A2 · 逐集结果", "corrected giga：相对普通 probe 稳定，绝对性能受域限制", "数值为三种子宏平均 pair-F1；baseline/S2/naive 为普通读出，K20+GC 为机制驱动求解器。")
    summary = json.loads(GIGA_SUMMARY.read_text())
    rows, cols = 9, 6
    table = s.shapes.add_table(rows, cols, Inches(0.55), Inches(1.62), Inches(12.20), Inches(4.85)).table
    headers = ["Dataset", "baseline", "S2", "naive", "K20+GC", "MEA"]
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY)
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for r in p.runs:
                r.font.name = FONT; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = rgb(WHITE)
    labels = {
        "archiveii": "ArchiveII", "testsetb": "testsetB", "rfam_temporal": "Rfam-temp",
        "bprna_ts0": "bpRNA-TS0", "pdb_ts1": "PDB-TS1", "pdb_ts2": "PDB-TS2",
        "pdb_ts3": "PDB-TS3", "pdb_ts_hard": "PDB-TS-hard",
    }
    for i, ds in enumerate(DATASETS, 1):
        vals = [
            summary["datasets"][ds]["baseline_frozen"]["S2_bilinear_DP"]["solver_mean"],
            summary["datasets"][ds]["baseline_frozen"]["S2_bilinear_DP"]["probe_mean"],
            summary["datasets"][ds]["baseline_frozen"]["naive_pair_MLP"]["probe_mean"],
            summary["datasets"][ds]["K20+GC"]["S2_bilinear_DP"]["solver_mean"],
            summary["datasets"][ds]["K20+GC+MEA"]["S2_bilinear_DP"]["solver_mean"],
        ]
        table.cell(i, 0).text = labels[ds]
        for j, v in enumerate(vals, 1):
            table.cell(i, j).text = f"{v:.4f}"
        for j in range(cols):
            cell = table.cell(i, j)
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(WHITE if i % 2 else LIGHT)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.name = FONT; r.font.size = Pt(11.5); r.font.color.rgb = rgb(INK)
                    if j == 4: r.font.bold = True; r.font.color.rgb = rgb(GREEN)
                    if j == 5: r.font.color.rgb = rgb(RED)
    add_text(s, 0.58, 6.62, 12.0, 0.28, "K20+GC vs S2：8/8，宏平均 +0.0621 CI[+0.0472,+0.0766]；vs naive：8/8，+0.0315 CI[+0.0197,+0.0423]。", size=11.8, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
    add_footer(s, idx, appendix=True)


def dedicated_boundary_appendix(prs, idx):
    s = new_slide(prs)
    add_header(s, "附录 A2b · 专用模型逐集边界", "corrected giga 相对普通 probe 的增益不跨越专用模型绝对性能", "giga 为三种子均值；RNAfold 使用 MFE；BPfold 为外部专用模型。Δ 为描述性差值。")
    data = json.loads(DEDICATED_BOUNDARY.read_text())
    rows, cols = 9, 7
    table = s.shapes.add_table(rows, cols, Inches(0.55), Inches(1.62), Inches(12.20), Inches(4.85)).table
    headers = ["Dataset", "n", "Giga K20+GC", "RNAfold-MFE", "BPfold", "Δ vs RNAfold", "Δ vs BPfold"]
    for j, header in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = header
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY)
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for r in p.runs:
                r.font.name = FONT; r.font.size = Pt(10.5); r.font.bold = True; r.font.color.rgb = rgb(WHITE)
    for i, row in enumerate(data["per_dataset"], 1):
        values = [row["label"], str(row["n"]), f"{row['giga_k20_gc']:.4f}", f"{row['rnafold_mfe']:.4f}",
                  f"{row['bpfold']:.4f}", f"{row['giga_minus_rnafold']:+.4f}", f"{row['giga_minus_bpfold']:+.4f}"]
        for j, value in enumerate(values):
            cell = table.cell(i, j)
            cell.text = value
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(WHITE if i % 2 else LIGHT)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.name = FONT; r.font.size = Pt(10.5); r.font.color.rgb = rgb(INK)
                    if j == 2: r.font.bold = True; r.font.color.rgb = rgb(GREEN)
                    if j == 4: r.font.color.rgb = rgb(PURPLE)
                    if j in (5, 6): r.font.color.rgb = rgb(GREEN if row["giga_minus_rnafold" if j == 5 else "giga_minus_bpfold"] > 0 else RED)
    wins = data["wins"]
    add_text(s, 0.58, 6.62, 12.0, 0.28,
             f"宏平均：giga {data['macro_mean']['giga_k20_gc']:.4f}，RNAfold {data['macro_mean']['rnafold_mfe']:.4f}，BPfold {data['macro_mean']['bpfold']:.4f}；giga 超 RNAfold {wins['giga_over_rnafold']}/8，超 BPfold {wins['giga_over_bpfold']}/8。",
             size=11.5, bold=True, color=RED, align=PP_ALIGN.CENTER)
    add_footer(s, idx, appendix=True)


def calibration_appendix(prs, idx):
    s = new_slide(prs)
    add_header(s, "附录 A3 · 校准敏感性", "val[:25] 与全验证集校准：K20+GC test150", "同一 RiNALMo-giga 冻结头、同一 test150；仅改变校准使用的验证集大小。")
    if not CALIB_SUMMARY.exists():
        add_card(s, 0.55, 1.75, 12.20, 1.20, "状态：pending", "校准搜索正在 29874 并行运行；结果文件完成后自动回填本页。", ORANGE, LIGHT_ORANGE, title_size=18, body_size=14)
        add_footer(s, idx, appendix=True)
        return
    d = json.loads(CALIB_SUMMARY.read_text())
    agg = d["aggregate"]
    paired = d["paired_full_val_minus_val25_K20"]
    add_metric(s, 0.55, 1.70, 3.90, 1.45, f"{agg['K20+GC_val25']['mean']:.4f}", "K20+GC · val[:25]", "三种子 mean±SD", BLUE)
    add_metric(s, 4.72, 1.70, 3.90, 1.45, f"{agg['K20+GC_full_val']['mean']:.4f}", "K20+GC · full val", "三种子 mean±SD", PURPLE, LIGHT_PURPLE)
    add_metric(s, 8.88, 1.70, 3.90, 1.45, f"{paired['mean_of_seed_means']:+.4f}", "full val − val[:25]", "三种子种子均值差", TEAL, LIGHT_TEAL)
    rows = []
    for seed in ("2701", "2702", "2703"):
        x = d["seeds"][seed]
        p = x["paired_full_val_minus_val25_K20"]
        rows.append((seed, f"{x['test150']['K20+GC_val25']['f1']:.4f}", f"{x['test150']['K20+GC_full_val']['f1']:.4f}", f"{p['mean']:+.4f}", f"[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}]"))
    table = s.shapes.add_table(4, 5, Inches(0.75), Inches(3.55), Inches(11.80), Inches(2.10)).table
    headers = ["Seed", "val[:25] F1", "full-val F1", "Δ", "paired 95% CI"]
    for j, h in enumerate(headers):
        cell = table.cell(0, j); cell.text = h; cell.fill.solid(); cell.fill.fore_color.rgb = rgb(NAVY)
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for r in p.runs:
                r.font.name = FONT; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = rgb(WHITE)
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row):
            cell = table.cell(i, j); cell.text = value; cell.fill.solid(); cell.fill.fore_color.rgb = rgb(WHITE if i % 2 else LIGHT)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.name = FONT; r.font.size = Pt(12); r.font.color.rgb = rgb(INK)
    add_text(s, 0.75, 5.95, 11.80, 0.50, "解读以数值与区间为准；若 Δ 的区间跨零，则 val[:25] 与全 val 未确立独立差异。", size=13, color=GRAY, align=PP_ALIGN.CENTER)
    add_footer(s, idx, appendix=True)


def provenance_appendix(prs, idx):
    s = new_slide(prs)
    add_header(s, "附录 A4 · 产物与纪律", "结果、代码与呈现文件都已固化", "每个任务结束后：共享 NFS → sha256 → 本地账本 → 三处镜像 → GitHub。")
    add_card(s, 0.55, 1.65, 6.00, 2.20, "结果权威路径", "NFS：/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/\n本地镜像：补证_P2_20261125/results/ 与 p2/2026121x/\n最终产物在 29375 共享盘可见。", BLUE, LIGHT_BLUE, title_size=17, body_size=13.5)
    add_card(s, 6.78, 1.65, 6.00, 2.20, "代码权威路径", "GitHub：Cunyu-Liu/RNA-scaling\n活跃本地仓：backup_mirror/code_git_p228_sync\n推送端口：ssh.github.com:443", TEAL, LIGHT_TEAL, title_size=17, body_size=13.5)
    add_card(s, 0.55, 4.10, 6.00, 2.20, "本次新增", "冻结产物复现闸脚本与报告\nPPT 主线重构版构建脚本\n主文数字/图注/边界表述同步", PURPLE, LIGHT_PURPLE, title_size=17, body_size=13.5)
    add_card(s, 6.78, 4.10, 6.00, 2.20, "明确保留的边界", "recovered split 不与 original split 合并\nv16 仅数值最高；不写显著突破\nsolver 不作跨域 SOTA 宣称", ORANGE, LIGHT_ORANGE, title_size=17, body_size=13.5)
    add_footer(s, idx, appendix=True)


def build():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    title_slide(prs)
    thesis_slide(prs, 2)
    design_slide(prs, 3)
    q1_slide(prs, 4)
    q3_slide(prs, 5)
    q4_slide(prs, 6)
    q4b_slide(prs, 7)
    q5_signal_slide(prs, 8)
    q5_probe_slide(prs, 9)
    q5_causal_slide(prs, 10)
    gap_slide(prs, 11)
    boundary_slide(prs, 12)
    q6_slide(prs, 13)
    cov_seed_slide(prs, 14)
    status_slide(prs, 15)
    timeline_slide(prs, 16)
    next_slide(prs, 17)
    summary_slide(prs, 18)
    reproduction_appendix(prs, 19)
    giga_table_appendix(prs, 20)
    dedicated_boundary_appendix(prs, 21)
    calibration_appendix(prs, 22)
    provenance_appendix(prs, 23)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = OUTDIR / f"规模的两道门_组会汇报_20261127_before_mainline_{stamp}.pptx"
        shutil.copy2(TARGET, backup)
        print(f"BACKUP {backup}")
    prs.save(TARGET)
    prs.save(REPO_OUT)
    shutil.copy2(REPO_OUT, NAMED_OUT)
    print(f"SAVED {TARGET}")
    print(f"SAVED {REPO_OUT}")
    print(f"SAVED {NAMED_OUT}")
    print(f"SLIDES {len(prs.slides)}")


if __name__ == "__main__":
    build()
