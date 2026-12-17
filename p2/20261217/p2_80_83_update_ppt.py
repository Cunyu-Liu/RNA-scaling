from __future__ import annotations

import shutil
import time
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[4]
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = ROOT / "figs_v6/fig_solver_gap_decomposition.png"
BLUE = RGBColor(15, 77, 146)
DARK = RGBColor(39, 39, 39)
GREY = RGBColor(118, 118, 118)
RED = RGBColor(182, 67, 66)
TEAL = RGBColor(66, 148, 158)


def style(tf, size=11, color=DARK, bold=False, spacing=1.2):
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for p in tf.paragraphs:
        p.line_spacing = spacing
        p.space_after = Pt(4)
        for run in p.runs:
            run.font.name = "微软雅黑"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color


def title(slide, text):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.0), Inches(0.55))
    box.text = text
    style(box.text_frame, 24, BLUE, True)


def footer(slide, page):
    box = slide.shapes.add_textbox(Inches(11.9), Inches(7.05), Inches(0.8), Inches(0.25))
    box.text = str(page)
    box.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    style(box.text_frame, 9, GREY)


def main():
    backup = PPT.with_name(f"{PPT.stem}_before_q5gap_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy2(PPT, backup)
    prs = Presentation(PPT)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title(slide, "补充 · Q5 口径审计：~0.54 地板下的 per-token F1 信息量有限")
    rows = [
        ("Raw per-token F1", "0.5562"),
        ("Randinit F1", "0.5356"),
        ("Random-rotation F1", "0.5478"),
        ("Empirical floor", "0.5417"),
        ("De-floor F1", "0.0316"),
        ("Majority-class floor", "0.5585"),
        ("De-floor (majority)", "−0.0051"),
    ]
    table = slide.shapes.add_table(len(rows) + 1, 2, Inches(0.65), Inches(1.45), Inches(6.0), Inches(3.9)).table
    table.columns[0].width = Inches(4.2); table.columns[1].width = Inches(1.8)
    table.cell(0, 0).text = "Metric"; table.cell(0, 1).text = "Value"
    for i, (name, value) in enumerate(rows, 1):
        table.cell(i, 0).text = name; table.cell(i, 1).text = value
    for r in range(len(rows) + 1):
        for c in range(2):
            style(table.cell(r, c).text_frame, 12, DARK, r == 0)
    body = slide.shapes.add_textbox(Inches(7.05), Inches(1.45), Inches(5.75), Inches(4.6))
    body.text = (
        "随机旋转不分离\n"
        "trained 0.5562 ≈ rotation 0.5478 ≈ randinit 0.5356 → 该 per-token 协议判别力有限。\n\n"
        "Pair-level 证据\n"
        "AUC 0.9524 vs 匹配先验 0.922，净 +0.0304；应作为结构信息的主口径。\n\n"
        "Solver benchmark\n"
        "同协议 S2 0.5349 → v16 0.6641（+0.129）。~0.64 是 naive-probe ceiling，不是 solver 硬上限。"
    )
    style(body.text_frame, 12, DARK)
    takeaway = slide.shapes.add_textbox(Inches(0.65), Inches(6.15), Inches(12.0), Inches(0.65))
    takeaway.text = "结论：报告 raw / de-floor / AUC 三口径；主结构主张使用 pair AUC 扣先验与机制驱动求解器。"
    style(takeaway.text_frame, 13, RED, True)
    footer(slide, 24)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title(slide, "补充 · 求解器选择 gap：94.7% 来自打分/基础解码")
    slide.shapes.add_picture(str(FIG), Inches(0.45), Inches(1.45), width=Inches(8.35))
    body = slide.shapes.add_textbox(Inches(8.95), Inches(1.40), Inches(3.95), Inches(5.45))
    body.text = (
        "Eligible oracle：0.9904\n"
        "K20 candidate oracle：0.9611\n"
        "recall loss 0.0293（9.0%）\n\n"
        "No-stack FT20F：0.6522\n"
        "scoring/basic decode loss 0.3089（94.7%）\n\n"
        "Stacked v16：0.6641\n"
        "global stacking gain +0.0119\n\n"
        "下一步\n"
        "优先 hard-negative / listwise / 迭代重打分；候选扩容为次要。"
    )
    style(body.text_frame, 11, DARK)
    takeaway = slide.shapes.add_textbox(Inches(0.65), Inches(6.35), Inches(12.0), Inches(0.55))
    takeaway.text = "结论：选择 gap 的主杠杆是读出判别与决策训练，继续扩大候选池的预期收益有限。"
    style(takeaway.text_frame, 13, RED, True)
    footer(slide, 25)

    prs.save(PPT)
    print("PPT_Q5_GAP_OK", backup)
    print("SLIDES", len(Presentation(PPT).slides))


if __name__ == "__main__":
    main()
