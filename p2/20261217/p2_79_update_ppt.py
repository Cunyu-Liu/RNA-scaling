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
FIG = ROOT / "figs_v6/fig_q4_locked_layer.png"
BLUE = RGBColor(15, 77, 146)
DARK = RGBColor(39, 39, 39)
GREY = RGBColor(118, 118, 118)
RED = RGBColor(182, 67, 66)


def style_text(tf, size=12, color=DARK, bold=False):
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for p in tf.paragraphs:
        p.line_spacing = 1.5
        p.space_after = Pt(4)
        for run in p.runs:
            run.font.name = "微软雅黑"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color


def main():
    backup = PPT.with_name(f"{PPT.stem}_before_q4locked_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy2(PPT, backup)
    prs = Presentation(PPT)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    title = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.0), Inches(0.55))
    title.text = "补充 · Q4 locked-layer 重分析：哪些层位结论稳健？"
    style_text(title.text_frame, 24, BLUE, True)

    slide.shapes.add_picture(str(FIG), Inches(0.45), Inches(1.35), width=Inches(8.35))

    body = slide.shapes.add_textbox(Inches(8.95), Inches(1.35), Inches(3.95), Inches(5.55))
    body.text = (
        "跨种子锁层：650M LOSO 运输损失 0.0114/0.0243/0.0180（均值 0.0105）；300M 均值 0.0097。\n"
        "650M 回浅：固定 L24−L7 = +0.0025/+0.0468/−0.0180（2/3 深向）；原 split s17 L8−L27 = +0.0189 → seed/split 敏感。\n"
        "P1 深移保留：de-rRNA L27 0.4585 vs L8 0.3960，Δ +0.0625。\n"
        "10M 磨蚀保留：锁 L11 后 0.5B→1.9B Δ −0.1398（own-best −0.0818）。\n"
        "边界：样本 split-half 因缺逐样本预测不可执行；主文是否降级待用户拍板。"
    )
    style_text(body.text_frame, 10.5, DARK, False)
    for p in body.text_frame.paragraphs:
        p.line_spacing = 1.2
        p.space_after = Pt(5)

    takeaway = slide.shapes.add_textbox(Inches(0.6), Inches(6.35), Inches(12.1), Inches(0.55))
    takeaway.text = "结论：P1 与 10M 是稳健干预；650M“回浅”应写为层选择敏感，不能当作稳定模型属性。"
    style_text(takeaway.text_frame, 13, RED, True)

    footer = slide.shapes.add_textbox(Inches(11.9), Inches(7.05), Inches(0.8), Inches(0.25))
    footer.text = "23"
    footer.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    style_text(footer.text_frame, 9, GREY, False)

    prs.save(PPT)
    print("PPT_Q4_LOCKED_OK", backup)
    print("SLIDES", len(Presentation(PPT).slides))


if __name__ == "__main__":
    main()
