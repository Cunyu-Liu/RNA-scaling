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
FIG = ROOT / "figs_v6/fig_cov_training_seeds.png"
BLUE = RGBColor(15, 77, 146); DARK = RGBColor(39, 39, 39); GREY = RGBColor(118, 118, 118); RED = RGBColor(182, 67, 66)


def style(tf, size=11, color=DARK, bold=False):
    tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP
    for p in tf.paragraphs:
        p.line_spacing = 1.2; p.space_after = Pt(4)
        for run in p.runs:
            run.font.name = "微软雅黑"; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color


def main():
    backup = PPT.with_name(f"{PPT.stem}_before_cov3seed_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy2(PPT, backup)
    prs = Presentation(PPT)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.0), Inches(0.55))
    title.text = "补充 · Q5 COV 训练种子重复：方向为正，幅度不稳健"
    style(title.text_frame, 24, BLUE, True)
    slide.shapes.add_picture(str(FIG), Inches(0.55), Inches(1.45), width=Inches(7.6))
    body = slide.shapes.add_textbox(Inches(8.55), Inches(1.45), Inches(4.35), Inches(4.9))
    body.text = (
        "s17 参考\n0.093702±0.009691（5 measurement seeds）\n\n"
        "s29\n0.061122±0.006153；t(4) 95% CI [0.053482,0.068761]\n\n"
        "s43\n0.059440±0.010213；95% CI [0.046759,0.072120]\n\n"
        "裁决\n三者均 5/5 正，但 s29/s43 均值低于 s17±2SD → training-seed robust=false。\n\n"
        "Randinit\nmean 0.0000397；max 0.0000796。"
    )
    style(body.text_frame, 11, DARK)
    takeaway = slide.shapes.add_textbox(Inches(0.65), Inches(6.35), Inches(12.0), Inches(0.55))
    takeaway.text = "论文写法：COV 方向跨训练种子为正；幅度对训练种子敏感，不能写 training-seed robust。"
    style(takeaway.text_frame, 13, RED, True)
    footer = slide.shapes.add_textbox(Inches(11.9), Inches(7.05), Inches(0.8), Inches(0.25))
    footer.text = "26"; footer.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    style(footer.text_frame, 9, GREY)
    prs.save(PPT)
    print("PPT_COV_3SEED_OK", backup, len(Presentation(PPT).slides))


if __name__ == "__main__":
    main()
