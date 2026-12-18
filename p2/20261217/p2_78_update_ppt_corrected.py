from __future__ import annotations

import shutil
import time
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[4]
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = ROOT / "figs_v6/fig_giga_solver_heads_corrected.png"
BLUE = RGBColor(15, 77, 146); DARK = RGBColor(39, 39, 39); RED = RGBColor(182, 67, 66)


def style(tf, size=11, color=DARK, bold=False):
    tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP
    for p in tf.paragraphs:
        p.line_spacing = 1.2; p.space_after = Pt(4)
        for run in p.runs:
            run.font.name = "微软雅黑"; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color


def main():
    backup = PPT.with_name(f"{PPT.stem}_before_giga_corrected_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy2(PPT, backup)
    prs = Presentation(PPT)
    slide = prs.slides[21]
    for shape in list(slide.shapes):
        if shape.shape_type == 13:
            shape._element.getparent().remove(shape._element)
        elif hasattr(shape, "text") and shape.text.startswith("补充 · 固定 RiNALMo-giga"):
            shape.text = "补充 · 固定 RiNALMo-giga：一致层修正后的求解器头对头"
            style(shape.text_frame, 24, BLUE, True)
        elif hasattr(shape, "text") and shape.text.startswith("固定同一个背骨"):
            shape.text = (
                "一致层修正\n训练/校准/目标均使用 [29,30,31,32]。\n\n"
                "普通 probe\nbaseline 0.6071；S2 0.5928；naive pair-MLP 0.6235。\n\n"
                "机制驱动求解器\nK10+GC 0.6436；K20+GC 0.6550。K20+GC 对 S2 与 naive 均 8/8 胜。\n\n"
                "主臂 MEA\nK20+GC+MEA 0.6124，预注册主对比 fail；MEA 不作为 corrected 主臂。\n\n"
                "历史数字\n0.3713→0.5895 因层错配 superseded。"
            )
            style(shape.text_frame, 10.5, DARK)
    slide.shapes.add_picture(str(FIG), Inches(0.45), Inches(1.45), width=Inches(8.35))
    takeaway = slide.shapes.add_textbox(Inches(0.65), Inches(6.35), Inches(12.0), Inches(0.55))
    takeaway.text = "结论：K20+GC 在同协议下稳定高于普通 probe；跨集宏平均增益 +0.0621（vs S2）/ +0.0315（vs naive）。"
    style(takeaway.text_frame, 13, RED, True)
    prs.save(PPT)
    print("PPT_GIGA_CORRECTED_OK", backup)


if __name__ == "__main__":
    main()
