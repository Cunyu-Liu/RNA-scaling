#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.65 G7：PPT 新增"求解器跨数据集泛化"页（嵌 G6 热力图 + 裁决）。

可重跑（幂等）：若已存在标题含"求解器跨数据集泛化"的页则先删除再重建（giga 落地后更新图重跑）。
备份原 PPT。新增页置于末页之后。渲染核验由调用方 soffice+pdftotext 执行。
用法：python p2_65_ppt_generalization.py <pptx> <fig_png> <table_md>
"""
import sys
import shutil
import time
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

TITLE_KEY = "求解器跨数据集泛化"


def main():
    pptx, fig, table_md = sys.argv[1], sys.argv[2], sys.argv[3]
    bak = pptx.replace(".pptx", f"_before_gen_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy(pptx, bak)
    p = Presentation(pptx)
    # 幂等：删除已有泛化页
    xml_slides = p.slides._sldIdLst
    for idx, slide in enumerate(list(p.slides)):
        if any(sh.has_text_frame and TITLE_KEY in sh.text_frame.text for sh in slide.shapes):
            xml_slides.remove(xml_slides[idx])
            break
    blank = p.slide_layouts[6]
    s = p.slides.add_slide(blank)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.6))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "补充 · 求解器跨数据集泛化（零样本）vs 专用热力学 baseline"
    r.font.size = Pt(24); r.font.bold = True; r.font.name = "Microsoft YaHei"; r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
    if Path(fig).exists():
        s.shapes.add_picture(fig, Inches(0.4), Inches(1.1), width=Inches(8.6))
    # 裁决文本（右栏）
    verdict = ("pair-F1，3 种子均值；零样本=目标集不重训/不重校准。\n\n"
               "最佳求解器（RiNALMo-giga 冻结+K20+GC堆叠）在 ArchiveII 3 种子均值 0.7016 > RNAfold 0.6796"
               "（+0.022，种子 SD0.065 波动大需谨慎）。其余独立集仍不及 RNAfold"
               "（Rfam-temp -0.082、PDB -0.10~-0.17、TS0 -0.054），但全面远优于 RNA-Sc-650M（大集 +0.03~+0.13）。\n\n"
               "诚实结论：求解器能否超专用热力学模型是数据集依赖的——ArchiveII 均值超，其余接近/不及；"
               "小 PDB 集（19-63 条）RNA-Sc v16 略胜 giga frozen（FT 在小集更有效），大集 giga 全面更强。"
               "giga 强表征+K20+GC堆叠是跨域上限的正确路径，但不宣称通用 SOTA。\n\n"
               "cohort：test150†同域参考；bpRNA-TS0‡与 test150 零序列重叠（另一处理、更长，准独立）；其余独立。")
    vb = s.shapes.add_textbox(Inches(9.2), Inches(1.1), Inches(3.9), Inches(5.9))
    tf = vb.text_frame; tf.word_wrap = True
    rr = tf.paragraphs[0].add_run(); rr.text = verdict
    rr.font.size = Pt(12); rr.font.name = "Microsoft YaHei"; rr.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    p.save(pptx)
    print(f"G7 generalization slide added; total slides={len(p.slides)}; backup={bak}")


if __name__ == "__main__":
    main()