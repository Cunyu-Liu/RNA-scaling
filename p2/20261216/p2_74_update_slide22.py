#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.74 就地更新 PPT 第 22 页：固定 RiNALMo-giga，比不同求解器头（跨数据集零样本）。

替换标题、图片（语义配色 fig_giga_solver_heads.png）、右侧叙事文本；微软雅黑、正文1.5倍行距。
备份原 PPT。不触碰其他页内容。
用法：python p2_74_update_slide22.py <pptx> <fig_png>
"""
import shutil
import sys
import time
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

TITLE = "补充 · 固定 RiNALMo-giga：不同求解器读出跨数据集对比（零样本）"
VERDICT = (
    "固定同一个背骨 RiNALMo-giga 冻结表征：结构信息已经在表征里，但要设计求解器才能读出来。\n"
    "· baseline（冻结老师 pointwise）：8 集平均 F1 0.3713——信息在，但读不出。\n"
    "· +候选池供给 K10 +GC 堆叠：0.5643；+K20 高召回池：0.5863。\n"
    "· +MEA 期望精度解码：0.5895（ArchiveII 0.7412、PDB-TS1 0.5881、TS2 0.6862、TS3 0.5438 最佳）。\n"
    "· K20+GC 在 testsetB 0.5222、Rfam-temp 0.7444、bpRNA-TS0 0.4629、PDB-TSHard 0.5165 最佳。\n"
    "结论：同一 giga 表征下，求解器设计（候选池×读出×序列依赖堆叠×解码）带来 0.371→0.590 的跨数据集提升；逐数据集最佳臂 4:4（K20+GC vs K20+GC+MEA）。\n"
    "协议：零样本（不重训/不重校准，校准参数来自 bpRNA val），3 种子均值±SD，指标=逐序列 pair-F1 宏平均；数值回溯结果 JSON。"
)


def main():
    pptx = sys.argv[1]
    fig = sys.argv[2]
    bak = pptx.replace(".pptx", f"_before_headtohead_ppt_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy(pptx, bak)
    p = Presentation(pptx)
    s = p.slides[-1]  # slide 22 (last)
    # locate title/picture/textbox
    title_sh = None; pic_sh = None; txt_sh = None
    for sh in s.shapes:
        if sh.has_text_frame and "跨数据集" in sh.text_frame.text and title_sh is None and sh.top < Inches(1.0):
            title_sh = sh
        elif sh.shape_type == 13:
            pic_sh = sh
        elif sh.has_text_frame and ("结构信息" in sh.text_frame.text or "pair-F1" in sh.text_frame.text or "最佳求解器" in sh.text_frame.text):
            txt_sh = sh
    if title_sh is None:
        title_sh = s.shapes[0]
    # title
    tf = title_sh.text_frame
    tf.text = TITLE
    for para in tf.paragraphs:
        for r in para.runs:
            r.font.name = "Microsoft YaHei"; r.font.size = Pt(22); r.font.bold = True
            r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
    # replace picture
    if pic_sh is not None:
        L, T = pic_sh.left, pic_sh.top
        W = pic_sh.width
        pic_sh._element.getparent().remove(pic_sh._element)
    else:
        L, T, W = Inches(0.45), Inches(1.35), Inches(8.4)
    # width 8.4", keep aspect by giving width; height auto via height=None not supported -> compute from image
    from PIL import Image
    im = Image.open(fig); ar = im.height / im.width
    pic = s.shapes.add_picture(fig, L, T, width=W)
    pic.top = Inches(1.45)
    pic.left = Inches(0.45)
    pic.width = Inches(8.35)
    pic.height = Inches(8.35 * ar)
    # text box on right
    if txt_sh is None:
        txt_sh = s.shapes.add_textbox(Inches(8.95), Inches(1.35), Inches(3.95), Inches(5.8))
    else:
        txt_sh.left = Inches(8.95); txt_sh.top = Inches(1.35); txt_sh.width = Inches(3.95); txt_sh.height = Inches(5.8)
    ttf = txt_sh.text_frame
    ttf.word_wrap = True
    ttf.text = VERDICT
    for para in ttf.paragraphs:
        para.line_spacing = 1.5
        para.alignment = PP_ALIGN.LEFT
        for r in para.runs:
            r.font.name = "Microsoft YaHei"; r.font.size = Pt(11); r.font.color.rgb = RGBColor(0x22, 0x2B, 0x38)
            r.font.bold = False
    p.save(pptx)
    print(f"slide22 updated; slides={len(p.slides)}; backup={bak}")


if __name__ == "__main__":
    main()