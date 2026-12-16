#!/usr/bin/env python3
from __future__ import annotations

"""T-P2.75 PPT 全局格式：正文 1.5 倍行距 + 微软雅黑。标题/大字号(>=20pt)不动行距。
备份原 PPT。用法：python p2_75_ppt_format.py <pptx> [--backup]
"""
import shutil
import sys
import time

from pptx import Presentation
from pptx.util import Pt


def main():
    pptx = sys.argv[1]
    bak = pptx.replace(".pptx", f"_before_fmt_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy(pptx, bak)
    p = Presentation(pptx)
    n_body = 0; n_font = 0
    for si, s in enumerate(p.slides, 1):
        for sh in s.shapes:
            if not sh.has_text_frame:
                continue
            for para in sh.text_frame.paragraphs:
                sizes = [r.font.size.pt for r in para.runs if r.font.size is not None]
                maxsz = max(sizes) if sizes else 0
                for r in para.runs:
                    if r.font.name is None:
                        r.font.name = "Microsoft YaHei"; n_font += 1
                if maxsz and maxsz < 20:
                    if para.line_spacing != 1.5:
                        para.line_spacing = 1.5; n_body += 1
                elif 0 < maxsz < 20:
                    para.line_spacing = 1.5; n_body += 1
    p.save(pptx)
    print(f"format applied: body_paras_1.5={n_body} font_set={n_font} slides={len(p.slides)} backup={bak}")


if __name__ == "__main__":
    main()