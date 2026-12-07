#!/usr/bin/env python3
"""Finalize solver v8: regenerate fig4d and update only PPT slide 11."""
import json
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Pt

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_26_solver_v8/solver_v8_calibration.json"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3B, 0x63)
INK = RGBColor(0x33, 0x33, 0x33)


def style_run(run, size, bold=False, color=INK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = FONT
    run.font.color.rgb = color


def main():
    d = json.loads(SRC.read_text())
    v8 = d["test150"]["v8_k10"]
    v8_all = d["test150"]["v8_all_candidates"]
    v7 = d["test150"]["v7_armB_reproduced"]
    subprocess.run([sys.executable, str(ROOT / "figs_v6/fig4d_solver_comparison.py")], check=True)

    prs = Presentation(str(PPT))
    target = None
    for slide in prs.slides:
        if any(sh.has_text_frame and "配对求解器对照" in sh.text_frame.text for sh in slide.shapes):
            target = slide
            break
    if target is None:
        raise RuntimeError("solver slide not found")

    for sh in list(target.shapes):
        if sh.shape_type == 13:
            left, top, width, height = sh.left, sh.top, sh.width, sh.height
            sh._element.getparent().remove(sh._element)
            target.shapes.add_picture(str(ROOT / "figs_v6/fig4d_solver_comparison.png"), left, top, width, height)
            break

    for sh in target.shapes:
        if not (sh.has_text_frame and sh.text_frame.text.strip().startswith("(S0/S1)")):
            continue
        tf = sh.text_frame
        oracle = next((p for p in tf.paragraphs if p.text.startswith("(Oracle)")), None)
        if oracle is not None and len(oracle.runs) >= 2:
            oracle.runs[1].text = "知识在联合表征与前向计算；候选集 Oracle 0.930 远高于实际 0.548→剩余瓶颈在决策层。"
        v7p = next((p for p in tf.paragraphs if p.text.startswith("(V7)")), None)
        if v7p is not None and len(v7p.runs) >= 2:
            v7p.runs[1].text = "test150：纯联合0.546 / +软互补0.547；val早停ep6训到收敛，难负例+val校准阈值。"
        v8p = next((p for p in tf.paragraphs if p.text.startswith("(V8)")), None)
        if v8p is None:
            v8p = tf.add_paragraph()
            v8p.space_after = Pt(6)
            rh = v8p.add_run(); rh.text = "(V8) 决策校准 SOTA  "; style_run(rh, 12, True, NAVY)
            rb = v8p.add_run(); style_run(rb, 10.5, False, INK)
        else:
            rb = v8p.runs[-1]
        rb.text = (f"test150 K=10：{v8['f1']:.3f}（precision {v8['precision']:.3f} / recall {v8['recall']:.3f}），"
                   f"全候选{v8_all['f1']:.3f}；温度+长度/距离分层阈值只在val拟合→超v7 +{d['test150']['delta_vs_v7_k10']:.4f}。")
        break
    prs.save(str(PPT))
    print("PPT11_V8_UPDATED", v8["f1"], v8_all["f1"], d["test150"]["delta_vs_v7_k10"])


if __name__ == "__main__":
    main()
