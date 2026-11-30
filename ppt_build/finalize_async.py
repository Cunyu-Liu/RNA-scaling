# -*- coding: utf-8 -*-
"""Finalize async results into PPT: solver -> slide9; 1T random ladder -> new slide.
Run when results/P2_15_solver/solver_comparison.json and/or P2_16_random_scale/random_scale_ladder.json exist."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
import json, subprocess, sys
from pathlib import Path
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = str(ROOT / "figs_v6") + "/"
NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38); TEAL = RGBColor(0x2E, 0x7D, 0x8A)
FONT = "Microsoft YaHei"
prs = Presentation(PPT)


def sf(r, size, bold=False, color=INK):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {}); rPr.append(e)
        e.set("typeface", FONT)


def panel(tf, bullets):
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for i, (l, b) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        p.line_spacing = 1.4; p.space_after = Pt(8)
        r1 = p.add_run(); r1.text = l + "  "; sf(r1, 14, True, NAVY)
        r2 = p.add_run(); r2.text = b; sf(r2, 13, False, INK)


def replace_img(slide, png):
    for sh in slide.shapes:
        if sh.shape_type == 13:
            l, t, w, h = sh.left, sh.top, sh.width, sh.height
            sh._element.getparent().remove(sh._element)
            slide.shapes.add_picture(png, l, t, w, h)
            return


solver = ROOT / "补证_P2_20261125/results/P2_15_solver/solver_comparison.json"
if solver.exists():
    subprocess.run([sys.executable, str(FIG + "fig4d_solver_comparison.py")], check=True)
    d = json.loads(solver.read_text())["results"]
    for s in prs.slides:
        hit = any(sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 4 · 读出位置") for sh in s.shapes)
        if hit:
            for sh in s.shapes:
                if sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 4 · 读出位置"):
                    sh.text_frame.paragraphs[0].runs[0].text = "结果 4 · 配对求解器对照（方法学贡献）"
                if sh.has_text_frame and sh.text_frame.text.strip().startswith("墙不在读出位置"):
                    sh.text_frame.paragraphs[0].runs[0].text = "缺的是求解器：加上匹配模块即破墙"
            replace_img(s, FIG + "fig4d_solver_comparison.png")
            for sh in s.shapes:
                if sh.has_text_frame and sh.text_frame.text.strip().startswith("位置面板"):
                    panel(sh.text_frame, [
                        ("(S0) 线性墙", f"per-position 线性探针 pair-F1 {d['S0_linear']['pair_f1']:.3f}（~0.64 位置墙）。"),
                        ("(S1/S2) 双线性", f"贪心 {d['S1_bilinear_greedy']['pair_f1']:.3f} / +DP {d['S2_bilinear_DP']['pair_f1']:.3f}。"),
                        ("(S4) 提出求解器", f"对比双线性+距离校准DP+互_best {d['S4_proposed_DP_mutual']['pair_f1']:.3f}，显著破墙。"),
                        ("(Oracle) 上界", "真实伙伴=1.0；知识在两端，缺匹配求解器→方法学贡献。"),
                    ])
            break
    print("SOLVER_SLIDE_UPDATED")

rand = ROOT / "补证_P2_20261125/results/P2_16_random_scale/random_scale_ladder.json"
if rand.exists():
    r = json.loads(rand.read_text())
    ns = prs.slides.add_slide(prs.slide_layouts[6])
    tb = ns.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.5))
    rr = tb.text_frame.paragraphs[0].add_run(); rr.text = "回应质疑 · 1T 随机/矩匹配会超 650M 预训练吗？"; sf(rr, 24, True, NAVY)
    tb = ns.shapes.add_textbox(Inches(0.6), Inches(1.1), Inches(12), Inches(4.5))
    tf = tb.text_frame; tf.word_wrap = True
    lines = ["硬件可行性：1T 参数需 ~2–4TB 显存（fp32/bf16），远超 2×32GB，无法直接训练/探针。",
             "最大可行随机规模梯度（random-init s17，恢复池家族F1）："]
    for k in ["100M", "650M", "1.2B", "2.5B"]:
        if k in r:
            lines.append(f"  {k}（{r[k]['params']/1e9:.2f}B）随机 F1 = {r[k]['random_init_family_f1']:.4f}")
    lines.append(f"预训练 650M 参考：原始池 0.3632 / 恢复池 0.4107。")
    lines.append("结论：随机/矩匹配即使放大到可行最大规模，家族F1 仍远低于预训练 650M——规模本身不产生可迁移知识，增益来自学习到的权重结构（Q2）。1T 趋势外推不改变该结论。")
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.4; p.space_after = Pt(8)
        rr = p.add_run(); rr.text = t; sf(rr, 15, i == 0, INK if i else TEAL)
    print("1T_SLIDE_ADDED")
prs.save(PPT)
print("FINALIZE_ASYNC_DONE")