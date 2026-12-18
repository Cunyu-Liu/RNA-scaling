from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[4]
REPO = ROOT / "backup_mirror/code_git_p228_sync"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
ANALYSIS = REPO / "p2/20261217/results_p8182_joint/analysis.json"
FIG_Q6 = REPO / "p2/20261217/results_p8182_joint/fig_q6_training_seed_budget.png"
FIG_Q1 = REPO / "p2/20261217/results_p8182_joint/fig_q1_recovered_split.png"
BLUE = RGBColor(15, 77, 146); DARK = RGBColor(39, 39, 39); GREY = RGBColor(118, 118, 118); RED = RGBColor(182, 67, 66)


def style(tf, size=11, color=DARK, bold=False):
    tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP
    for p in tf.paragraphs:
        p.line_spacing = 1.2; p.space_after = Pt(4)
        for run in p.runs:
            run.font.name = "微软雅黑"; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color


def add_slide(prs, title_text, fig_path, body_text, takeaway_text, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.0), Inches(0.55))
    title.text = title_text; style(title.text_frame, 24, BLUE, True)
    slide.shapes.add_picture(str(fig_path), Inches(0.55), Inches(1.45), width=Inches(7.6))
    body = slide.shapes.add_textbox(Inches(8.55), Inches(1.45), Inches(4.35), Inches(4.9))
    body.text = body_text; style(body.text_frame, 11, DARK)
    takeaway = slide.shapes.add_textbox(Inches(0.65), Inches(6.35), Inches(12.0), Inches(0.55))
    takeaway.text = takeaway_text; style(takeaway.text_frame, 13, RED, True)
    footer = slide.shapes.add_textbox(Inches(11.9), Inches(7.05), Inches(0.8), Inches(0.25))
    footer.text = str(page); footer.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    style(footer.text_frame, 9, GREY)


def main():
    data = json.loads(ANALYSIS.read_text())
    q6 = data["q6_training_seed_budget"]; q1 = data["q1_recovered_split"]
    backup = PPT.with_name(f"{PPT.stem}_before_q1q6_final_{time.strftime('%Y%m%d_%H%M%S')}.pptx")
    shutil.copy2(PPT, backup)
    prs = Presentation(PPT)
    q6_lines = ["locked-layer 5.9B−2B（每 seed 10 个 measurement pairs）"]
    for r in q6["per_seed"]:
        q6_lines.append(f"s{r['seed']}：{r['locked_mean']:+.4f}±{r['locked_sd']:.4f}，正效应 {r['n_positive']}/{r['n_pairs']}")
    q6_lines += ["", f"三 seed 均值：{q6['mean']:+.4f}±{q6['sd']:.4f}", f"3/3 负向：{q6['pass_3_of_3_negative']}"]
    add_slide(prs, "补充 · Q6 30M 训练种子预算效应：locked-layer 重复", FIG_Q6, "\n".join(q6_lines),
              "结论：30M 额外预算的负向效应是否获训练种子级支持，以 3/3 同号判据为准。", len(prs.slides) + 1)
    q1_lines = ["recovered split，3 training seeds，20k/4k family probe"]
    for r in q1["scales"]:
        q1_lines.append(f"{r['scale']}：{r['mean']:.4f}±{r['sd']:.4f}")
    slope = q1["endpoints"]["slopes"]["30M->100M"]
    q1_lines += ["", f"30M→100M：{slope['delta']:.4f}", f"t(2) 95% CI [{slope['ci95_t2'][0]:.4f},{slope['ci95_t2'][1]:.4f}]",
                 f"高于 ε=0.03：{slope['above_epsilon']}", f"统一曲线 pass：{q1['unified_curve_pass']}", "", "泄漏敏感性：绝对 F1 上界 +0.06。"]
    add_slide(prs, "补充 · Q1 recovered-split 统一尺度曲线", FIG_Q1, "\n".join(q1_lines),
              "结论：只有 30→100M 斜率与高尺度平台方向同时满足预注册判据，才写入统一 recovered 曲线。", len(prs.slides) + 1)
    prs.save(PPT)
    print("PPT_Q1_Q6_OK", backup, len(Presentation(PPT).slides))


if __name__ == "__main__":
    main()
