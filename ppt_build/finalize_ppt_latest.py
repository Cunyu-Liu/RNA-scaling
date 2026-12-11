# -*- coding: utf-8 -*-
"""Update PPT to latest results: fix outdated text (slide5/7/17) + add enhancement slide (fig9).
Preserves user comment boxes. Backup before save; reopen verify. Fail-closed on missing fig9.
"""
import shutil
from datetime import datetime
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG9 = ROOT / "figs_v6/fig9_enhancements.png"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38)


def sf(r, size, bold=False, color=INK):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {}); rPr.append(e)
        e.set("typeface", FONT)


def replace_in_slide(slide, old, new):
    n = 0
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        for para in sh.text_frame.paragraphs:
            for run in para.runs:
                if old in run.text:
                    run.text = run.text.replace(old, new)
                    n += 1
    return n


if not FIG9.exists():
    raise SystemExit("FIG9_NOT_READY")
prs = Presentation(PPT)
log = []

# Slide 5 (index 4): 300/650 3-seed done
n = replace_in_slide(prs.slides[4], "前四档3训练种子误差带；300/650补种子训练中。",
                     "前四档3训练种子误差带（原始split）；300/650三种子已完成（recovered split-qualified，见补充页19）。")
log.append(f"slide5_replace={n}")

# Slide 7 (index 6): balanced/meanpool correct description + P2.30
n = replace_in_slide(prs.slides[6],
                     "Balanced=类别平衡采样探针，Mean-pool=均值池化+自然频率探针（见框），二者差=协议依赖",
                     "Balanced=类别加权+全批Adam探针，Mean-pool=自然频率+小批AdamW探针（同均值池化输入）；P2.30析因证实二者差为捆绑协议效应（优化协议主效应>>类别加权），不可单归因类别加权")
log.append(f"slide7_replace={n}")

# Slide 17 (index 16): next steps update
n = replace_in_slide(prs.slides[16],
                     "下一步：原始池精确复现（需 member→cluster 映射）与投稿。局限已在 Limitations 逐条诚实写明。",
                     "下一步：NMI 主文压缩稿就绪（3219词+6图，Q5链更新至v10）；增强批P2.30/P2.34/P2.29收口（见补充页21）；Q6训练种子级析因暂停（暂定）。局限已在 Limitations 逐条诚实写明。")
log.append(f"slide17_replace={n}")

# Add enhancement slide (fig9)
TITLE = "补充 · 读出机制敏感性增强（P2.30/P2.34/P2.29）"
existing = None
for s in prs.slides:
    if any(sh.has_text_frame and sh.text_frame.text.strip().startswith(TITLE) for sh in s.shapes):
        existing = s; break
if existing is not None:
    for sh in list(existing.shapes):
        if sh.shape_type == 13:
            sh._element.getparent().remove(sh._element)
        elif sh.has_text_frame and sh.text_frame.text.strip().startswith("增强批"):
            sh._element.getparent().remove(sh._element)
    ns = existing
else:
    ns = prs.slides.add_slide(prs.slide_layouts[6])
    tb = ns.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.5))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = TITLE; sf(r, 24, True, NAVY)
ns.shapes.add_picture(str(FIG9), Inches(0.5), Inches(1.4), Inches(12.3), Inches(3.9))
tb = ns.shapes.add_textbox(Inches(0.6), Inches(5.5), Inches(12.2), Inches(1.6))
tf = tb.text_frame; tf.word_wrap = True
lines = [
    "增强批（描述性敏感性，recovered/冻结650M cohort，均sha256核验）：",
    "P2.30 探针2×2析因：random−family Δ 的优化协议主效应>>类别加权（10M opt +0.203 vs cw +0.050）→ fig2a balanced/meanpool 差异为捆绑协议效应，不可单归因类别加权。",
    "P2.34 表征敏感性：avg4[9,14,18,27] 0.6117（复现v10）；l15 −0.063显著、l27 −0.007跨零 → 多层集成增益依赖对照单层选择，末层≈avg4（更正：v7与avg4层集相同）。",
    "P2.29 COV重打分（公平基线v2）：λ=0选中，A==B=0.6224，Δ=0 → 前向COV条件重打分未改善决策层（阴性）；v1表观增益为校准伪影已撤回。回扣Q5：墙在决策层，pool-aware训练分布匹配才是擦除变量。",
]
for i, t in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.line_spacing = 1.2; p.space_after = Pt(5)
    r = p.add_run(); r.text = t; sf(r, 12.5, i == 0, INK)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = PPT.with_name(f"{PPT.stem}_before_latest_{stamp}{PPT.suffix}")
shutil.copy2(PPT, backup)
prs.save(PPT)
chk = Presentation(str(PPT))
assert any(any(sh.has_text_frame and sh.text_frame.text.strip().startswith(TITLE) for sh in sl.shapes) for sl in chk.slides), "enhancement slide missing"
assert len(chk.slides) == 21, f"expected 21 slides, got {len(chk.slides)}"
print("PPT_UPDATED", log, "n_slides", len(chk.slides), "backup", backup.name)