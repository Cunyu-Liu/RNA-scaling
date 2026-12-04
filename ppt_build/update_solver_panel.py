#!/usr/bin/env python3
"""Update slide 11 (solver comparison) right panel: mechanism-grounded narrative.
Preserves user comment shapes. Matches slide by title, not index."""
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor

PATH = "/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究/交接文档/规模的两道门_组会汇报_20261127.pptx"

BLOCKS = [
    ("(S0/S1) 墙与贪心  ", "线性0.020（~0.64位置墙）；双线性+贪心0.184：成对判别已在，贪心缺全局一致。"),
    ("(S2/S4) DP匹配  ", "双线性+DP 0.417；v1互_best 0.417无提升：非交叉全局先验有益，边际打分召回受限。"),
    ("(V3) 提出0.501  ", "组件逐条回扣实测机制：软互补←COV概率性前向知识（硬掩码0.378损召回）；多层集成←层迁移/分布式擦除；距离先验←匹配先验AUC 0.922；阈值校准←v4诊断\u201c判别强召回弱\u201d。"),
    ("(诊断) v4/v5  ", "COV级联0.5689≈静态0.5687（60seq）：重排不能创造候选；允许交叉0.367<DP 0.495（150seq）→瓶颈=候选召回/信息访问，非判别力。"),
    ("(Oracle) 上界1.0  ", "知识在联合表征与前向计算；v7 以联合打分+难负例+val校准攻召回，test150 0.547→方法学贡献闭环。"),
]

prs = Presentation(PATH)
target = None
for s in prs.slides:
    for sh in s.shapes:
        if sh.has_text_frame and "配对求解器对照" in sh.text_frame.text:
            target = s
            break
    if target:
        break
assert target is not None, "solver slide not found"

panel = None
for sh in target.shapes:
    if sh.has_text_frame and sh.text_frame.text.strip().startswith("(S0/S1)"):
        panel = sh
        break
assert panel is not None, "right panel not found"

tf = panel.text_frame
tf.word_wrap = True
# clear all paragraphs
for p in list(tf.paragraphs[1:]):
    p._p.getparent().remove(p._p)
first = tf.paragraphs[0]
for r in list(first.runs):
    r._r.getparent().remove(r._r)

for i, (head, body) in enumerate(BLOCKS):
    para = first if i == 0 else tf.add_paragraph()
    para.space_after = Pt(6)
    rh = para.add_run(); rh.text = head
    rh.font.size = Pt(12); rh.font.bold = True
    rh.font.name = "Microsoft YaHei"
    rh.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
    rb = para.add_run(); rb.text = body
    rb.font.size = Pt(10.5); rb.font.bold = False
    rb.font.name = "Microsoft YaHei"
    rb.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

prs.save(PATH)
print("SOLVER_PANEL_UPDATED")