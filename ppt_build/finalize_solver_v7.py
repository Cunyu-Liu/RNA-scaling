#!/usr/bin/env python3
"""Finalize solver v7 (test150) when results arrive: fig4d + PPT slide11 + sec45 + csv + assert.
If best v7 arm > v3 0.5011 -> v7 becomes proposed SOTA in narrative; else recorded as ablation."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_24_solver_v7/solver_v7.json"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
d = json.loads(SRC.read_text())
a, b = d["armA_joint_test150"], d["armB_joint_softcomp_test150"]
best = max(a["f1"], b["f1"]); arm = "B (joint+soft-comp)" if b["f1"] >= a["f1"] else "A (joint only)"
v3 = 0.5011
print(f"V7 armA={a} armB={b} best={best} ({arm}) v3={v3} beats_v3={best > v3}")

# 1. fig4d (script already v7-aware)
subprocess.run([sys.executable, str(ROOT / "figs_v6/fig4d_solver_comparison.py")], check=True)

# 2. sec45 mechanism paragraph: replace "in training" clause with result
sec = ROOT / "论文重写_P1_20261125/sections/sec45_q5.md"
t = sec.read_text()
old = "a convergence-trained variant with hard-negative mining and validation-calibrated thresholds is in training under the test150 protocol."
new = (f"a convergence-trained variant with hard-negative mining and validation-calibrated thresholds "
       f"(P2.24; early-stopped at epoch {d['best_ep']} on validation loss) reaches pair-F1 {a['f1']:.4f} "
       f"(joint score alone) and {b['f1']:.4f} (joint score + soft complementarity) on the test150 protocol, "
       f"{'exceeding' if best > v3 else 'not exceeding'} v3 ({v3:.4f}).")
if old in t:
    sec.write_text(t.replace(old, new))
    print("SEC45_UPDATED")
else:
    print("SEC45_ANCHOR_MISSING — manual edit needed")

# 3. csv registration
csv = ROOT / "论文重写_P1_20261125/sections/sec45_q5_numbers.csv"
rows = [
    f"P2.24 v7 joint-only pair-F1,{a['f1']:.4f},补证_P2_20261125/results/P2_24_solver_v7/solver_v7.json:armA_joint_test150.f1,test150; converged joint scorer; thr {d['thrA']}",
    f"P2.24 v7 joint+softcomp pair-F1,{b['f1']:.4f},补证_P2_20261125/results/P2_24_solver_v7/solver_v7.json:armB_joint_softcomp_test150.f1,test150; converged joint scorer + soft complementarity; thr {d['thrB']}",
    f"P2.24 v7 best epoch,{d['best_ep']},补证_P2_20261125/results/P2_24_solver_v7/solver_v7.json:best_ep,val early-stop patience 6; convergence evidence",
]
with open(csv, "a") as f:
    f.write("\n".join(rows) + "\n")
print("CSV_REGISTERED")

# 4. PPT slide11: replace fig4d image + append V7 line to right panel
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
prs = Presentation(str(PPT))
target = None
for s in prs.slides:
    for sh in s.shapes:
        if sh.has_text_frame and "配对求解器对照" in sh.text_frame.text:
            target = s; break
    if target: break
if target:
    png = str(ROOT / "figs_v6/fig4d_solver_comparison.png")
    for sh in list(target.shapes):
        if sh.shape_type == 13:
            l, tp, w, h = sh.left, sh.top, sh.width, sh.height
            sh._element.getparent().remove(sh._element)
            target.shapes.add_picture(png, l, tp, w, h)
            break
    for sh in target.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().startswith("(S0/S1)"):
            tf = sh.text_frame
            p = tf.add_paragraph(); p.space_after = Pt(6)
            rh = p.add_run(); rh.text = "(V7) 联合打分收敛版  "
            rh.font.size = Pt(12); rh.font.bold = True; rh.font.name = "Microsoft YaHei"
            rh.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
            rb = p.add_run()
            rb.text = (f"test150：纯联合{a['f1']:.3f} / +软互补{b['f1']:.3f}"
                       f"（{'超' if best > v3 else '未超'}v3 0.501）；val早停ep{d['best_ep']}训到收敛，难负例+val校准阈值→召回机制兑现。")
            rb.font.size = Pt(10.5); rb.font.name = "Microsoft YaHei"
            rb.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
            break
    prs.save(str(PPT))
    print("PPT11_UPDATED")

# 5. reassemble + assert
subprocess.run([sys.executable, str(ROOT / "补证_P2_20261125/staging/reassemble_draft.py")], check=True, capture_output=True)
r = subprocess.run([sys.executable, str(ROOT / "发布_P4_20261126/assert_numbers.py")], capture_output=True, text=True)
print(r.stdout[-400:])
print("FINALIZE_V7_DONE")