# -*- coding: utf-8 -*-
"""When P2_18 3seed json ready: draw 300/650 3-training-seed error-band fig + add PPT slide."""
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_18_3seed/3seed_family.json"
PROV = ROOT / "补证_P2_20261125/results/P2_18_3seed/provenance.json"
FIG = str(ROOT / "figs_v6") + "/"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
BLUE = "#0F4D92"; NAVY = RGBColor(0x1F, 0x38, 0x64); INK = RGBColor(0x23, 0x2B, 0x38); TEAL = RGBColor(0x2E, 0x7D, 0x8A)
FONT = "Microsoft YaHei"
if not SRC.exists():
    print("3SEED_NOT_READY"); raise SystemExit(2)
if not PROV.exists():
    print("3SEED_PROVENANCE_NOT_READY"); raise SystemExit(2)
d = json.loads(SRC.read_text())
prov = json.loads(PROV.read_text())
if set(d) != {"300M", "650M"} or any(set(d[s].get("per_seed", {})) != {"s17", "s29", "s43"} for s in d):
    print("3SEED_SCHEMA_INVALID"); raise SystemExit(3)
for scale in ("300M", "650M"):
    values = []
    for seed in ("s17", "s29", "s43"):
        row = d[scale]["per_seed"][seed]
        if not isinstance(row.get("layer"), int) or not isinstance(row.get("f1"), (int, float)):
            print("3SEED_PER_SEED_INVALID", scale, seed); raise SystemExit(3)
        if not math.isfinite(row["f1"]) or not 0.0 <= row["f1"] <= 1.0:
            print("3SEED_PER_SEED_RANGE_INVALID", scale, seed); raise SystemExit(3)
        values.append(float(row["f1"]))
    expected_mean = round(float(np.mean(values)), 4)
    expected_sd = round(float(np.std(values, ddof=1)), 4)
    if not math.isclose(float(d[scale]["mean"]), expected_mean, abs_tol=1e-4) or not math.isclose(float(d[scale]["sd"]), expected_sd, abs_tol=1e-4):
        print("3SEED_SUMMARY_MISMATCH", scale); raise SystemExit(3)
protocol = prov.get("protocol", {})
if (prov.get("status") != "validated"
        or protocol.get("family_validation_n") != 20000
        or protocol.get("family_test_n") != 4000
        or protocol.get("layer_seed_rule") != "17 + layer"
        or protocol.get("budget_nt") != 1900122218):
    print("3SEED_PROVENANCE_INVALID"); raise SystemExit(3)
required_runs = {f"{scale}_s{seed}" for scale in ("300M", "650M") for seed in (17, 29, 43)}
if set(prov.get("runs", {})) != required_runs:
    print("3SEED_PROVENANCE_RUNS_INVALID"); raise SystemExit(3)
for run_id, row in prov["runs"].items():
    if row.get("manifest_final_nt", 0) < 1900122218 or row.get("terminal_validation_nt", 0) < 1900000000:
        print("3SEED_PROVENANCE_TERMINAL_INVALID", run_id); raise SystemExit(3)
    if row.get("checkpoint_nt", 0) < 1900000000:
        print("3SEED_PROVENANCE_CHECKPOINT_INVALID", run_id); raise SystemExit(3)
KIND = "3 training seeds (s17/s29/s43)"
scales = ["300M", "650M"]
mean = [d[s]["mean"] for s in scales]; sd = [d[s]["sd"] for s in scales]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.4, 4.4))
x = np.arange(2)
ax.plot(x, mean, color=BLUE, lw=2, marker="o", ms=8, zorder=3)
ax.fill_between(x, np.array(mean) - np.array(sd), np.array(mean) + np.array(sd), color=BLUE, alpha=0.22, linewidth=0)
for i, s in enumerate(scales):
    ax.text(i, mean[i] + sd[i] + 0.01, f"{mean[i]:.3f}±{sd[i]:.3f}", ha="center", fontsize=9)
ax.set_xticks(x, scales); ax.set_ylabel("family macro-F1 (recovered pool)")
ax.set_title(f"300M/650M repeat measurements ({KIND}), error band", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG + "fig1d_3seed.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG + "fig1d_3seed.pdf", bbox_inches="tight"); plt.close(fig)

def sf(r, size, bold=False, color=INK):
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {}); rPr.append(e)
        e.set("typeface", FONT)


prs = Presentation(PPT)
existing = None
for s in prs.slides:
    if any(sh.has_text_frame and sh.text_frame.text.strip().startswith("补充 · 300/650 重复测量误差带") for sh in s.shapes):
        existing = s
        break
if existing is not None:
    for sh in list(existing.shapes):
        if sh.shape_type == 13:
            sh._element.getparent().remove(sh._element)
        elif sh.has_text_frame and sh.text_frame.text.strip().startswith("300M/650M"):
            sh._element.getparent().remove(sh._element)
    ns = existing
    print("3SEED_SLIDE_UPDATE")
else:
    ns = prs.slides.add_slide(prs.slide_layouts[6])
    tb = ns.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12), Inches(0.5))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = "补充 · 300/650 重复测量误差带"; sf(r, 24, True, NAVY)
ns.shapes.add_picture(FIG + "fig1d_3seed.png", Inches(0.6), Inches(1.5), Inches(6.5), Inches(4.5))
tb = ns.shapes.add_textbox(Inches(7.4), Inches(1.7), Inches(5.4), Inches(4.5))
tf = tb.text_frame; tf.word_wrap = True
lines = [f"300M/650M 重复测量（{KIND}），误差带=mean±SD。",
         f"300M：{d['300M']['mean']:.4f}±{d['300M']['sd']:.4f}；650M：{d['650M']['mean']:.4f}±{d['650M']['sd']:.4f}。",
         "口径为恢复池（≈99.7%原始），与原始池绝对值略有差异，已注明。",
         ("训练种子重复（s17/s29/s43）落地，与探针种子重复（10次）互为印证。" if KIND.startswith("3 training")
          else "饱和结论（100M→650M斜率<ε）在重复测量下仍成立；训练种子重复异步补充中。")]
for i, t in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.line_spacing = 1.4; p.space_after = Pt(8)
    r = p.add_run(); r.text = t; sf(r, 14, i == 0, INK)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = PPT.with_name(f"{PPT.stem}_before_3seed_{stamp}{PPT.suffix}")
shutil.copy2(PPT, backup)
prs.save(PPT)
check = Presentation(str(PPT))
if not any(any(sh.has_text_frame and sh.text_frame.text.strip().startswith("补充 · 300/650 重复测量误差带") for sh in slide.shapes) for slide in check.slides):
    raise RuntimeError("saved PPT verification failed")
print("3SEED_SLIDE_ADDED", {s: (d[s]["mean"], d[s]["sd"]) for s in scales}, "backup", str(backup))
