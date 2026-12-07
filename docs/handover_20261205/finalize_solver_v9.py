#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import shutil
from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Pt

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_27_solver_v9"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = ROOT / "figs_v6/fig4d_solver_comparison.py"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3B, 0x63)
INK = RGBColor(0x33, 0x33, 0x33)


def style_run(run, size, bold=False, color=INK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = FONT
    run.font.color.rgb = color


def load_and_validate() -> tuple[dict, dict]:
    required = [
        SRC / "solver_v9_listwise.json",
        SRC / "predictions.jsonl",
        SRC / "p2_27_analysis.json",
        SRC / "p2_27_analysis.md",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("P2.27 outputs incomplete: " + ", ".join(missing))
    summary = json.loads(required[0].read_text())
    analysis = json.loads(required[2].read_text())
    if summary.get("pass") is not True or analysis.get("pass") is not True:
        raise RuntimeError("P2.27 preregistered pass is false; refusing SOTA/PPT update")
    if analysis.get("n_sequences") != 150:
        raise RuntimeError("P2.27 analysis must cover exactly 150 sequences")
    pointwise = summary["arms"]["pointwise_pool"]
    listwise = summary["arms"]["listwise_pool_v9"]
    if listwise["validation"]["f1"] < pointwise["validation"]["f1"]:
        raise RuntimeError("listwise validation F1 is below pointwise control")
    if summary["delta_listwise_vs_pointwise"] <= 0:
        raise RuntimeError("listwise does not beat pointwise control on test150")
    if summary["delta_listwise_vs_v8"] < 0.01:
        raise RuntimeError("listwise improvement over v8 is below the preregistered +0.01 margin")
    for arm in ("pointwise_pool", "listwise_pool_v9"):
        for field in ("f1", "precision", "recall"):
            value = summary["arms"][arm]["test150_k10"][field]
            if not math.isfinite(value):
                raise RuntimeError(f"non-finite {arm} {field}")
            if not math.isclose(value, analysis["overall"][arm][field], abs_tol=1e-9):
                raise RuntimeError(f"summary/analysis mismatch for {arm} {field}")
    if not math.isclose(analysis["paired_delta"]["mean"], summary["delta_listwise_vs_pointwise"], abs_tol=1e-9):
        raise RuntimeError("paired delta mismatch between summary and analysis")
    with required[1].open() as handle:
        if sum(1 for _ in handle) != 300:
            raise RuntimeError("predictions.jsonl must contain 300 rows (2 arms x 150 sequences)")
    return summary, analysis


def main() -> None:
    summary, analysis = load_and_validate()
    v9 = summary["arms"]["listwise_pool_v9"]["test150_k10"]
    v9_all = summary["arms"]["listwise_pool_v9"]["test150_all_candidates"]
    pointwise = summary["arms"]["pointwise_pool"]["test150_k10"]
    v8 = summary["v8_reference_k10_f1"]

    import subprocess
    import sys
    subprocess.run([sys.executable, str(FIG)], check=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PPT.with_name(f"{PPT.stem}_before_v9_{stamp}{PPT.suffix}")
    shutil.copy2(PPT, backup)

    prs = Presentation(str(PPT))
    target = None
    for slide in prs.slides:
        if any(sh.has_text_frame and "配对求解器对照" in sh.text_frame.text for sh in slide.shapes):
            target = slide
            break
    if target is None:
        raise RuntimeError("solver slide not found")

    replaced = False
    for sh in list(target.shapes):
        if sh.shape_type == 13:
            left, top, width, height = sh.left, sh.top, sh.width, sh.height
            sh._element.getparent().remove(sh._element)
            target.shapes.add_picture(str(ROOT / "figs_v6/fig4d_solver_comparison.png"), left, top, width, height)
            replaced = True
            break
    if not replaced:
        raise RuntimeError("solver figure picture not found")

    updated = False
    for sh in target.shapes:
        if not (sh.has_text_frame and sh.text_frame.text.strip().startswith("(S0/S1)")):
            continue
        tf = sh.text_frame
        v9p = next((p for p in tf.paragraphs if p.text.startswith("(V9)")), None)
        if v9p is None:
            v9p = tf.add_paragraph()
            v9p.space_after = Pt(6)
            rh = v9p.add_run()
            rh.text = "(V9) Listwise SOTA  "
            style_run(rh, 12, True, NAVY)
            rb = v9p.add_run()
            style_run(rb, 10.5, False, INK)
        else:
            rb = v9p.runs[-1]
        rb.text = (
            f"test150 K=10：{v9['f1']:.3f}（precision {v9['precision']:.3f} / recall {v9['recall']:.3f}），"
            f"全候选{v9_all['f1']:.3f}；同池 pointwise {pointwise['f1']:.3f}，超 v8 +{summary['delta_listwise_vs_v8']:.4f}。"
        )
        updated = True
        break
    if not updated:
        raise RuntimeError("solver right-panel text anchor not found")

    prs.save(str(PPT))
    check = Presentation(str(PPT))
    if not any(sh.has_text_frame and "(V9) Listwise SOTA" in sh.text_frame.text for slide in check.slides for sh in slide.shapes):
        raise RuntimeError("saved PPT verification failed")
    print("PPT11_V9_UPDATED", json.dumps({"f1": v9["f1"], "all": v9_all["f1"], "delta_vs_v8": summary["delta_listwise_vs_v8"], "paired_delta_ci95": analysis["paired_delta"]["ci95"], "backup": str(backup)}))


if __name__ == "__main__":
    main()
