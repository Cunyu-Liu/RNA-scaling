#!/usr/bin/env python3
from __future__ import annotations

"""P2.31 v10 收口（fail-closed）：仅当预注册 pass=true 才更新 PPT 第11页与 fig4d。

只读 results/P2_31_crossfit_attribution/ 的 summary.json / p2_31_report.json /
p2_31_report.md / provenance.json / freeze_manifest.json。任何校验失败非零退出，
PPT 一个字节都不写。改 PPT 前备份，保存后重开验证。

更新内容：第11页标题/副标题/右栏写入 v10（cross-fit pointwise）结果与 2×2 归因；
图片原位替换为 fig4d_solver_v10.png（左：4 臂 F1 mean±SD + v8 参考线；右：Δ_pool/
Δ_grid/Δ_Dv8 配对 CI forest）。SOTA 星标仅在 pass=true 时出现。
"""

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_31_crossfit_attribution"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIGDIR = ROOT / "figs_v6"
FIG_NAME = "fig4d_solver_v10.png"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3B, 0x63)
INK = RGBColor(0x33, 0x33, 0x33)
BLUE = "#0F4D92"
ARMS = ["insample_orig", "insample_ext", "crossfit_orig", "crossfit_ext"]
ARM_LABEL = {"insample_orig": "A in-sample×orig", "insample_ext": "B in-sample×ext",
             "crossfit_orig": "C cross-fit×orig", "crossfit_ext": "D cross-fit×ext (v10)"}
SEEDS = [2701, 2702, 2703]
GATE_NAMES = ["D_f1_ge_v8_plus_margin", "delta_Dv8_ci_lower_gt_0", "delta_pool_ci_lower_gt_0",
              "D_precision_ge_v8_minus_margin", "D_recall_ge_v8_minus_margin", "seed_wins_D_over_B_ge_2of3"]
REQUIRED = ["summary.json", "p2_31_report.json", "p2_31_report.md", "provenance.json", "freeze_manifest.json"]
TOL = 1e-6


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def close(a, b, label):
    if not (math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= TOL):
        raise RuntimeError(f"{label}: {a} vs {b}")


def style_run(run, size, bold=False, color=INK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = FONT
    run.font.color.rgb = color
    from pptx.oxml.ns import qn
    rPr = run._r.get_or_add_rPr()
    for t in ("a:latin", "a:ea", "a:cs"):
        e = rPr.find(qn(t))
        if e is None:
            e = rPr.makeelement(qn(t), {})
            rPr.append(e)
        e.set("typeface", FONT)


def load_validate(src):
    missing = [n for n in REQUIRED if not (src / n).exists()]
    if missing:
        raise RuntimeError("P2.31 outputs incomplete: " + ", ".join(missing))
    summary = json.loads((src / "summary.json").read_text())
    report = json.loads((src / "p2_31_report.json").read_text())
    prov = json.loads((src / "provenance.json").read_text())
    freeze = json.loads((src / "freeze_manifest.json").read_text())
    md = (src / "p2_31_report.md").read_text()
    if summary.get("smoke") is not False or report.get("pass") is not True or summary.get("pass") is not True:
        raise RuntimeError("P2.31 preregistered pass is false (or smoke); refusing SOTA/PPT update")
    if report.get("n_fail") != 0:
        raise RuntimeError("P2.31 independent report has failures; refusing update")
    if "pass = **True**" not in md:
        raise RuntimeError("report markdown does not register pass = True")
    if prov.get("freeze_manifest_sha256") != sha256_file(src / "freeze_manifest.json"):
        raise RuntimeError("freeze manifest hash mismatch")
    if set(summary.get("gates", {})) != set(GATE_NAMES):
        raise RuntimeError("summary gate set mismatch")
    for g in GATE_NAMES:
        if summary["gates"][g] is not True or report["gates"][g] is not True:
            raise RuntimeError(f"gate {g} not PASS")
    for arm in ARMS:
        for k in ("f1", "precision", "recall"):
            close(summary["aggregate_test150"][arm][k]["mean"], report["aggregate_test150"][arm][k]["mean"], f"agg {arm} {k}")
    for name in ("delta_pool", "delta_grid", "delta_Dv8"):
        close(summary["paired_bootstrap_test150"][name]["mean_delta"], report["paired_bootstrap_test150"][name]["mean_delta"], f"paired {name}")
    if freeze.get("seeds") != SEEDS:
        raise RuntimeError("freeze seed list mismatch")
    return summary, report


def make_fig(summary, report, outpath):
    agg = report["aggregate_test150"]
    paired = report["paired_bootstrap_test150"]
    v8 = report["v8_reference"]["f1"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.1, 1.0]})
    x = np.arange(len(ARMS))
    means = [agg[a]["f1"]["mean"] for a in ARMS]
    sds = [agg[a]["f1"]["sd"] for a in ARMS]
    colors = ["#9AA5B1", "#9AA5B1", "#5B8DB8", BLUE]
    ax1.bar(x, means, yerr=sds, color=colors, capsize=4, alpha=0.9, zorder=3)
    ax1.axhline(v8, color="#C0392B", ls="--", lw=1.5, zorder=2, label=f"v8 = {v8:.4f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels([ARM_LABEL[a] for a in ARMS], rotation=18, ha="right", fontsize=8)
    ax1.set_ylabel("test150 pair-F1 (mean±SD, 3 seeds)")
    ax1.set_ylim(0.4, 0.7)
    for i, m in enumerate(means):
        ax1.text(i, m + sds[i] + 0.008, f"{m:.3f}", ha="center", fontsize=8)
    ax1.legend(fontsize=8, loc="upper left")
    ax1.set_title("2×2 factorial: pool × temperature grid", loc="left", fontweight="bold", fontsize=10)
    names = ["delta_pool", "delta_grid", "delta_Dv8"]
    labels = ["cross-fit main effect\nmean(C,D)−mean(A,B)", "grid main effect\nmean(B,D)−mean(A,C)", "v10 − v8\nD − v8"]
    y = np.arange(len(names))[::-1]
    for yi, name in zip(y, names):
        p = paired[name]
        m = p["mean_delta"]
        lo, hi = p["ci95"]
        sig = lo > 0
        ax1.plot([m], [yi], "o", color=BLUE if sig else "#9AA5B1")
        ax2.plot([lo, hi], [yi, yi], "-", color=BLUE if sig else "#9AA5B1", lw=2)
        ax2.plot([m], [yi], "o", color=BLUE if sig else "#9AA5B1", ms=7)
        ax2.text(hi + 0.002, yi, f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]", va="center", fontsize=8)
    ax2.axvline(0, color="#333333", lw=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8)
    ax2.set_xlabel("paired ΔF1 (sequence-bootstrap 95% CI)")
    ax2.set_xlim(-0.05, 0.09)
    ax2.set_title("Attribution: gain from cross-fitting, not grid", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    fig.savefig(str(outpath).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def update_ppt(summary, report):
    agg = report["aggregate_test150"]
    paired = report["paired_bootstrap_test150"]
    D = agg["crossfit_ext"]
    v8 = report["v8_reference"]
    figpath = FIGDIR / FIG_NAME
    make_fig(summary, report, figpath)
    prs = Presentation(PPT)
    slide = prs.slides[10]
    shapes = list(slide.shapes)
    title = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 4"))
    subtitle = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("固定知识供给"))
    panel = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("(统一协议)"))
    pic = next(sh for sh in shapes if sh.shape_type == 13)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PPT.with_name(f"{PPT.stem}_before_v10_{stamp}{PPT.suffix}")
    shutil.copy2(PPT, backup)

    title.text_frame.paragraphs[0].runs[0].text = "结果 4 · 求解器统一对照与提出方法（v10）"
    subtitle.text_frame.paragraphs[0].runs[0].text = "固定知识供给，只改变求解器：11 臂统一协议 + 2×2 归因（cross-fit pointwise = v10）"

    dp = paired["delta_pool"]
    dg = paired["delta_grid"]
    dv = paired["delta_Dv8"]
    lines = [
        f"(v10 SOTA)  cross-fit pointwise D：test150 pair-F1 {D['f1']['mean']:.4f}±{D['f1']['sd']:.4f}（P {D['precision']['mean']:.3f}/R {D['recall']['mean']:.3f}），3 种子{{2701,2702,2703}}，> v8 {v8['f1']:.4f}。",
        f"(2×2 归因)  池{{in-sample,cross-fit}}×网格{{orig,ext}}；cross-fit 主效应 Δ_pool {dp['mean_delta']:+.4f} CI[{dp['ci95'][0]:+.4f},{dp['ci95'][1]:+.4f}]（下界>0）；grid 主效应 Δ_grid {dg['mean_delta']:+.4f} CI[{dg['ci95'][0]:+.4f},{dg['ci95'][1]:+.4f}]。",
        f"(机制)  增益来自 cross-fitting 清除 train 池硬负例的老师 in-sample 偏置（决策层），非 listwise 目标、非扩网格——回扣 P2.25 瓶颈在决策层。",
        f"(升华)  求解器训练协议本身也是一道可被假象污染的门：老师背过学生训练序列→决策层学假边界。与 Q3 评测协议假象同构，假象既在评测端也在方法端。",
        f"(确认)  Δ_Dv8 {dv['mean_delta']:+.4f} CI[{dv['ci95'][0]:+.4f},{dv['ci95'][1]:+.4f}] 下界>0；种子胜 D>B {report['seed_wins_D_over_B']}/3；六闸全过。",
        "(边界)  冻结 650M s17 表征、bpRNA test150 协议内 solver 比较，非通用结构预测 SOTA；D 复用 v9 冻结预测不重评，A/B/C 冻结后 test 一次。",
    ]
    tf = panel.text_frame
    tf.clear()
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.25
        p.space_after = Pt(6)
        r = p.add_run()
        r.text = t
        style_run(r, 11, i == 0, NAVY if i == 0 else INK)
    left, top, width, height = pic.left, pic.top, pic.width, pic.height
    pic._element.getparent().remove(pic._element)
    slide.shapes.add_picture(str(figpath), left, top, width, height)
    prs.save(PPT)
    check = Presentation(str(PPT))
    cs = check.slides[10]
    if not any(sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 4 · 求解器统一对照与提出方法（v10）") for sh in cs.shapes):
        raise RuntimeError("saved PPT title verification failed")
    if not any(sh.shape_type == 13 for sh in cs.shapes):
        raise RuntimeError("saved PPT picture verification failed")
    print("V10_PPT_UPDATED", {"D_f1": D["f1"]["mean"], "delta_pool": dp["mean_delta"], "delta_grid": dg["mean_delta"], "backup": str(backup)})
    return backup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    summary, report = load_validate(args.src)
    if args.dry_run:
        print("V10_DRY_RUN_OK", {"pass": report["pass"], "D_f1": report["aggregate_test150"]["crossfit_ext"]["f1"]["mean"]})
        return
    update_ppt(summary, report)


if __name__ == "__main__":
    main()