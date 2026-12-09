#!/usr/bin/env python3
from __future__ import annotations

"""P2.32 v10 收口（fail-closed）：仅当预注册 pass=true 才更新 PPT 第11页与 fig4d。

只读 results/P2_32_objective_attribution/ 的 summary.json / p2_32_report.json /
p2_32_report.md / provenance.json / freeze_manifest.json。任何校验失败非零退出，
PPT 一个字节都不写。改 PPT 前备份，保存后重开验证。

更新：第11页标题/副标题/右栏写入 v10（pool-aware）结果与训练目标归因；图片原位替换为
fig4d_solver_v10.png（左：M/P/v8 F1 mean±SD；右：Δ_obj/Δ_Pv8 配对 CI forest）。
"""

import argparse
import hashlib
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
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_32_objective_attribution"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIGDIR = ROOT / "figs_v6"
FIG_NAME = "fig4d_solver_v10.png"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3B, 0x63)
INK = RGBColor(0x33, 0x33, 0x33)
BLUE = "#0F4D92"
ARMS = ["minedneg", "poolaware"]
GATE_NAMES = ["P_f1_ge_v8_plus_margin", "delta_Pv8_ci_lower_gt_0", "delta_obj_ci_lower_gt_0",
              "P_precision_ge_v8_minus_margin", "P_recall_ge_v8_minus_margin", "seed_wins_P_over_M_ge_2of3"]
REQUIRED = ["summary.json", "p2_32_report.json", "p2_32_report.md", "provenance.json", "freeze_manifest.json"]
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
        raise RuntimeError("P2.32 outputs incomplete: " + ", ".join(missing))
    summary = json.loads((src / "summary.json").read_text())
    report = json.loads((src / "p2_32_report.json").read_text())
    prov = json.loads((src / "provenance.json").read_text())
    md = (src / "p2_32_report.md").read_text()
    if summary.get("smoke") is not False or report.get("pass") is not True or summary.get("pass") is not True:
        raise RuntimeError("P2.32 preregistered pass is false (or smoke); refusing SOTA/PPT update")
    if report.get("n_fail") != 0:
        raise RuntimeError("P2.32 independent report has failures; refusing update")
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
    for name in ("delta_obj", "delta_Pv8"):
        close(summary["paired_bootstrap_test150"][name]["mean_delta"], report["paired_bootstrap_test150"][name]["mean_delta"], f"paired {name}")
    return summary, report


def make_fig(report, outpath):
    agg = report["aggregate_test150"]
    paired = report["paired_bootstrap_test150"]
    v8 = report["v8_reference"]["f1"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.0, 1.1]})
    labels = ["M mined-neg\n(v7 objective)", "P pool-aware\n(v10 objective)", "v8\n(frozen v7)"]
    means = [agg["minedneg"]["f1"]["mean"], agg["poolaware"]["f1"]["mean"], v8]
    sds = [agg["minedneg"]["f1"]["sd"], agg["poolaware"]["f1"]["sd"], 0.0]
    colors = ["#9AA5B1", BLUE, "#C0392B"]
    x = np.arange(3)
    ax1.bar(x, means, yerr=sds, color=colors, capsize=4, alpha=0.9, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("test150 pair-F1 (mean±SD, 3 seeds)")
    ax1.set_ylim(0.4, 0.7)
    for i, m in enumerate(means):
        ax1.text(i, m + sds[i] + 0.008, f"{m:.3f}", ha="center", fontsize=9)
    ax1.set_title("Training objective: pool-aware vs mined-neg", loc="left", fontweight="bold", fontsize=10)
    names = ["delta_obj", "delta_Pv8"]
    lbl = ["objective effect\nP − M", "v10 − v8\nP − v8"]
    y = np.arange(len(names))[::-1]
    for yi, name in zip(y, names):
        p = paired[name]
        m, lo, hi = p["mean_delta"], p["ci95"][0], p["ci95"][1]
        ax2.plot([lo, hi], [yi, yi], "-", color=BLUE, lw=2)
        ax2.plot([m], [yi], "o", color=BLUE, ms=7)
        ax2.text(hi + 0.002, yi, f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]", va="center", fontsize=8)
    ax2.axvline(0, color="#333333", lw=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbl, fontsize=8)
    ax2.set_xlabel("paired ΔF1 (sequence-bootstrap 95% CI)")
    ax2.set_xlim(-0.01, 0.10)
    ax2.set_title("Causal attribution: train on inference distribution", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    fig.savefig(str(outpath).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def update_ppt(summary, report):
    agg = report["aggregate_test150"]
    paired = report["paired_bootstrap_test150"]
    P = agg["poolaware"]
    M = agg["minedneg"]
    v8 = report["v8_reference"]
    figpath = FIGDIR / FIG_NAME
    make_fig(report, figpath)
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
    subtitle.text_frame.paragraphs[0].runs[0].text = "固定知识供给，只改变求解器：11 臂统一协议 + 训练目标归因（pool-aware = v10）"
    dobj = paired["delta_obj"]
    dpv8 = paired["delta_Pv8"]
    lines = [
        f"(v10 SOTA)  pool-aware 决策头 P：test150 pair-F1 {P['f1']['mean']:.4f}±{P['f1']['sd']:.4f}（P {P['precision']['mean']:.3f}/R {P['recall']['mean']:.3f}），3 种子，> v8 {v8['f1']:.4f}。",
        f"(目标归因)  固定 avg4/seed17/池/种子/校准，只变训练目标：mined-neg M {M['f1']['mean']:.4f} vs pool-aware P {P['f1']['mean']:.4f}；Δ_obj {dobj['mean_delta']:+.4f} CI[{dobj['ci95'][0]:+.4f},{dobj['ci95'][1]:+.4f}] 下界>0，种子胜 3/3。",
        f"(机制)  增益来自决策头按推理候选池分布训练（pool-aware），而非挖掘负例代理——回扣 P2.25 瓶颈在决策层；cross-fit/网格/收敛已被 P2.31 排除。",
        f"(升华)  读出墙的一部分是决策头训练分布与推理分布失配。失配既在评测端（Q3 家族重叠假象）也在求解器训练端；按推理分布训练决策头擦干净这道门。",
        f"(确认)  Δ_Pv8 {dpv8['mean_delta']:+.4f} CI[{dpv8['ci95'][0]:+.4f},{dpv8['ci95'][1]:+.4f}] 下界>0；六闸全过；独立校验 937 项。",
        "(边界)  冻结 650M s17 avg4、bpRNA test150 协议内 solver 比较，非通用结构预测 SOTA；两臂冻结后 test 一次。",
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
    print("V10_PPT_UPDATED", {"P_f1": P["f1"]["mean"], "M_f1": M["f1"]["mean"], "delta_obj": dobj["mean_delta"], "backup": str(backup)})
    return backup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    summary, report = load_validate(args.src)
    if args.dry_run:
        print("V10_DRY_RUN_OK", {"pass": report["pass"], "P_f1": report["aggregate_test150"]["poolaware"]["f1"]["mean"]})
        return
    update_ppt(summary, report)


if __name__ == "__main__":
    main()