#!/usr/bin/env python3
from __future__ import annotations

"""P2.36 v11 收口（fail-closed）：仅当独立校验 verification_pass=true 且预注册 pass=true
才更新 PPT 第11页与 fig4d_solver_v11。只读 results/P2_36_solver_v11/ 冻结产物与报告。
任何校验失败非零退出，PPT 一个字节都不写。改 PPT 前备份，保存后重开验证。
pass=false 时本脚本拒绝运行（阴性结果走补充材料登记，不动主线 PPT）。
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
SRC = ROOT / "补证_P2_20261125/results/P2_36_solver_v11"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIGDIR = ROOT / "figs_v6"
FIG_NAME = "fig4d_solver_v11.png"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3B, 0x63)
INK = RGBColor(0x33, 0x33, 0x33)
BLUE = "#0F4D92"
ARMS = ["R1K10", "R2K10", "R1K20", "R2K20"]
ARM_LABEL = {"R1K10": "R1K10\n(v10, teacher pool)", "R2K10": "R2K10\n(self-consistent)",
             "R1K20": "R1K20\n(teacher K=20)", "R2K20": "R2K20\n(self K=20)"}
GATE_NAMES = ["repro_R1K10_all_seeds", "cand_f1_ge_R1K10_plus_margin", "delta_cand_ci_lower_gt_0",
              "cand_precision_ge_R1K10_minus_margin", "cand_recall_ge_R1K10_minus_margin",
              "seed_wins_cand_ge_2of3"]
REQUIRED = ["summary.json", "p2_36_report.json", "p2_36_report.md", "provenance.json", "freeze_manifest.json", "predictions.jsonl"]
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
        raise RuntimeError("P2.36 outputs incomplete: " + ", ".join(missing))
    summary = json.loads((src / "summary.json").read_text())
    report = json.loads((src / "p2_36_report.json").read_text())
    prov = json.loads((src / "provenance.json").read_text())
    md = (src / "p2_36_report.md").read_text()
    if summary.get("smoke") is not False or report.get("verification_pass") is not True or summary.get("pass") is not True:
        raise RuntimeError("P2.36 preregistered pass is false (or smoke/verification failed); refusing SOTA/PPT update")
    if report.get("n_fail") != 0:
        raise RuntimeError("P2.36 independent report has failures; refusing update")
    if "pass = **True**" not in md:
        raise RuntimeError("report markdown does not register pass = True")
    if prov.get("freeze_manifest_sha256") != sha256_file(src / "freeze_manifest.json"):
        raise RuntimeError("freeze manifest hash mismatch")
    if set(summary.get("gates", {})) != set(GATE_NAMES):
        raise RuntimeError("summary gate set mismatch")
    for g in GATE_NAMES:
        if summary["gates"][g] is not True or report["gates"][g] is not True:
            raise RuntimeError(f"gate {g} not PASS")
    cand = summary["candidate_arm"]
    if cand != report["candidate_arm"] or cand not in ("R2K10", "R1K20", "R2K20"):
        raise RuntimeError("candidate arm mismatch")
    for arm in ARMS:
        for k in ("f1", "precision", "recall"):
            close(summary["aggregate_test150"][arm][k]["mean"], report["aggregate_test150"][arm][k]["mean"], f"agg {arm} {k}")
    for name in ("delta_self10", "delta_K20", "delta_self20", "delta_cand"):
        close(summary["paired_bootstrap_test150"][name]["mean_delta"], report["paired_bootstrap_test150"][name]["mean_delta"], f"paired {name}")
    return summary, report


def make_fig(summary, outpath):
    agg = summary["aggregate_test150"]
    paired = summary["paired_bootstrap_test150"]
    cand = summary["candidate_arm"]
    v8 = summary["v8_reference"]["f1"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    means = [agg[a]["f1"]["mean"] for a in ARMS]
    sds = [agg[a]["f1"]["sd"] for a in ARMS]
    colors = [BLUE if a == cand else ("#5B84B1" if a == "R1K10" else "#9AA5B1") for a in ARMS]
    x = np.arange(len(ARMS))
    ax1.bar(x, means, yerr=sds, color=colors, capsize=4, alpha=0.9, zorder=3)
    ax1.axhline(v8, color="#C0392B", lw=1.0, ls=":")
    ax1.text(len(ARMS) - 0.45, v8 + 0.004, f"v8 = {v8:.3f}", color="#C0392B", fontsize=8, ha="right")
    ax1.set_xticks(x)
    ax1.set_xticklabels([ARM_LABEL[a] for a in ARMS], fontsize=7.5)
    ax1.set_ylabel("test150 pair-F1 (mean±SD, 3 seeds)")
    lo = min(means) - max(sds) - 0.04
    ax1.set_ylim(max(0.3, lo), max(means) + max(sds) + 0.05)
    for i, m in enumerate(means):
        ax1.text(i, m + sds[i] + 0.006, f"{m:.3f}", ha="center", fontsize=8.5)
    ax1.set_title(f"Pool self-consistency × K expansion (candidate: {cand})", loc="left", fontweight="bold", fontsize=10)
    names = ["delta_self10", "delta_K20", "delta_self20", "delta_cand"]
    lbl = ["self-consistency\nR2K10 − R1K10", "K expansion\nR1K20 − R1K10",
           "self-consistency K20\nR2K20 − R1K20", f"candidate − v10\n{cand} − R1K10"]
    y = np.arange(len(names))[::-1]
    for yi, name in zip(y, names):
        p = paired[name]
        m, lo2, hi = p["mean_delta"], p["ci95"][0], p["ci95"][1]
        c = BLUE if name == "delta_cand" else "#5B84B1"
        ax2.plot([lo2, hi], [yi, yi], "-", color=c, lw=2)
        ax2.plot([m], [yi], "o", color=c, ms=7)
        ax2.text(hi + 0.002, yi, f"{m:+.3f} [{lo2:+.3f},{hi:+.3f}]", va="center", fontsize=8)
    ax2.axvline(0, color="#333333", lw=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbl, fontsize=8)
    ax2.set_xlabel("paired ΔF1 (sequence-bootstrap 95% CI)")
    allci = [paired[n]["ci95"] for n in names]
    ax2.set_xlim(min(c[0] for c in allci) - 0.015, max(c[1] for c in allci) + 0.035)
    ax2.set_title("Deployment-pipeline contrasts (freeze-before-test)", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    fig.savefig(str(outpath).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def update_ppt(summary, report):
    agg = summary["aggregate_test150"]
    paired = summary["paired_bootstrap_test150"]
    cand = summary["candidate_arm"]
    C = agg[cand]
    B = agg["R1K10"]
    v8 = summary["v8_reference"]
    figpath = FIGDIR / FIG_NAME
    make_fig(summary, figpath)
    prs = Presentation(PPT)
    slide = prs.slides[10]
    shapes = list(slide.shapes)
    title = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 4"))
    subtitle = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("固定知识供给"))
    panel = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("(v10 SOTA)"))
    pic = next(sh for sh in shapes if sh.shape_type == 13)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PPT.with_name(f"{PPT.stem}_before_v11_{stamp}{PPT.suffix}")
    shutil.copy2(PPT, backup)

    title.text_frame.paragraphs[0].runs[0].text = "结果 4 · 求解器统一对照与提出方法（v11）"
    subtitle.text_frame.paragraphs[0].runs[0].text = "固定知识供给，只改变求解器：统一协议 + 目标归因 + 池自洽迭代×K扩容（v11）"
    dc = paired["delta_cand"]
    ds = paired["delta_self10"]
    dk = paired["delta_K20"]
    mech = {"R2K10": "自洽迭代：用学生自产候选池重训决策头（训练分布=自身推理分布）",
            "R1K20": "K扩容：pool-aware 目标下 top-20 池训练+推理，兑现召回余量（0.893→0.944）",
            "R2K20": "自洽迭代×K扩容联合：学生自产 top-20 池重训+自洽部署"}[cand]
    lines = [
        f"(v11 SOTA)  {cand}：test150 pair-F1 {C['f1']['mean']:.4f}±{C['f1']['sd']:.4f}（P {C['precision']['mean']:.3f}/R {C['recall']['mean']:.3f}），3 种子，> v10 {B['f1']['mean']:.4f} > v8 {v8['f1']:.4f}。",
        f"(主张端点)  Δ_cand {dc['mean_delta']:+.4f} CI[{dc['ci95'][0]:+.4f},{dc['ci95'][1]:+.4f}] 下界>0；种子胜 {summary['seed_wins_cand_over_R1K10']}/3；六闸全过；独立校验 {report['n_checks']} 项 0 失败。",
        f"(析因)  自洽 Δ_self10 {ds['mean_delta']:+.4f} CI[{ds['ci95'][0]:+.4f},{ds['ci95'][1]:+.4f}]；K扩容 Δ_K20 {dk['mean_delta']:+.4f} CI[{dk['ci95'][0]:+.4f},{dk['ci95'][1]:+.4f}]。候选臂按 validation 选定、冻结后 test 一次。",
        f"(机制)  {mech}——回扣 P2.25 瓶颈在决策层、P2.32 训练分布匹配是因果增益；v10 残留的\u201c老师池≠学生推理池\u201d失配被进一步擦除。",
        "(升华)  供给×读出之外，读出端训练分布与推理分布的匹配是可迭代擦除的第三类失配；求解器是分离两道门的实验仪器，也是检验\u201c知识在而读不出\u201d的操作化探针。",
        "(边界)  冻结 650M s17 avg4、bpRNA test150 协议内 solver 比较，非通用结构预测 SOTA；R1K10 逐位复现 v10（P2.32 P）。",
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
    if not any(sh.has_text_frame and sh.text_frame.text.strip().startswith("结果 4 · 求解器统一对照与提出方法（v11）") for sh in cs.shapes):
        raise RuntimeError("saved PPT title verification failed")
    if not any(sh.shape_type == 13 for sh in cs.shapes):
        raise RuntimeError("saved PPT picture verification failed")
    print("V11_PPT_UPDATED", {"cand": cand, "cand_f1": C["f1"]["mean"], "R1K10_f1": B["f1"]["mean"], "delta_cand": dc["mean_delta"], "backup": str(backup)})
    return backup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    summary, report = load_validate(args.src)
    if args.dry_run:
        print("V11_DRY_RUN_OK", {"pass": report["pass"], "cand": summary["candidate_arm"], "cand_f1": summary["aggregate_test150"][summary["candidate_arm"]]["f1"]["mean"]})
        return
    update_ppt(summary, report)


if __name__ == "__main__":
    main()