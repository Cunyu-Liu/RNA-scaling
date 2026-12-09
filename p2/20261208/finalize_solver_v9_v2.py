#!/usr/bin/env python3
from __future__ import annotations

"""P2.27 v2（v9 修订版）PPT 收口脚本，fail-closed。

只读 `results/P2_27_solver_v9_v2/` 的五个产物：
solver_v9_listwise_v2.json / p2_27_v2_analysis.json / p2_27_v2_analysis.md /
provenance.json / freeze_manifest.json，以及 P2.28 summary.json 的 v8 参照。

全部校验通过才允许更新（任何一项失败立即拒绝，非零退出，PPT 一个字节都不写）：
- analysis.pass=true 且 summary.pass=true，十项预注册闸逐条 PASS；
- 3 seeds {2701,2702,2703} × 2 臂齐全，summary/analysis 逐 seed、aggregate、
  paired CI 交叉一致；paired Δ_lp/Δ_lv8 CI 下界均 > 0（2000 draws）；
- v8 参照 = P2.28 v8_calibrated_frozen test150 F1 0.566825（对 P2.28 summary 核对）；
- 非 smoke；freeze manifest 文件 sha 与 summary/provenance 登记一致，
  analysis 登记的输入 sha 与现场文件重算一致；integrity_checks 全 ok；
- PPT 第 11 页当前仍为 P2.28 状态（标题逐字匹配、右栏锚点、图哈希 =
  fig4d_solver_benchmark.png）。

全部校验通过后再调用 figs_v6/fig4d_solver_v9_v2.py 生成 v9 图（消费同一份
analysis + P2.28 summary，图脚本自身 fail-closed）；图生成失败立即拒绝，
PPT 一个字节都不写。

更新内容：备份 PPT；第 11 页标题/副标题/右栏写入 v9 v2 结果（mean±SD、
Δ_lp/Δ_lv8 与 CI、precision/recall、cross-fit 说明）；第 11 页图片原位替换为
fig4d_solver_v9_v2.png（左：3 seed 散点+mean±SD；右：listwise vs v8 配对
ΔF1 bootstrap CI；v8 参考线 0.566825；SOTA 星标仅在 pass=true 时出现）。
保存后重开验证：页数、其余页文本、标题/副标题、右栏 6 段与关键数字、
图哈希 = 新生成 v9 图、备份哈希。

--self-test 在临时目录构造合成产物 + 临时 PPT 副本，走成功路径与多条
fail-closed 路径（子进程验证非零退出且 PPT SHA 不变）；不写真实结果目录、
不改真实 PPT。结果未出时不得对真实 PPT 运行本脚本。
"""

import argparse
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Pt

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_27_solver_v9_v2"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
P28 = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark"
FIG = ROOT / "figs_v6/fig4d_solver_benchmark.png"
FIG_SCRIPT = ROOT / "figs_v6/fig4d_solver_v9_v2.py"
FIG_OUTDIR = ROOT / "figs_v6"
V9_FIG_NAME = "fig4d_solver_v9_v2.png"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3B, 0x63)
INK = RGBColor(0x33, 0x33, 0x33)

SEEDS = [2701, 2702, 2703]
ARMS = ["pointwise_pool", "listwise_pool_v9"]
POINTWISE, LISTWISE = ARMS
METRICS = ("f1", "precision", "recall")
PAIRED_CI_SEEDS = {"listwise_minus_pointwise": 2791, "listwise_minus_v8": 2792}
PAIRED_NAMES = list(PAIRED_CI_SEEDS)
GATE_NAMES = [
    "val_f1_listwise_ge_pointwise",
    "test_f1_listwise_ge_pointwise_plus_0.01",
    "test_f1_listwise_ge_v8_plus_0.01",
    "paired_ci_lp_lower_gt_0",
    "paired_ci_lv8_lower_gt_0",
    "precision_vs_pointwise",
    "precision_vs_v8",
    "recall_vs_pointwise",
    "recall_vs_v8",
    "seed_wins_ge_2of3",
]
V8_F1 = 0.566825
TOL = 1e-9
REQUIRED_FILES = [
    "solver_v9_listwise_v2.json",
    "p2_27_v2_analysis.json",
    "p2_27_v2_analysis.md",
    "provenance.json",
    "freeze_manifest.json",
]
HASH_REGISTERED = ["solver_v9_listwise_v2.json", "freeze_manifest.json", "provenance.json"]

P228_TITLE = "结果 4 · 不同求解器对照与提出方法"
P228_SUBTITLE_PREFIX = "固定知识供给"
PANEL_ANCHOR = "(统一协议)"
SLIDE_NUMBER = 11
NEW_TITLE = "结果 4 · 求解器统一对照与 v9 v2（cross-fit listwise）"
NEW_SUBTITLE = "固定知识供给，只改变求解器：11 臂统一协议 + v9 v2 三种子配对修订"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def style_run(run, size, bold=False, color=INK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = FONT
    run.font.color.rgb = color


def close(a: float, b: float, label: str, tol: float = TOL) -> None:
    if not (math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= tol):
        raise RuntimeError(f"{label}: {a} vs {b}")


def load_and_validate(src: Path, p28_dir: Path) -> tuple[dict, dict]:
    missing = [str(src / name) for name in REQUIRED_FILES if not (src / name).exists()]
    if missing:
        raise RuntimeError("P2.27 v2 outputs incomplete: " + ", ".join(missing))
    summary = json.loads((src / "solver_v9_listwise_v2.json").read_text())
    analysis = json.loads((src / "p2_27_v2_analysis.json").read_text())
    prov = json.loads((src / "provenance.json").read_text())
    freeze = json.loads((src / "freeze_manifest.json").read_text())
    md = (src / "p2_27_v2_analysis.md").read_text()
    if "预注册 pass = **True**" not in md:
        raise RuntimeError("analysis markdown does not register pass = True")

    if summary.get("pass") is not True or analysis.get("pass") is not True:
        raise RuntimeError("P2.27 v2 preregistered pass is false; refusing SOTA/PPT update")
    for label, doc in (("summary", summary), ("analysis", analysis), ("provenance", prov)):
        if doc.get("smoke") is not False:
            raise RuntimeError(f"{label} is a smoke run; refusing PPT update")
    if not str(summary.get("protocol", "")).startswith("P2.27-v2"):
        raise RuntimeError("summary protocol is not P2.27-v2")
    if prov.get("protocol") != "P2.27-v2" or freeze.get("protocol") != "P2.27-v2":
        raise RuntimeError("provenance/freeze protocol is not P2.27-v2")

    agates = analysis.get("gates")
    if not isinstance(agates, list) or len(agates) != len(GATE_NAMES):
        raise RuntimeError("analysis must register exactly the 10 preregistered gates")
    if {g.get("gate") for g in agates} != set(GATE_NAMES):
        raise RuntimeError("analysis gate name set mismatch")
    for g in agates:
        if g.get("ok") is not True:
            raise RuntimeError(f"analysis gate {g.get('gate')} is not PASS")
    sgates = summary.get("gates")
    if not isinstance(sgates, dict) or set(sgates) != set(GATE_NAMES):
        raise RuntimeError("summary gate key set mismatch")
    for name in GATE_NAMES:
        if sgates[name] is not True:
            raise RuntimeError(f"summary gate {name} is not true")

    expected_seeds = {str(s) for s in SEEDS}
    if set(summary.get("per_seed", {})) != expected_seeds or set(analysis.get("per_seed", {})) != expected_seeds:
        raise RuntimeError("3 seeds {2701,2702,2703} must be complete in summary and analysis")
    if freeze.get("seeds") != SEEDS or summary.get("training_protocol", {}).get("seeds") != SEEDS:
        raise RuntimeError("freeze/training protocol seed list mismatch")
    expected_models = {f"{arm}_seed{seed}" for seed in SEEDS for arm in ARMS}
    if set(freeze.get("models", {})) != expected_models or set(prov.get("models", {})) != expected_models:
        raise RuntimeError("freeze/provenance must register exactly 6 models (3 seeds x 2 arms)")
    for seed in SEEDS:
        for arm in ARMS:
            for label, doc in (("summary", summary), ("analysis", analysis)):
                block = doc["per_seed"][str(seed)].get(arm)
                if not isinstance(block, dict) or not isinstance(block.get("validation"), dict) or not isinstance(block.get("test150"), dict):
                    raise RuntimeError(f"{label} per_seed block missing for seed{seed} {arm}")
                for split_key in ("validation", "test150"):
                    for k in METRICS:
                        if k not in block[split_key]:
                            raise RuntimeError(f"{label} per_seed seed{seed} {arm} {split_key} missing {k}")
            for split_key in ("validation", "test150"):
                for k in METRICS:
                    close(summary["per_seed"][str(seed)][arm][split_key][k],
                          analysis["per_seed"][str(seed)][arm][split_key][k],
                          f"per_seed seed{seed} {arm} {split_key} {k} summary/analysis mismatch")

    if analysis.get("split") != {"n_train": 900, "n_val": 100, "n_test": 150}:
        raise RuntimeError("analysis split must be 900/100/test150")
    split = summary.get("split", {})
    if (split.get("n_train"), split.get("n_val"), split.get("n_test")) != (900, 100, 150):
        raise RuntimeError("summary split must be 900/100/test150")
    if split.get("seed") != 17 or prov.get("split", {}).get("seed") != 17:
        raise RuntimeError("split seed must be 17")

    ap = analysis.get("paired_bootstrap_test150", {})
    sp = summary.get("paired_bootstrap_test150", {})
    if ap.get("draws") != 2000 or sp.get("draws") != 2000:
        raise RuntimeError("paired bootstrap must use 2000 draws")
    if ap.get("seeds") != PAIRED_CI_SEEDS or sp.get("seeds") != PAIRED_CI_SEEDS:
        raise RuntimeError("paired bootstrap seed registration mismatch")
    for name in PAIRED_NAMES:
        a, s = ap.get(name), sp.get("seed_mean", {}).get(name)
        if not isinstance(a, dict) or not isinstance(s, dict):
            raise RuntimeError(f"paired block missing for {name}")
        if not (a["ci95"][0] > 0):
            raise RuntimeError(f"paired CI lower bound for {name} is not > 0")
        if not (a["mean_delta"] > 0):
            raise RuntimeError(f"paired mean delta for {name} is not > 0")
        close(a["mean_delta"], s["mean_delta"], f"paired {name} mean summary/analysis mismatch")
        for bi in range(2):
            close(a["ci95"][bi], s["ci95"][bi], f"paired {name} ci[{bi}] summary/analysis mismatch")

    av, sv = analysis.get("v8_reference", {}), summary.get("v8_reference", {})
    if abs(av.get("f1", float("nan")) - V8_F1) > 5e-7:
        raise RuntimeError(f"v8 reference F1 {av.get('f1')} != preregistered {V8_F1}")
    if "P2_28_solver_benchmark" not in av.get("source", ""):
        raise RuntimeError("v8 reference must come from P2_28_solver_benchmark")
    for k in METRICS:
        close(av[k], sv[k], f"v8 reference {k} summary/analysis mismatch")
    p28_summary_path = p28_dir / "summary.json"
    if not p28_summary_path.exists():
        raise RuntimeError(f"P2.28 summary missing: {p28_summary_path}")
    p28_block = json.loads(p28_summary_path.read_text())["arms"]["v8_calibrated_frozen"]["test150"]
    if abs(p28_block["f1"] - V8_F1) > 5e-7:
        raise RuntimeError(f"P2.28 v8 test150 F1 {p28_block['f1']} != {V8_F1}")
    for k in METRICS:
        close(av[k], p28_block[k], f"v8 reference {k} vs P2.28 summary mismatch")

    for split_key in ("validation", "test150"):
        for arm in ARMS:
            for k in METRICS:
                sa = summary["aggregate"][split_key][arm][k]
                aa = analysis["aggregate"][split_key][arm][k]
                close(sa["mean"], aa["mean"], f"aggregate {split_key} {arm} {k} mean mismatch")
                close(sa["sd"], aa["sd"], f"aggregate {split_key} {arm} {k} sd mismatch")
                if len(aa.get("per_seed", [])) != len(SEEDS):
                    raise RuntimeError(f"aggregate {split_key} {arm} {k} must cover 3 seeds")
                for seed, value in zip(SEEDS, aa["per_seed"]):
                    close(value, summary["per_seed"][str(seed)][arm][split_key][k],
                          f"aggregate per_seed {split_key} {arm} {k} seed{seed} mismatch")

    wins_a = analysis.get("seed_wins_listwise_over_pointwise")
    wins_s = summary.get("seed_wins_listwise_over_pointwise")
    if wins_a != wins_s or not isinstance(wins_a, int) or not (2 <= wins_a <= 3):
        raise RuntimeError("seed wins must agree and be >= 2/3")

    integrity = analysis.get("integrity_checks")
    if not isinstance(integrity, list) or not integrity or any(c.get("ok") is not True for c in integrity):
        raise RuntimeError("analysis integrity_checks must be non-empty and all ok")

    freeze_sha = sha256_file(src / "freeze_manifest.json")
    if summary.get("freeze_manifest_sha256") != freeze_sha or prov.get("freeze_manifest_sha256") != freeze_sha:
        raise RuntimeError("freeze manifest file sha does not match summary/provenance registration")
    for name in HASH_REGISTERED:
        registered = analysis.get("inputs", {}).get(name, {}).get("sha256")
        if registered != sha256_file(src / name):
            raise RuntimeError(f"analysis-registered input sha mismatch for {name}")
    return summary, analysis


def locate_p228_slide(prs: Presentation):
    matches = [i for i, slide in enumerate(prs.slides)
               if any(sh.has_text_frame and sh.text_frame.text.strip() == P228_TITLE for sh in slide.shapes)]
    if len(matches) != 1:
        raise RuntimeError("PPT no longer carries the P2.28 title on exactly one slide; refusing update")
    idx = matches[0]
    if idx != SLIDE_NUMBER - 1:
        raise RuntimeError(f"P2.28 solver slide is page {idx + 1}, expected page {SLIDE_NUMBER}")
    slide = prs.slides[idx]
    title_sh = subtitle_sh = panel_sh = None
    pics = []
    for sh in slide.shapes:
        if sh.shape_type == 13:
            pics.append(sh)
        if not sh.has_text_frame:
            continue
        text = sh.text_frame.text.strip()
        if text == P228_TITLE:
            title_sh = sh
        elif text.startswith(P228_SUBTITLE_PREFIX):
            subtitle_sh = sh
        elif text.startswith(PANEL_ANCHOR):
            panel_sh = sh
    if title_sh is None or subtitle_sh is None or panel_sh is None:
        raise RuntimeError("P2.28 title/subtitle/right-panel anchors not all present")
    if not FIG.exists():
        raise RuntimeError(f"benchmark figure missing: {FIG}")
    fig_sha = sha256_file(FIG)
    if len(pics) != 1 or hashlib.sha256(pics[0].image.blob).hexdigest() != fig_sha:
        raise RuntimeError("slide picture is not the P2.28 unified benchmark figure; refusing update")
    return idx, slide, title_sh, subtitle_sh, panel_sh, fig_sha


def build_panel(analysis: dict) -> list[tuple[str, str]]:
    agg = analysis["aggregate"]["test150"]
    lw, pw = agg[LISTWISE], agg[POINTWISE]
    paired = analysis["paired_bootstrap_test150"]
    lp, lv8 = paired["listwise_minus_pointwise"], paired["listwise_minus_v8"]
    wins = analysis["seed_wins_listwise_over_pointwise"]
    v8_f1 = analysis["v8_reference"]["f1"]
    return [
        (
            "(统一协议)  ",
            "冻结RNA-Sc-650M_s17四层平均表征，知识供给不变；seed17划分900/100/test150；epoch与阈值只在val选择，冻结后test仅评一次。",
        ),
        (
            "(求解器数值)  ",
            "test150 pair-F1：v3_full 0.535≈S2 0.535；−multilayer 0.466、−distance 0.522；S1贪心0.377、v2硬互补0.295；S0 0.032构造下界、Oracle=1.0上界，均不参与排名。",
        ),
        (
            "(提出V8)  ",
            f"v8决策校准{v8_f1:.3f}（P 0.548/R 0.632）居11臂之首；v7联合打分0.547第二；温度+长度/距离分层校准只在val拟合。",
        ),
        (
            "(V9 v2结果)  ",
            f"3种子mean±SD：listwise {lw['f1']['mean']:.4f}±{lw['f1']['sd']:.4f} vs pointwise {pw['f1']['mean']:.4f}±{pw['f1']['sd']:.4f}（v8 {v8_f1:.3f}）；"
            f"Δ_lp {lp['mean_delta']:+.4f} CI[{lp['ci95'][0]:+.4f},{lp['ci95'][1]:+.4f}]、Δ_lv8 {lv8['mean_delta']:+.4f} CI[{lv8['ci95'][0]:+.4f},{lv8['ci95'][1]:+.4f}]，下界均>0；"
            f"P {lw['precision']['mean']:.3f}/R {lw['recall']['mean']:.3f}；种子占优{wins}/3，十项闸全PASS。",
        ),
        (
            "(cross-fit说明)  ",
            "train900池3-fold cross-fitting重建（每折老师用其余600条、从未见过该折），消除in-sample泄漏；val/test池用冻结full v7；种子2701/2702/2703严格配对，6模型冻结后test恰评一次。图为v9 v2三种子散点+配对ΔF1 CI（fig4d_solver_v9_v2），v8参考线0.566825。",
        ),
        (
            "(边界)  ",
            "冻结表征、bpRNA test150协议的求解器对照，非通用结构预测SOTA；P2.25候选天花板（K10召回0.893）仍约束F1；cross-fitting只消除train池泄漏。",
        ),
    ]


def run(src: Path, ppt: Path, p28_dir: Path, fig_script: Path = FIG_SCRIPT, fig_outdir: Path = FIG_OUTDIR) -> dict:
    summary, analysis = load_and_validate(src, p28_dir)
    if not ppt.exists():
        raise RuntimeError(f"PPT missing: {ppt}")
    pre_sha = sha256_file(ppt)
    prs = Presentation(str(ppt))
    n_slides = len(prs.slides)
    idx, slide, title_sh, subtitle_sh, panel_sh, fig_sha = locate_p228_slide(prs)
    other_texts = {i: [sh.text_frame.text for sh in s.shapes if sh.has_text_frame]
                   for i, s in enumerate(prs.slides) if i != idx}
    panel = build_panel(analysis)

    proc = subprocess.run([sys.executable, str(fig_script),
                           "--analysis", str(src / "p2_27_v2_analysis.json"),
                           "--p28-summary", str(p28_dir / "summary.json"),
                           "--outdir", str(fig_outdir)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("v9 figure generation failed; refusing PPT update: "
                           + (proc.stderr.strip() or proc.stdout.strip())[-600:])
    v9_fig = fig_outdir / V9_FIG_NAME
    if not v9_fig.exists():
        raise RuntimeError(f"v9 figure script succeeded but {v9_fig} is missing; refusing PPT update")
    v9_sha = sha256_file(v9_fig)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = ppt.with_name(f"{ppt.stem}_before_v9v2_{stamp}{ppt.suffix}")
    shutil.copy2(ppt, backup)

    if not title_sh.text_frame.paragraphs[0].runs or not subtitle_sh.text_frame.paragraphs[0].runs:
        raise RuntimeError("title/subtitle shape has no run to update")
    title_sh.text_frame.paragraphs[0].runs[0].text = NEW_TITLE
    subtitle_sh.text_frame.paragraphs[0].runs[0].text = NEW_SUBTITLE

    tf = panel_sh.text_frame
    for para in list(tf.paragraphs)[1:]:
        para._p.getparent().remove(para._p)
    first = tf.paragraphs[0]
    for run_obj in list(first.runs):
        run_obj._r.getparent().remove(run_obj._r)
    for i, (header, body) in enumerate(panel):
        para = first if i == 0 else tf.add_paragraph()
        para.space_after = Pt(4)
        para.line_spacing = 1.0
        rh = para.add_run()
        rh.text = header
        style_run(rh, 12, True, NAVY)
        rb = para.add_run()
        rb.text = body
        style_run(rb, 10.5, False, INK)

    old_pic = next(sh for sh in slide.shapes if sh.shape_type == 13)
    slide.shapes.add_picture(str(v9_fig), old_pic.left, old_pic.top, width=old_pic.width, height=old_pic.height)
    old_pic._element.getparent().remove(old_pic._element)

    prs.save(str(ppt))

    check = Presentation(str(ppt))
    if len(check.slides) != n_slides:
        raise RuntimeError("slide count changed after save")
    for i, texts in other_texts.items():
        now = [sh.text_frame.text for sh in check.slides[i].shapes if sh.has_text_frame]
        if now != texts:
            raise RuntimeError(f"slide {i + 1} text changed unexpectedly")
    saved = check.slides[idx]
    texts = [sh.text_frame.text for sh in saved.shapes if sh.has_text_frame]
    if not any(t.strip() == NEW_TITLE for t in texts):
        raise RuntimeError("saved title verification failed")
    if not any(t.strip() == NEW_SUBTITLE for t in texts):
        raise RuntimeError("saved subtitle verification failed")
    panel_text = next((t for t in texts if t.strip().startswith(PANEL_ANCHOR)), None)
    if panel_text is None:
        raise RuntimeError("saved right panel missing")
    for header, _ in panel:
        if header.strip() not in panel_text:
            raise RuntimeError(f"saved panel missing section {header}")
    if len([ln for ln in panel_text.splitlines() if ln.strip()]) != len(panel):
        raise RuntimeError(f"saved right panel must have exactly {len(panel)} paragraphs")
    agg = analysis["aggregate"]["test150"][LISTWISE]
    paired = analysis["paired_bootstrap_test150"]
    keys = [f"{agg['f1']['mean']:.4f}", f"{agg['f1']['sd']:.4f}", "Δ_lp", "Δ_lv8",
            f"{paired['listwise_minus_pointwise']['ci95'][0]:+.4f}",
            f"{paired['listwise_minus_v8']['ci95'][0]:+.4f}",
            "cross-fit", "3-fold", "PASS", "fig4d_solver_v9_v2"]
    for key in keys:
        if key not in panel_text:
            raise RuntimeError(f"saved panel missing key text {key}")
    pics = [sh for sh in saved.shapes if sh.shape_type == 13]
    if len(pics) != 1 or hashlib.sha256(pics[0].image.blob).hexdigest() != v9_sha:
        raise RuntimeError("saved picture is not the freshly generated v9 v2 figure")
    if sha256_file(backup) != pre_sha:
        raise RuntimeError("backup does not match pre-update PPT")
    return {
        "backup": str(backup),
        "figure_sha256": v9_sha,
        "figure_path": str(v9_fig),
        "p228_figure_sha256": fig_sha,
        "test150_f1_mean_sd": {arm: analysis["aggregate"]["test150"][arm]["f1"] for arm in ARMS},
        "paired": {name: {"mean": paired[name]["mean_delta"], "ci95": paired[name]["ci95"]} for name in PAIRED_NAMES},
        "precision": agg["precision"]["mean"],
        "recall": agg["recall"]["mean"],
        "seed_wins": analysis["seed_wins_listwise_over_pointwise"],
        "v8_reference_f1": analysis["v8_reference"]["f1"],
    }


def build_fixture(root: Path) -> tuple[Path, Path]:
    """合成一套内部一致、非 smoke 口径的产物，仅供 --self-test；不写真实结果目录。"""
    src = root / "P2_27_solver_v9_v2"
    p28 = root / "P2_28_solver_benchmark"
    src.mkdir(parents=True)
    p28.mkdir(parents=True)
    v8 = {"f1": V8_F1, "precision": 0.548112, "recall": 0.631609}
    per_seed_vals = {
        LISTWISE: {"test150": {"f1": [0.6012, 0.5987, 0.6041], "precision": [0.580, 0.577, 0.583], "recall": [0.632, 0.629, 0.635]},
                   "validation": {"f1": [0.590, 0.588, 0.592], "precision": [0.570, 0.568, 0.572], "recall": [0.620, 0.618, 0.622]}},
        POINTWISE: {"test150": {"f1": [0.5523, 0.5498, 0.5551], "precision": [0.531, 0.529, 0.533], "recall": [0.582, 0.579, 0.585]},
                    "validation": {"f1": [0.545, 0.543, 0.547], "precision": [0.524, 0.522, 0.526], "recall": [0.573, 0.571, 0.575]}},
    }
    per_seed = {}
    for seed in SEEDS:
        per_seed[str(seed)] = {}
        for arm in ARMS:
            block = {"training": {"objective": "pointwise" if arm == POINTWISE else "listwise", "init_seed": seed,
                                  "best_epoch": 5, "best_val_loss": 0.2, "skipped_no_true_in_pool": {"train": 10, "val": 1}, "curve": []},
                     "checkpoint": f"jointmlp_{'pointwise' if arm == POINTWISE else 'listwise'}_seed{seed}.pt",
                     "selected_params": {"temperature": 1.0, "length_thresholds": [0.0, 0.0, 0.0], "distance_offsets": [0.0, 0.0, 0.0]},
                     "boundary": {}}
            for split_key in ("validation", "test150"):
                block[split_key] = {k: per_seed_vals[arm][split_key][k][SEEDS.index(seed)] for k in METRICS}
                block[split_key]["f1_ci95"] = [block[split_key]["f1"] - 0.03, block[split_key]["f1"] + 0.03]
            per_seed[str(seed)][arm] = block
    aggregate = {}
    for split_key in ("validation", "test150"):
        aggregate[split_key] = {arm: {k: {"mean": statistics.mean(per_seed_vals[arm][split_key][k]),
                                          "sd": statistics.stdev(per_seed_vals[arm][split_key][k]),
                                          "per_seed": per_seed_vals[arm][split_key][k]} for k in METRICS} for arm in ARMS}
    lw_mean = aggregate["test150"][LISTWISE]["f1"]["mean"]
    pw_mean = aggregate["test150"][POINTWISE]["f1"]["mean"]
    paired = {
        "listwise_minus_pointwise": {"mean_delta": lw_mean - pw_mean, "ci95": [0.0312, 0.0671], "positive_fraction": 0.9},
        "listwise_minus_v8": {"mean_delta": lw_mean - V8_F1, "ci95": [0.0163, 0.0524], "positive_fraction": 0.85},
    }
    per_seed_paired = {str(seed): {"mean_delta": per_seed_vals[LISTWISE]["test150"]["f1"][i] - per_seed_vals[POINTWISE]["test150"]["f1"][i],
                                   "ci95": [0.02, 0.07]} for i, seed in enumerate(SEEDS)}
    gates = {name: True for name in GATE_NAMES}
    models = {f"{arm}_seed{seed}": {"best_epoch": 5, "best_val_loss": 0.2,
                                    "selected_params": per_seed[str(seed)][arm]["selected_params"],
                                    "checkpoint_sha256": "synthetic"} for seed in SEEDS for arm in ARMS}
    freeze = {"protocol": "P2.27-v2", "seeds": SEEDS,
              "teacher": {"base_seed": 2710, "epochs": 6, "folds": 3, "checkpoints": {}},
              "temperature_grid": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0],
              "threshold_grid": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
              "splits": {}, "pool_signatures": {}, "models": models}
    (src / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1))
    freeze_sha = sha256_file(src / "freeze_manifest.json")
    v8_ref = {"source": "P2_28_solver_benchmark/predictions.jsonl (v8_calibrated_frozen)", **v8, "p2_26_registered_f1": V8_F1}
    summary = {
        "protocol": "P2.27-v2; synthetic finalize self-test fixture", "smoke": False,
        "split": {"seed": 17, "n_train": 900, "n_val": 100, "n_test": 150},
        "cross_fit": {"n_folds": 3, "teacher_epochs": 6, "teacher_base_seed": 2710, "folds": {}},
        "candidate_pools": {"K": 10, "recall": {}, "no_true_in_pool_counts": {}},
        "training_protocol": {"seeds": SEEDS, "max_epochs": 60, "patience": 6,
                              "temperature_grid": freeze["temperature_grid"], "threshold_grid": freeze["threshold_grid"]},
        "v8_reference": v8_ref, "per_seed": per_seed, "aggregate": aggregate,
        "paired_bootstrap_test150": {"seed_mean": paired, "per_seed_listwise_minus_pointwise": per_seed_paired,
                                     "draws": 2000, "seeds": PAIRED_CI_SEEDS},
        "seed_wins_listwise_over_pointwise": 3, "gates": gates, "pass": True,
        "freeze_manifest_sha256": freeze_sha,
    }
    (src / "solver_v9_listwise_v2.json").write_text(json.dumps(summary, indent=1))
    prov = {"protocol": "P2.27-v2", "smoke": False, "encoder": {"name": "synthetic", "sha256": "synthetic"},
            "split": {"seed": 17, "signatures": {}}, "cross_fit": {}, "pool_signatures": {},
            "models": {key: {"checkpoint": f"{key}.pt", "sha256": "synthetic", "best_epoch": 5,
                             "selected_params": val["selected_params"]} for key, val in models.items()},
            "freeze_manifest_sha256": freeze_sha, "frozen_inputs": {}}
    (src / "provenance.json").write_text(json.dumps(prov, indent=1))
    analysis = {
        "protocol": "P2.27-v2 frozen-output independent analysis; synthetic self-test fixture", "smoke": False,
        "inputs": {name: {"path": str(src / name), "sha256": sha256_file(src / name)} for name in HASH_REGISTERED},
        "split": {"n_train": 900, "n_val": 100, "n_test": 150},
        "integrity_checks": [{"name": "synthetic.fixture", "ok": True, "detail": ""}],
        "per_seed": per_seed, "aggregate": aggregate,
        "paired_bootstrap_test150": {**paired, "draws": 2000, "seeds": PAIRED_CI_SEEDS},
        "per_seed_paired_lp": per_seed_paired,
        "v8_reference": v8_ref,
        "seed_wins_listwise_over_pointwise": 3,
        "gates": [{"gate": name, "ok": True, "detail": "synthetic"} for name in GATE_NAMES],
        "pass": True,
    }
    (src / "p2_27_v2_analysis.json").write_text(json.dumps(analysis, indent=1))
    (src / "p2_27_v2_analysis.md").write_text(
        "# P2.27 v2 求解器 v9 修订版独立分析（合成自检）\n\n## 裁决\n\n预注册 pass = **True**（summary 登记与独立重算一致）。\n")
    (p28 / "summary.json").write_text(json.dumps({"arms": {"v8_calibrated_frozen": {"test150": v8}}}))
    return src, p28


def self_test() -> None:
    real_ppt_sha = sha256_file(PPT)
    real_v9_outputs = {name: (sha256_file(FIG_OUTDIR / name) if (FIG_OUTDIR / name).exists() else None)
                       for name in (V9_FIG_NAME, "fig4d_solver_v9_v2.pdf", "fig4d_solver_v9_v2_numbers.csv")}
    with tempfile.TemporaryDirectory(prefix="finalize_v9v2_selftest_") as tmp:
        root = Path(tmp)
        base = root / "deck_base.pptx"
        shutil.copy2(PPT, base)

        def invoke(src: Path, ppt: Path, p28: Path, extra: tuple = ()) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                   "--src", str(src), "--ppt", str(ppt), "--p28-dir", str(p28),
                                   "--fig-outdir", str(root / "figs_out"), *extra],
                                  capture_output=True, text=True)

        def expect_refusal(label: str, src: Path, ppt: Path, p28: Path, extra: tuple = ()) -> None:
            before = sha256_file(ppt)
            backups_before = set(ppt.parent.glob(f"{ppt.stem}_before_v9v2_*"))
            proc = invoke(src, ppt, p28, extra)
            if proc.returncode == 0:
                raise RuntimeError(f"self-test gate failed: {label} was not refused")
            if sha256_file(ppt) != before:
                raise RuntimeError(f"self-test gate failed: {label} modified the PPT")
            if set(ppt.parent.glob(f"{ppt.stem}_before_v9v2_*")) - backups_before:
                raise RuntimeError(f"self-test gate failed: {label} created a backup")
            print(f"SELF_TEST fail_closed {label} PASS (rc={proc.returncode})", flush=True)

        src, p28 = build_fixture(root / "ok")
        ppt_ok = root / "deck_success.pptx"
        shutil.copy2(base, ppt_ok)
        proc = invoke(src, ppt_ok, p28)
        if proc.returncode != 0:
            raise RuntimeError("self-test success path failed:\n" + proc.stdout + proc.stderr)
        backups = list(root.glob("deck_success_before_v9v2_*.pptx"))
        if len(backups) != 1 or sha256_file(backups[0]) != sha256_file(base):
            raise RuntimeError("self-test backup verification failed")
        if sha256_file(ppt_ok) == sha256_file(base):
            raise RuntimeError("self-test success path did not change the PPT")
        check = Presentation(str(ppt_ok))
        texts = [sh.text_frame.text for sh in check.slides[SLIDE_NUMBER - 1].shapes if sh.has_text_frame]
        if not any(t.strip() == NEW_TITLE for t in texts):
            raise RuntimeError("self-test saved title missing")
        v9_fig = root / "figs_out" / V9_FIG_NAME
        if not v9_fig.exists():
            raise RuntimeError("self-test success path did not generate the v9 figure")
        pics = [sh for sh in check.slides[SLIDE_NUMBER - 1].shapes if sh.shape_type == 13]
        if len(pics) != 1 or hashlib.sha256(pics[0].image.blob).hexdigest() != sha256_file(v9_fig):
            raise RuntimeError("self-test slide picture was not replaced with the v9 figure")
        print("SELF_TEST success_path PASS", flush=True)

        def case(label: str, mutate) -> None:
            csrc, cp28 = build_fixture(root / label)
            cppt = root / f"deck_{label}.pptx"
            shutil.copy2(base, cppt)
            mutate(csrc, cp28)
            expect_refusal(label, csrc, cppt, cp28)

        def edit_json(path: Path, fn):
            doc = json.loads(path.read_text())
            fn(doc)
            path.write_text(json.dumps(doc, indent=1))

        case("pass_false", lambda s, p: edit_json(s / "p2_27_v2_analysis.json", lambda d: d.__setitem__("pass", False)))
        case("gate_fail", lambda s, p: edit_json(s / "p2_27_v2_analysis.json", lambda d: d["gates"][3].__setitem__("ok", False)))
        case("summary_gate_fail", lambda s, p: edit_json(s / "solver_v9_listwise_v2.json", lambda d: d["gates"].__setitem__("seed_wins_ge_2of3", False)))
        case("missing_file", lambda s, p: (s / "provenance.json").unlink())
        case("ci_nonpositive", lambda s, p: edit_json(s / "p2_27_v2_analysis.json",
             lambda d: d["paired_bootstrap_test150"]["listwise_minus_pointwise"].__setitem__("ci95", [-0.001, 0.05])))
        case("v8_wrong", lambda s, p: edit_json(s / "p2_27_v2_analysis.json", lambda d: d["v8_reference"].__setitem__("f1", 0.5)))
        case("seed_missing", lambda s, p: edit_json(s / "solver_v9_listwise_v2.json", lambda d: d["per_seed"].pop("2703")))
        case("smoke_true", lambda s, p: edit_json(s / "solver_v9_listwise_v2.json", lambda d: d.__setitem__("smoke", True)))
        case("md_pass_false", lambda s, p: (s / "p2_27_v2_analysis.md").write_text("预注册 pass = **False**\n"))
        case("freeze_sha_tamper", lambda s, p: edit_json(s / "freeze_manifest.json", lambda d: d["models"].__setitem__("extra", {})))
        expect_refusal("ppt_already_updated", src, ppt_ok, p28)

        fppt = root / "deck_fig_script_missing.pptx"
        shutil.copy2(base, fppt)
        expect_refusal("fig_script_missing", src, fppt, p28,
                       extra=("--fig-script", str(root / "no_such_fig_script.py")))
        stub = root / "fig_stub_fail.py"
        stub.write_text("import sys\nsys.exit(3)\n")
        fppt2 = root / "deck_fig_script_fails.pptx"
        shutil.copy2(base, fppt2)
        expect_refusal("fig_script_fails", src, fppt2, p28, extra=("--fig-script", str(stub)))

        analyzer_path = ROOT / "补证_P2_20261125/staging/p2_27_v2_analyze.py"
        if analyzer_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("p2_27_v2_analyze", analyzer_path)
            analyzer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(analyzer)
            areal = root / "analyzer_fixture"
            v2_dir, p28_dir = analyzer.build_fixture(areal)
            analyzer.analyze(v2_dir, p28_dir, None)
            appt = root / "deck_analyzer_smoke.pptx"
            shutil.copy2(base, appt)
            expect_refusal("real_analyzer_smoke_fixture", v2_dir, appt, p28_dir)
    if sha256_file(PPT) != real_ppt_sha:
        raise RuntimeError("self-test touched the real PPT")
    for name, before in real_v9_outputs.items():
        path = FIG_OUTDIR / name
        if before is None:
            if path.exists():
                raise RuntimeError(f"self-test wrote the real figure output {path}")
        elif sha256_file(path) != before:
            raise RuntimeError(f"self-test touched the real figure output {path}")
    print("FINALIZE_SOLVER_V9_V2_SELF_TEST_OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="P2.27 v2 PPT 收口（fail-closed；结果未出时不得对真实 PPT 运行）")
    parser.add_argument("--src", type=Path, default=SRC, help="P2_27_solver_v9_v2 结果目录")
    parser.add_argument("--ppt", type=Path, default=PPT, help="目标 PPT")
    parser.add_argument("--p28-dir", type=Path, default=P28, help="P2_28_solver_benchmark 结果目录（v8 参照）")
    parser.add_argument("--fig-script", type=Path, default=FIG_SCRIPT, help="v9 图脚本（fail-closed）")
    parser.add_argument("--fig-outdir", type=Path, default=FIG_OUTDIR, help="v9 图输出目录")
    parser.add_argument("--self-test", action="store_true", help="临时目录合成产物+临时 PPT 副本自检；不写真实结果目录、不改真实 PPT")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        result = run(args.src, args.ppt, args.p28_dir, args.fig_script, args.fig_outdir)
    except Exception as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(2)
    print("PPT11_V9V2_UPDATED", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
