#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Pt

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIG = ROOT / "figs_v6/fig4d_solver_benchmark.png"
FONT = "Microsoft YaHei"
NAVY = RGBColor(0x1F, 0x3B, 0x63)
INK = RGBColor(0x33, 0x33, 0x33)

TITLE = "结果 4 · 不同求解器对照与提出方法"
SUBTITLE = "固定知识供给，只改变求解器：11 臂统一协议对照"

EXPECTED_ARMS = {
    "S0_linear_position_probe",
    "S1_bilinear_greedy",
    "S2_bilinear_DP",
    "v2_xattn_hardcomp_DP",
    "v3_full",
    "v3_minus_softcomp",
    "v3_minus_multilayer_L15",
    "v3_minus_distance",
    "v3_minus_threshold0",
    "v7_jointmlp_armB_frozen",
    "v8_calibrated_frozen",
}
EXPECTED_TEST_F1 = {
    "v8_calibrated_frozen": 0.566825,
    "v7_jointmlp_armB_frozen": 0.547111,
    "v3_full": 0.535125,
    "S2_bilinear_DP": 0.534937,
    "v3_minus_multilayer_L15": 0.465502,
    "v3_minus_distance": 0.521983,
    "v3_minus_softcomp": 0.534937,
    "v3_minus_threshold0": 0.535125,
    "S1_bilinear_greedy": 0.376818,
    "v2_xattn_hardcomp_DP": 0.294571,
    "S0_linear_position_probe": 0.031726,
}
EXPECTED_DELTA = {
    "v3_minus_multilayer_L15": -0.0696,
    "v3_minus_distance": -0.0131,
    "v3_minus_softcomp": -0.0002,
    "v3_minus_threshold0": 0.0000,
}


def style_run(run, size, bold=False, color=INK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = FONT
    run.font.color.rgb = color


def load_and_validate() -> dict:
    required = [
        SRC / "summary.json",
        SRC / "p2_28_report.md",
        SRC / "p2_28_summary.csv",
        SRC / "predictions.jsonl",
        SRC / "freeze_manifest.json",
        SRC / "provenance.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("P2.28 outputs incomplete: " + ", ".join(missing))
    if not FIG.exists():
        raise RuntimeError(f"figure missing: {FIG}")
    summary = json.loads(required[0].read_text())
    report = required[1].read_text()

    gates = summary["gates"]
    for flag in ("validation_only_selection", "freeze_before_test", "test_evaluated_once"):
        if gates.get(flag) is not True:
            raise RuntimeError(f"protocol gate {flag} is not true")
    if gates.get("smoke") is not False or summary.get("smoke") is not False:
        raise RuntimeError("P2.28 summary is a smoke run; refusing PPT update")

    arms = summary["arms"]
    if set(arms) != EXPECTED_ARMS or len(arms) != 11:
        raise RuntimeError("P2.28 must contain exactly the 11 preregistered arms")
    for name, expected in EXPECTED_TEST_F1.items():
        value = arms[name]["test150"]["f1"]
        if not math.isfinite(value) or abs(value - expected) > 5e-7:
            raise RuntimeError(f"{name} test150 F1 {value} != expected {expected}")
    v8 = arms["v8_calibrated_frozen"]["test150"]
    for field, expected in (("precision", 0.548112), ("recall", 0.631609)):
        if abs(v8[field] - expected) > 5e-7:
            raise RuntimeError(f"v8 {field} {v8[field]} != expected {expected}")

    ranking = summary["deployable_ranking"]
    if ranking[0] != "v8_calibrated_frozen":
        raise RuntimeError("v8 is not first in the deployable ranking")
    if len(ranking) != 10 or set(ranking) != EXPECTED_ARMS - {"S0_linear_position_probe"}:
        raise RuntimeError("deployable ranking must cover 10 arms and exclude S0")
    deployable_f1 = {name: arms[name]["test150"]["f1"] for name in ranking}
    if max(deployable_f1, key=deployable_f1.get) != "v8_calibrated_frozen":
        raise RuntimeError("v8 does not have the highest deployable test150 F1")
    if ranking != sorted(ranking, key=lambda name: -deployable_f1[name]):
        raise RuntimeError("deployable ranking is not sorted by test150 F1")

    s0 = arms["S0_linear_position_probe"]
    if s0["category"] != "constructive_lower_bound" or s0["deployable"] is not False:
        raise RuntimeError("S0 must be marked as a non-deployable constructive lower bound")
    oracle = summary["oracle_by_construction"]
    if oracle["pair_f1"] != 1.0 or "not a deployable" not in oracle["note"] or "excluded from ranking" not in oracle["note"]:
        raise RuntimeError("Oracle must be the constructive upper bound 1.0, excluded from ranking")

    repro = summary["v7_reproduction"]
    if abs(repro["delta"]) > 0.01:
        raise RuntimeError("v7 reproduction gate |delta| > 0.01")
    if not math.isclose(repro["reproduced_f1"], arms["v7_jointmlp_armB_frozen"]["test150"]["f1"], abs_tol=1e-9):
        raise RuntimeError("v7 reproduced F1 mismatch between reproduction block and arm")
    if not math.isclose(repro["delta"], repro["reproduced_f1"] - repro["stored_f1"], abs_tol=1e-9):
        raise RuntimeError("v7 reproduction delta inconsistent")

    with required[2].open() as handle:
        rows = {row["arm"]: row for row in csv.DictReader(handle)}
    if set(rows) != EXPECTED_ARMS | {"Oracle_by_construction"}:
        raise RuntimeError("summary CSV arm set mismatch")
    for name in EXPECTED_ARMS:
        if not math.isclose(float(rows[name]["test_f1"]), arms[name]["test150"]["f1"], abs_tol=1e-9):
            raise RuntimeError(f"CSV/summary test F1 mismatch for {name}")
    if float(rows["Oracle_by_construction"]["test_f1"]) != 1.0:
        raise RuntimeError("CSV Oracle row must be 1.0")
    if rows["S0_linear_position_probe"]["deployable"] != "False":
        raise RuntimeError("CSV S0 must be non-deployable")

    per_seq: dict[str, dict[int, float]] = {}
    with required[3].open() as handle:
        for line in handle:
            row = json.loads(line)
            bucket = per_seq.setdefault(row["arm"], {})
            if row["index"] in bucket:
                raise RuntimeError(f"duplicate prediction index for {row['arm']}")
            bucket[row["index"]] = row["f1"]
    if set(per_seq) != EXPECTED_ARMS:
        raise RuntimeError("predictions.jsonl arm set mismatch")
    for name, bucket in per_seq.items():
        if set(bucket) != set(range(150)):
            raise RuntimeError(f"{name} predictions must cover exactly indices 0..149")
        mean = sum(bucket.values()) / 150
        if not math.isclose(mean, arms[name]["test150"]["f1"], abs_tol=1e-9):
            raise RuntimeError(f"{name} summary F1 != per-sequence mean")
    base = per_seq["v3_full"]
    for name, expected in EXPECTED_DELTA.items():
        delta = sum(per_seq[name][i] - base[i] for i in range(150)) / 150
        if abs(delta - expected) > 5e-5:
            raise RuntimeError(f"paired ablation delta for {name}: {delta} != report {expected}")
        line = next((ln for ln in report.splitlines() if ln.startswith(f"| {name} |")), None)
        if line is None:
            raise RuntimeError(f"report ablation row missing for {name}")
        ci = re.search(r"\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]", line)
        if ci is None:
            raise RuntimeError(f"report ablation CI missing for {name}")
        lo, hi = float(ci.group(1)), float(ci.group(2))
        crosses = lo <= 0.0 <= hi
        if name == "v3_minus_multilayer_L15" and crosses:
            raise RuntimeError("multilayer ablation CI must not cross zero")
        if name == "v3_minus_distance" and not crosses:
            raise RuntimeError("distance ablation CI must cross zero")
    return summary


def build_panel(summary: dict) -> list[tuple[str, str]]:
    arms = summary["arms"]

    def f1(name: str) -> str:
        return f"{arms[name]['test150']['f1']:.3f}"

    v8 = arms["v8_calibrated_frozen"]["test150"]
    delta_ml = arms["v3_minus_multilayer_L15"]["test150"]["f1"] - arms["v3_full"]["test150"]["f1"]
    delta_dist = arms["v3_minus_distance"]["test150"]["f1"] - arms["v3_full"]["test150"]["f1"]
    repro_delta = summary["v7_reproduction"]["delta"]
    return [
        (
            "(统一协议)  ",
            "冻结RNA-Sc-650M_s17四层平均表征，知识供给不变；seed17划分900/100/test150；新臂共享init 2801、3 epochs，epoch与阈值只在val选择，冻结后test仅评一次。",
        ),
        (
            "(求解器数值)  ",
            f"test150 pair-F1：v3_full {f1('v3_full')}≈S2 {f1('S2_bilinear_DP')}（≡v3−softcomp）；−distance {f1('v3_minus_distance')}、−multilayer {f1('v3_minus_multilayer_L15')}；S1贪心{f1('S1_bilinear_greedy')}、v2硬互补{f1('v2_xattn_hardcomp_DP')}；S0线性探针{f1('S0_linear_position_probe')}为构造下界、Oracle=1.0为构造上界，均不参与排名。",
        ),
        (
            "(提出V8)  ",
            f"v8决策校准{v8['f1']:.3f}（P {v8['precision']:.3f}/R {v8['recall']:.3f}）居首；v7联合打分{f1('v7_jointmlp_armB_frozen')}第二（复现Δ{repro_delta:+.4f}）；温度+长度/距离分层校准只在val拟合，作用于K10候选池+无mask DP。",
        ),
        (
            "(机制归因)  ",
            f"P2.25候选天花板：K10召回0.893、候选Oracle 0.930≫实际0.548，扩池不涨→瓶颈在决策层；统一消融：−multilayer Δ{delta_ml:+.3f}（CI不含0），−distance Δ{delta_dist:+.3f}（CI跨0），软互补/阈值选择≈0。",
        ),
        (
            "(边界)  ",
            "冻结表征、bpRNA test150协议下的求解器对照，非通用结构预测SOTA；与Oracle的差距是构造上界差距；v7/v8为冻结复测，不计入新训练臂。",
        ),
    ]


def main() -> None:
    summary = load_and_validate()
    panel = build_panel(summary)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PPT.with_name(f"{PPT.stem}_before_p228_{stamp}{PPT.suffix}")
    shutil.copy2(PPT, backup)

    prs = Presentation(str(PPT))
    n_slides = len(prs.slides)
    target = None
    for slide in prs.slides:
        if any(
            sh.has_text_frame and ("配对求解器对照" in sh.text_frame.text or "不同求解器对照与提出方法" in sh.text_frame.text)
            for sh in slide.shapes
        ):
            target = slide
            break
    if target is None:
        raise RuntimeError("solver slide not found")

    title_done = subtitle_done = False
    for sh in target.shapes:
        if not sh.has_text_frame:
            continue
        text = sh.text_frame.text.strip()
        if text.startswith("结果 4") and ("配对求解器对照" in text or "不同求解器对照" in text):
            sh.text_frame.paragraphs[0].runs[0].text = TITLE
            title_done = True
        elif "缺的是求解器" in text or text.startswith("固定知识供给"):
            sh.text_frame.paragraphs[0].runs[0].text = SUBTITLE
            subtitle_done = True
    if not (title_done and subtitle_done):
        raise RuntimeError("title/subtitle anchors not found")

    fig_w, fig_h = Image.open(FIG).size
    replaced = False
    for sh in list(target.shapes):
        if sh.shape_type == 13:
            left, top, width, height = sh.left, sh.top, sh.width, sh.height
            sh._element.getparent().remove(sh._element)
            new_h = int(width * fig_h / fig_w)
            new_top = top + (height - new_h) // 2
            target.shapes.add_picture(str(FIG), left, new_top, width, new_h)
            replaced = True
            break
    if not replaced:
        raise RuntimeError("solver figure picture not found")

    panel_done = False
    for sh in target.shapes:
        if not sh.has_text_frame:
            continue
        text = sh.text_frame.text.strip()
        if not (text.startswith("(S0/S1)") or text.startswith("(统一协议)")):
            continue
        tf = sh.text_frame
        for para in list(tf.paragraphs)[1:]:
            para._p.getparent().remove(para._p)
        first = tf.paragraphs[0]
        for run in list(first.runs):
            run._r.getparent().remove(run._r)
        for i, (header, body) in enumerate(panel):
            para = first if i == 0 else tf.add_paragraph()
            para.space_after = Pt(6)
            rh = para.add_run()
            rh.text = header
            style_run(rh, 12, True, NAVY)
            rb = para.add_run()
            rb.text = body
            style_run(rb, 10.5, False, INK)
        panel_done = True
        break
    if not panel_done:
        raise RuntimeError("solver right-panel text anchor not found")

    removed_comments = 0
    for sh in list(target.shapes):
        if sh.has_text_frame and "完全没看懂" in sh.text_frame.text:
            sh._element.getparent().remove(sh._element)
            removed_comments += 1
    if removed_comments == 0 and not any(
        sh.has_text_frame and sh.text_frame.text.strip().startswith("(统一协议)") for sh in target.shapes
    ):
        raise RuntimeError("user comment box not found")

    prs.save(str(PPT))

    check = Presentation(str(PPT))
    if len(check.slides) != n_slides:
        raise RuntimeError("slide count changed after save")
    slide = check.slides[[i for i, s in enumerate(check.slides) if any(
        sh.has_text_frame and TITLE in sh.text_frame.text for sh in s.shapes)][0]]
    fig_sha = hashlib.sha256(FIG.read_bytes()).hexdigest()
    pics = [sh for sh in slide.shapes if sh.shape_type == 13]
    if len(pics) != 1 or hashlib.sha256(pics[0].image.blob).hexdigest() != fig_sha:
        raise RuntimeError("saved picture hash does not match fig4d_solver_benchmark.png")
    texts = [sh.text_frame.text for sh in slide.shapes if sh.has_text_frame]
    if not any(t.strip() == TITLE for t in texts):
        raise RuntimeError("saved title verification failed")
    if not any(t.strip() == SUBTITLE for t in texts):
        raise RuntimeError("saved subtitle verification failed")
    panel_text = next((t for t in texts if t.strip().startswith("(统一协议)")), None)
    if panel_text is None:
        raise RuntimeError("saved right panel missing")
    for header, _ in panel:
        if header.strip() not in panel_text:
            raise RuntimeError(f"saved panel missing section {header}")
    if len([ln for ln in panel_text.splitlines() if ln.strip()]) != 5:
        raise RuntimeError("saved right panel must have exactly 5 paragraphs")
    for key in ("0.567", "0.547", "0.535", "0.032", "Oracle=1.0", "CI跨0"):
        if key not in panel_text:
            raise RuntimeError(f"saved panel missing key text {key}")
    if any("完全没看懂" in t for t in texts):
        raise RuntimeError("user comment box still present after save")

    print("PPT11_P228_UPDATED", json.dumps({
        "backup": str(backup),
        "figure_sha256": fig_sha,
        "v8_f1": summary["arms"]["v8_calibrated_frozen"]["test150"]["f1"],
        "v7_f1": summary["arms"]["v7_jointmlp_armB_frozen"]["test150"]["f1"],
        "v7_repro_delta": summary["v7_reproduction"]["delta"],
        "removed_comment_boxes": removed_comments,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()