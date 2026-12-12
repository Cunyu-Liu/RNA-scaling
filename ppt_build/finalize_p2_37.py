#!/usr/bin/env python3
from __future__ import annotations

"""P2.37 收口（fail-closed）：30M b59 重训密集轨迹 → fig5 面板C 密集化 → PPT13。
仅当 P2_37 summary status=validated 且 pattern_gates 全过才更新。改 PPT 前备份，重开验证。
"""
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from pptx import Presentation

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
SRC = ROOT / "补证_P2_20261125/results/P2_37_trajectory_30M"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
FIGSCRIPT = ROOT / "figs_v6/fig5_q6_supply_p237.py"
FIG = ROOT / "figs_v6/fig5_q6_supply_p237.png"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    for n in ("summary.json", "provenance.json", "trajectory.jsonl"):
        if not (SRC / n).exists():
            print(f"P2_37_NOT_READY {n}")
            raise SystemExit(2)
    summary = json.loads((SRC / "summary.json").read_text())
    prov = json.loads((SRC / "provenance.json").read_text())
    if summary.get("status") != "validated" or prov.get("status") != "validated":
        print("P2_37_NOT_VALIDATED (pattern not reproduced or incomplete)")
        raise SystemExit(2)
    if not all(summary.get("pattern_gates", {}).values()):
        print("P2_37_PATTERN_GATES_FAILED")
        raise SystemExit(2)
    if int(prov.get("training", {}).get("cpu_fallback_count", -1)) != 0:
        print("P2_37_CPU_FALLBACK")
        raise SystemExit(2)
    subprocess.run([sys.executable, str(FIGSCRIPT)], check=True, capture_output=True, text=True)
    if not FIG.exists():
        print("P2_37_FIG_NOT_GENERATED")
        raise SystemExit(3)

    prs = Presentation(str(PPT))
    slide = prs.slides[12]
    pic = next(sh for sh in slide.shapes if sh.shape_type == 13)
    panel = next(sh for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("(a) 预算×尺度"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PPT.with_name(f"{PPT.stem}_before_p237_{stamp}{PPT.suffix}")
    shutil.copy2(PPT, backup)
    left, top, width, height = pic.left, pic.top, pic.width, pic.height
    pic._element.getparent().remove(pic._element)
    slide.shapes.add_picture(str(FIG), left, top, width, height)
    tf = panel.text_frame
    for par in tf.paragraphs:
        if par.text.strip().startswith("(c) 时间轴背离"):
            par.runs[0].text = ("(c) 时间轴背离  random随曝光涨、family先升后降→记忆兑现。P2.37重训密集轨迹（recovered corpus，100M-nt网格，0–5.9B全覆盖，split-qualified）；family峰@%.1fB、random终值%.3f。"
                                % (summary["family_peak"]["ckpt_nt"] / 1e9, summary["random_terminal_f1"]))
            break
    prs.save(str(PPT))
    chk = Presentation(str(PPT))
    cs = chk.slides[12]
    pics = [sh for sh in cs.shapes if sh.shape_type == 13]
    assert len(pics) == 1 and hashlib.sha256(pics[0].image.blob).hexdigest() == sha256(FIG)
    txt = next(sh.text_frame.text for sh in cs.shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("(a) 预算×尺度"))
    assert "P2.37重训密集轨迹" in txt
    print("P2_37_PPT_UPDATED", {"backup": backup.name, "fig_sha": sha256(FIG)[:16],
                               "family_peak_nt": summary["family_peak"]["ckpt_nt"],
                               "random_terminal": summary["random_terminal_f1"]})


if __name__ == "__main__":
    main()