#!/usr/bin/env python3
"""P13 收口：p13 (P2.37) summary 到达后运行——regenerate fig5 面板C 全横轴 → 重嵌 PPT slide13 → 存 PPT+PDF。
前提：补证_P2_20261125/results/P2_37_trajectory_30M/summary.json 已拉回（守望 bash-jxo9g470）。
"""
import subprocess
import sys
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
FIG5 = ROOT / "figs_v6/fig5_q6_supply_p237.py"
PNG = ROOT / "figs_v6/fig5_q6_supply_p237.png"
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
SUMMARY = ROOT / "补证_P2_20261125/results/P2_37_trajectory_30M/summary.json"


def main():
    if not SUMMARY.exists():
        print("P13_CLOSEOUT_NO_SUMMARY_YET"); return
    subprocess.run([sys.executable, str(FIG5)], check=True)
    im = Image.open(PNG); ar = im.size[0] / im.size[1]
    p = Presentation(str(PPT)); s = p.slides[12]
    pic = next(sh for sh in s.shapes if sh.shape_type == 13)
    L, T, W, H = 0.6, 1.99, 7.1, 4.82
    w = W; h = w / ar
    if h > H: h = H; w = h * ar
    left = L + (W - w) / 2; top = T + (H - h) / 2
    pic._element.getparent().remove(pic._element)
    s.shapes.add_picture(str(PNG), Inches(left), Inches(top), Inches(w), Inches(h))
    p.save(str(PPT))
    print(f"P13_CLOSEOUT_DONE fig5 re-embedded slide13 {w:.2f}x{h:.2f} at {left:.2f},{top:.2f}")


if __name__ == "__main__":
    main()