#!/usr/bin/env python3
"""PPT 第6/13页图修复（2026-12-11，总表 §10.3 T-FIG1C/T-FIG5B）。
改前备份；原位换图（保几何）；右栏文字同步（保字体格式）；保存后重开验证。
fail-closed：新图 sha256 必须匹配 figs_v6 最新 PNG；页数/标题/关键数字核验。
"""
import hashlib
import shutil
import sys
import time
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "交接文档"
PPT = DOC / "规模的两道门_组会汇报_20261127.pptx"
FIG1C = ROOT / "figs_v6/fig1c_random_scale.png"
FIG5 = ROOT / "figs_v6/fig5_q6_supply.png"

SLIDE6_PARAS = [
    ("(a) 原始split单种子  ", "预训练F1 0.165→0.363；随机/矩匹配仅0.10→0.21，平台~0.2，650M仍远低于预训练。"),
    ("(b) Q2严格三种子  ", "650M/1.2B/2.5B随机初始化0.1924/0.2149/0.2299（mean±SD，recovered cohort），0/3种子超同runner预训练参考0.3676→参数量不能替代预训练权重（E2）。"),
    ("(1T可行性)  ", "1T参数需~2–4TB显存，超2×32GB，不可行；随机平台~0.23远低于0.3676，外推结论不变→增益来自学习到的权重。"),
]
SLIDE13_B = "(b) 语料杠杆  复刻+7.93/+2.33/+0.63、rfamcap+4.14/+0.34随容量衰减；臂只覆盖已训练尺度，650M列未训练（阴影，终裁不做）。"
SLIDE13_C = "(c) 时间轴背离  random涨、family降→记忆兑现；覆盖family 0.3–5.8B/random 1/3/5/5.9B（中间ckpt已剪枝），P2.37重训补密集轨迹。"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_pic(slide, png):
    pics = [sh for sh in slide.shapes if sh.shape_type == 13]
    assert len(pics) == 1, f"expected 1 picture, got {len(pics)}"
    pic = pics[0]
    left, top, width, height = pic.left, pic.top, pic.width, pic.height
    pic._element.getparent().remove(pic._element)
    slide.shapes.add_picture(str(png), left, top, width=width, height=height)


def set_para(par, label, body):
    runs = par.runs
    assert len(runs) == 2, f"expected 2 runs, got {len(runs)}"
    runs[0].text = label
    runs[1].text = body


def main():
    for f in (FIG1C, FIG5):
        assert f.exists(), f
    ts = time.strftime("%Y%m%d_%H%M%S")
    backup = DOC / f"规模的两道门_组会汇报_20261127_before_figfix_{ts}.pptx"
    shutil.copyfile(PPT, backup)
    prs = Presentation(str(PPT))
    assert len(prs.slides) == 21, f"expected 21 slides, got {len(prs.slides)}"
    s6 = prs.slides[5]
    tf = next(sh.text_frame for sh in s6.shapes if sh.has_text_frame and sh.text_frame.text.startswith("(线)"))
    replace_pic(s6, FIG1C)
    assert len(tf.paragraphs) == 3
    for par, (label, body) in zip(tf.paragraphs, SLIDE6_PARAS):
        set_para(par, label, body)
    s13 = prs.slides[12]
    tf13 = next(sh.text_frame for sh in s13.shapes if sh.has_text_frame and sh.text_frame.text.startswith("(a) 预算×尺度"))
    replace_pic(s13, FIG5)
    assert len(tf13.paragraphs) == 4
    tf13.paragraphs[1].runs[0].text = SLIDE13_B
    tf13.paragraphs[2].runs[0].text = SLIDE13_C
    prs.save(str(PPT))

    chk = Presentation(str(PPT))
    assert len(chk.slides) == 21
    for idx, png in ((6, FIG1C), (13, FIG5)):
        pics = [sh for sh in chk.slides[idx - 1].shapes if sh.shape_type == 13]
        assert len(pics) == 1
        assert hashlib.sha256(pics[0].image.blob).hexdigest() == sha256(png), f"slide{idx} image mismatch"
    t6 = next(sh.text_frame.text for sh in chk.slides[5].shapes if sh.has_text_frame and "Q2严格三种子" in sh.text_frame.text)
    for kw in ("0.1924", "0.2149", "0.2299", "0.3676", "三种子"):
        assert kw in t6, f"slide6 missing {kw}"
    t13 = next(sh.text_frame.text for sh in chk.slides[12].shapes if sh.has_text_frame and "(a) 预算×尺度" in sh.text_frame.text)
    for kw in ("P2.37", "终裁不做", "0.3–5.8B"):
        assert kw in t13, f"slide13 missing {kw}"
    print(f"FIGFIX_OK backup={backup.name}")
    print("fig1c sha256:", sha256(FIG1C))
    print("fig5 sha256:", sha256(FIG5))


if __name__ == "__main__":
    main()