#!/usr/bin/env python3
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
SOURCE = ROOT / "paper/NMI_MainText_主线重构_20261220.md"
FIGDIR = ROOT / "paper/main_figures_20261220"
OUT_MAIN = ROOT / "paper/NMI_MainText_主线重构_20261220.pdf"
OUT_REVIEW = ROOT / "paper/NMI_Preprint_Review_20261220.pdf"
OUT_FULL = ROOT / "paper/NMI_Preprint_FullPackage_20261220.pdf"
WORKSPACE_REVIEW = WORKSPACE / "论文/NMI_Preprint_Review_20261220.pdf"
WORKSPACE_FULL = WORKSPACE / "论文/NMI_Preprint_FullPackage_20261220.pdf"


def run(cmd):
    subprocess.run(cmd, check=True)


def main():
    text = SOURCE.read_text()
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        md = tmp / "manuscript.md"
        tex = tmp / "manuscript.tex"
        pdf = tmp / "manuscript.pdf"
        md.write_text("\n".join(lines).lstrip("\n") + "\n")
        run(["pandoc", str(md), "--from=markdown", "--to=latex", "--standalone", "--metadata", "title=Knowledge supply, evaluation protocol and readout access shape transfer in RNA language models", "-V", "header-includes=\\usepackage{xurl}", "-o", str(tex)])
        shutil.copy2(tex, ROOT / "paper/NMI_MainText_主线重构_20261220.tex")
        run(["tectonic", "--outdir", str(tmp), str(tex)])
        shutil.copy2(pdf, OUT_MAIN)
        figures = [FIGDIR / f"NMI_Figure_{i}.pdf" for i in range(1, 6)]
        run(["pdfunite", str(pdf), *map(str, figures), str(OUT_REVIEW)])
        pngs = [Image.open(FIGDIR / f"NMI_Figure_{i}.png").convert("RGB") for i in range(1, 6)]
        raster = tmp / "main_figures_raster.pdf"
        pngs[0].save(raster, save_all=True, append_images=pngs[1:], resolution=220.0)
        supplement = ROOT / "paper/SUPPLEMENT_主线重构_20261220.pdf"
        run(["pdfunite", str(pdf), str(raster), str(supplement), str(OUT_FULL)])
    shutil.copy2(OUT_MAIN, WORKSPACE / "论文/NMI_MainText_主线重构_20261220.pdf")
    shutil.copy2(OUT_REVIEW, WORKSPACE_REVIEW)
    shutil.copy2(OUT_FULL, WORKSPACE_FULL)
    print(OUT_MAIN)
    print(OUT_REVIEW)
    print(OUT_FULL)


if __name__ == "__main__":
    main()
