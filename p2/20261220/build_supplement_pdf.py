#!/usr/bin/env python3
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
SOURCE = ROOT / "paper/SUPPLEMENT_主线重构_20261220.md"
OUT = ROOT / "paper/SUPPLEMENT_主线重构_20261220.pdf"


def run(cmd):
    subprocess.run(cmd, check=True)


def main():
    text = SOURCE.read_text()
    text = text.replace("paper/NMI_MainText_主线重构_20261220.pdf", "paper/NMI_MainText_mainline_20261220.pdf")
    text = text.replace("补证_P2_20261125/results/", "P2_evidence_mirror/results/")
    text = re.sub(r"`([^`]*/[^`]*)`", r"\\url{\1}", text)
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        md = tmp / "supplement.md"
        tex = tmp / "supplement.tex"
        pdf = tmp / "supplement.pdf"
        md.write_text("\n".join(lines).lstrip("\n") + "\n")
        header = "\\usepackage[margin=0.55in]{geometry}\\usepackage{xurl}\\usepackage{etoolbox}\\AtBeginEnvironment{longtable}{\\footnotesize}\\setlength{\\tabcolsep}{3pt}"
        run(["pandoc", str(md), "--from=markdown", "--to=latex", "--standalone", "--metadata", "title=Supplementary material: RNA language-model transfer mechanisms", "-V", f"header-includes={header}", "-o", str(tex)])
        run(["tectonic", "--outdir", str(tmp), str(tex)])
        shutil.copy2(pdf, OUT)
    shutil.copy2(OUT, WORKSPACE / "论文/SUPPLEMENT_主线重构_20261220.pdf")
    print(OUT)


if __name__ == "__main__":
    main()
