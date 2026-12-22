"""Export the current English manuscript, including its vector research figures."""
from html import escape
from pathlib import Path
import re

import fitz
import markdown
from weasyprint import HTML

base = Path(__file__).resolve().parents[1]
source = (base / "RNA_readout_manuscript.md").read_text()
title = source.splitlines()[0].removeprefix("# ")
body = markdown.markdown(source, extensions=["tables"])
figure = re.compile(r'<p><img alt="([^"]+)" src="(figures/[^"]+)\.png" /></p>\s*<p>(<strong>.*?</p>)', re.S)


def vector_figure(match):
    alt, stem, caption = match.groups()
    with fitz.open(base / (stem + ".pdf")) as figure_pdf:
        rect = figure_pdf[0].rect
    ratio = min(170 / rect.width, 119 / rect.height)
    width, height = ratio * rect.width, ratio * rect.height
    return (f'<figure><a class="figurebox" href="https://figure.invalid/{stem}" '
            f'style="width:{width:.3f}mm;height:{height:.3f}mm"></a><figcaption>'
            + caption.removesuffix("</p>") + '</figcaption></figure>')


body, figure_count = figure.subn(vector_figure, body)
css = """
@page { size:A4; margin:18mm 20mm;
  @top-left{content:'RNA  /  TRANSFER LEARNING';font:bold 8pt Arial;color:#087F78;letter-spacing:1.1pt}
  @top-right{content:'INTERNAL RESEARCH REPORT   ·   22 DEC 2026';font:8pt Arial;color:#53697A}
  @bottom-right{content:counter(page) '   /   ' counter(pages);font:8pt Arial;color:#53697A}}
body{font:10.6pt/1.4 Georgia,serif;color:#203947;margin:0}
h1,h2,h3{font-family:Arial,sans-serif;line-height:1.18;break-after:avoid;color:#163849}
h1{font-size:23pt;margin:3mm 0 6mm}h2{font-size:15pt;color:#087F78;margin:5mm 0 3mm}
h3{font-size:13.5pt;margin:4mm 0 2mm}p{margin:0 0 2.7mm;orphans:2;widows:2}
figure{margin:4mm 0;break-inside:avoid}.figurebox{display:block;margin:auto}
figcaption{font:8.8pt/1.34 Arial,sans-serif;color:#30495A;margin:2mm 0 0;padding-bottom:2.5mm;border-bottom:.6pt solid #cdd9de}
hr{border:0;margin:4mm 0}a{color:#195e83;text-decoration:none}
ol{padding-left:6mm}li{margin-bottom:1.4mm;overflow-wrap:anywhere}code{font-size:8.2pt;overflow-wrap:anywhere}
"""
for heading in ("Results",):
    body = body.replace(f"<h2>{heading}</h2>", f'<h2 style="break-before:page">{heading}</h2>')
html = f'<html lang="en"><meta charset="utf-8"><title>{escape(title)}</title><style>{css}</style><body>{body}</body></html>'
rendered = HTML(string=html, base_url=base).write_pdf()
with fitz.open(stream=rendered, filetype="pdf") as doc:
    count = 0
    for page in doc:
        for link in page.get_links():
            uri = link.get("uri", "")
            if uri.startswith("https://figure.invalid/"):
                stem = uri.removeprefix("https://figure.invalid/")
                with fitz.open(base / (stem + ".pdf")) as plot:
                    page.show_pdf_page(link["from"], plot, 0)
                page.delete_link(link)
                count += 1
    if count != figure_count:
        raise RuntimeError("a research figure did not render")
    doc.save(base / "RNA_readout_manuscript.pdf", garbage=4, deflate=True)
