"""Typeset the internal Chinese decision report. Uses PingFang SC and Arial."""
from pathlib import Path
import markdown,fitz
from weasyprint import HTML
base=Path(__file__).resolve().parents[1]
s=(base/'RNA_transfer_diagnosis.md').read_text()
pages=s.strip().split('\n\n---\n\n')

css="""
@page{size:A4;margin:18.3mm 17.8mm 17mm;
@top-left{content:'RNA   /   TRANSFER LEARNING';color:#087e78;font:bold 8pt Arial;letter-spacing:1.2pt}
@top-right{content:'课题复核     /     2026.12.22';font:8.6pt 'PingFang SC';color:#49617B}
@bottom-left{content:'内部研究稿     ·     冻结读出实验与新家族评估';font:8.3pt 'PingFang SC';color:#536B80}
@bottom-right{content:counter(page)'     /     'counter(pages);font:bold 8pt Arial;color:#18334B}}
body{margin:0;font:10.6pt/1.61 Arial,'PingFang SC',sans-serif;color:#243C50;overflow-wrap:anywhere}
section{break-before:page;border-top:.75pt solid #a7bfc6;padding-top:5mm}
.s10,.s11,.s12{break-before:auto}
h1,h2,h3{font-weight:700;color:#163654;line-height:1.32;margin:0 0 4mm;letter-spacing:-.2pt}
h1{font-size:20pt}
h2,h3{font-size:17pt}
h2+h3{font-size:14pt;color:#077D76}
p{margin:0 0 3mm}
p+h2,table+h2{margin-top:4mm}strong{color:#193e5e}
ul,ol{margin:2mm 0;padding-left:5.4mm}
li{padding-left:1mm;margin-bottom:2.5mm}
li::marker{font-weight:bold;color:#087f78}
table{border-collapse:collapse;margin:3.5mm 0 4mm;width:100%;font-size:9.15pt;line-height:1.41;table-layout:auto}
td,th{padding:1.8mm 1.65mm;border-bottom:.4pt solid #d4dfe5;vertical-align:top;text-align:left}
th{color:white;background:#183C5C;border-bottom:1pt solid #0b867a;vertical-align:middle}
tr:nth-child(even){background:#f1f6f8}
td:first-child{font-weight:bold;color:#174e60}
blockquote{margin:3.5mm 0;padding:3mm 4mm;background:#edf7f5;border-left:2pt solid #078479}
blockquote p{margin:0}
a{color:#02776f;text-decoration:none;font-weight:bold}
.s1 table,.s2 table,.s3 table,.s4 table,.s8 table,.s9 table,.s10 table,.s11 table{font-size:9.35pt}
.s1 h2,.s11 h3{font-size:14pt}
h3{font-size:13.3pt;color:#08796f;margin:4mm 0 2mm}
.s2,.s3,.s4,.s5,.s6,.s7,.s8,.s9,.s10,.s11,.s12{font-size:10.3pt;line-height:1.55}
.s2 td,.s3 td,.s4 td,.s5 td,.s6 td,.s7 td,.s8 td,.s9 td,.s10 td,.s11 td,.s12 td{padding:1.65mm 1.44mm}
.s5 table,.s6 table,.s7 table,.s12 table{font-size:9pt;line-height:1.43}
.s8 li,.s11 li,.s12 li{margin-bottom:2.1mm}
.s11,.s12{font-size:10.05pt;line-height:1.51}
.s1 p:first-of-type{font-size:9.2pt}
body{font-variant-numeric:tabular-nums} tr{break-inside:avoid} h2,h3{break-after:avoid} code{font-size:8pt;overflow-wrap:anywhere} thead{display:table-header-group} a{text-decoration:none;color:#195E83}
"""
sections=[]
for i, text in enumerate(pages, 1):
    body = markdown.markdown(text, extensions=["tables"])
    sections.append(f'<section class="s{i}">{body}</section>')
html='<html lang="zh-CN"><head><meta charset="utf-8"><title>RNA 迁移课题｜诊断与论文决策</title><style>'+css+'</style></head><body>'+''.join(sections)+'</body></html>'
dst=base/'RNA_transfer_diagnosis.pdf'
HTML(string=html, base_url=base).write_pdf(dst)
with fitz.open(dst) as d:
    for p in d:
        t=p.get_text()
        print(p.number+1,len(t),t[:20],t[-86:-47].replace('\n',' '))
        assert '\ufffd' not in t


