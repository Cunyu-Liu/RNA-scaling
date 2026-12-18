from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[4]
PPT = ROOT / "交接文档/规模的两道门_组会汇报_20261127.pptx"
OUT = ROOT / "backup_mirror/code_git_p228_sync/p2/20261217/results_ppt_assert"


def slide_text(slide) -> str:
    parts = []
    for shape in slide.shapes:
        if hasattr(shape, "text"):
            parts.append(shape.text)
        if shape.has_table:
            for row in shape.table.rows:
                parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def main() -> None:
    prs = Presentation(PPT)
    checks = []
    checks.append(("slide_count", len(prs.slides) == 26, len(prs.slides)))
    required = {
        22: ["一致层修正", "0.6071", "0.5928", "0.6235", "0.6550", "0.6124", "superseded"],
        23: ["Q4 locked-layer", "0.0114", "0.0625", "−0.1398", "seed/split"],
        24: ["Q5 口径审计", "0.5562", "0.5417", "0.0316", "0.9524", "+0.0304"],
        25: ["94.7%", "0.9904", "0.9611", "0.0293", "0.3089", "0.6641"],
        26: ["COV 训练种子重复", "0.061122", "0.059440", "training-seed robust=false", "0.0000796"],
    }
    for page, tokens in required.items():
        text = slide_text(prs.slides[page - 1])
        for token in tokens:
            checks.append((f"slide{page}:{token}", token in text, token))
    for page in [22, 23, 24, 25, 26]:
        fonts = []
        for shape in prs.slides[page - 1].shapes:
            if not hasattr(shape, "text_frame"):
                continue
            for p in shape.text_frame.paragraphs:
                for run in p.runs:
                    if run.text.strip():
                        fonts.append(run.font.name)
        checks.append((f"slide{page}:font", bool(fonts) and all(f == "微软雅黑" for f in fonts), sorted(set(fonts))))
    failed = [c for c in checks if not c[1]]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "assertion_results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["check", "pass", "observed"])
        for name, ok, observed in checks:
            writer.writerow([name, ok, observed])
    (OUT / "summary.json").write_text(json.dumps({"checks": len(checks), "failed": len(failed), "all_pass": not failed}, indent=1) + "\n")
    if failed:
        raise RuntimeError(f"PPT assertions failed: {failed}")
    print("PPT_ASSERT_OK", len(checks))


if __name__ == "__main__":
    main()
