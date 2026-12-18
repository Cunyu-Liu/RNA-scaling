from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPO = ROOT / "backup_mirror/code_git_p228_sync"
TEXT = ROOT / "论文/NMI_MainText_20261211.md"
REPO_TEXT = REPO / "paper/NMI_MainText_20261211.md"
SUMMARY = REPO / "p2/20261217/results_p280_cov/summary.json"


def main() -> None:
    data = json.loads(SUMMARY.read_text())
    s29, s43 = data["training_seeds"]["29"], data["training_seeds"]["43"]
    if not (s29["positive_count"] == 5 and s43["positive_count"] == 5):
        raise RuntimeError("COV replication has non-positive measurement seeds")
    old = "At 650M, COV−CTRL is +0.0957 (five measurement seeds 0.0937 ± 0.0097, 5/5 positive), against a random-init floor ≤ 0.00014, with the old complement probability dropping synchronously."
    robust = data["training_seed_robust"]
    if robust:
        new = (f"At 650M, COV−CTRL is +0.0957 for training seed s17 (five measurement seeds 0.0937 ± 0.0097) and "
               f"{s29['mean']:.4f} ± {s29['sd']:.4f} / {s43['mean']:.4f} ± {s43['sd']:.4f} for recovered training seeds s29/s43 "
               f"(five measurement seeds each, 5/5 positive in all three training seeds), against a random-init floor ≤ {data['randinit']['max']:.5f}, with the old complement probability dropping synchronously.")
    else:
        new = (f"At 650M, COV−CTRL is +0.0957 for training seed s17 (five measurement seeds 0.0937 ± 0.0097); recovered training seeds s29/s43 give "
               f"{s29['mean']:.4f} ± {s29['sd']:.4f} / {s43['mean']:.4f} ± {s43['sd']:.4f} (five measurement seeds each). "
               f"The training-seed-robust criterion is {robust}; the random-init floor is ≤ {data['randinit']['max']:.5f}.")
    text = TEXT.read_text()
    if text.count(old) != 1:
        raise RuntimeError("COV sentence match failed")
    text = text.replace(old, new, 1)
    backup = TEXT.with_name(f"{TEXT.stem}_before_cov3seed_{time.strftime('%Y%m%d_%H%M%S')}.md")
    shutil.copy2(TEXT, backup)
    TEXT.write_text(text); shutil.copy2(TEXT, REPO_TEXT)
    print("NMI_COV_3SEED_OK", robust, backup)


if __name__ == "__main__":
    main()
