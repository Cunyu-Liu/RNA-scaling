#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "补证_P2_20261125"


def main() -> None:
    prereg = (BASE / "prereg/P2_27_solver_v9_listwise.md").read_text()
    script = (BASE / "staging/p2_27_solver_v9_listwise.py").read_text()
    analysis = (BASE / "staging/p2_27_analyze.py").read_text()
    finalizer = (ROOT / "交接文档/组会PPT_build/finalize_solver_v9.py").read_text()
    checks = {
        "prereg_split": all(value in prereg for value in ("900 train / 100 validation", "test[:150]")),
        "prereg_pool": "top-10" in prereg,
        "prereg_training": all(value in prereg for value in ("60 epochs", "patience=6", "lr=1e-3", "weight_decay=0.01")),
        "prereg_margin": "+0.01" in prereg,
        "script_constants": all(value in script for value in ("K = 10", "SEED = 2701", "MAX_EPOCHS = 60", "PATIENCE = 6")),
        "script_split": all(value in script for value in ("train_sample[-100:]", "train_sample[:-100]", "test[:150]")),
        "script_validation_only": "hidden_val" in script and 'calibrate(raw_val, bonus_val, val, pools["val"])' in script,
        "analysis_arms": all(value in analysis for value in ("pointwise_pool", "listwise_pool_v9")),
        "finalizer_margin": 'summary["delta_listwise_vs_v8"] < 0.01' in finalizer,
        "finalizer_150": 'analysis.get("n_sequences") != 150' in finalizer,
    }
    for name, passed in checks.items():
        print(name, "PASS" if passed else "FAIL")
    if not all(checks.values()):
        raise SystemExit(1)
    print("P2_27_PROTOCOL_CONSISTENCY_OK", len(checks))


if __name__ == "__main__":
    main()
