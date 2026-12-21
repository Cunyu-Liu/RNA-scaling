#!/usr/bin/env python3
"""Run P2.84 with the bit-exact C decoder accelerator patched in."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    spec = importlib.util.spec_from_file_location("p2_84_budget_readout", HERE / "p2_84_budget_readout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    original_load = mod.load_modules

    def load_modules(src):
        p25, p26, v9, p28, p31 = original_load(src)
        import p2_84_accel
        p2_84_accel.patch(p25, p26)
        print("P284_ACCEL patched", flush=True)
        return p25, p26, v9, p28, p31

    mod.load_modules = load_modules
    sys.argv = [str(HERE / "p2_84_budget_readout.py")] + sys.argv[1:]
    mod.main()


if __name__ == "__main__":
    main()
