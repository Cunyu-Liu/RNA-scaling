import os
import sys

sys.path.insert(0, "/home/cunyuliu/rna-sc-p2")
sys.path.insert(0, "/home/cunyuliu/rna-sc-p2/code_git")

import rna_sc.train as train

split = os.environ.get("RNA_SC_SPLIT_8080")
if not split:
    raise SystemExit("RNA_SC_SPLIT_8080 is required")
if not os.path.isfile(split):
    raise SystemExit(f"missing recovered split: {split}")
train.SPLIT_8080 = split
train.main()
