#!/bin/bash
# Sequential full-GPU training (max throughput) + solver in the gap after 300M-s29.
export PYTHONPATH=/home/cunyuliu/rna-sc-p2/code_git
REC=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/data/release22_split_8080_recovered.parquet
export RNA_SC_SPLIT_8080=$REC
PY=/home/cunyuliu/rna-sc-p2/venv-core/bin/python
R=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/runs_recover
L=/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs
cd /home/cunyuliu/rna-sc-p2
BUD=1900122218
$PY -m rna_sc.train --model RNA-Sc-300M --seed 29 --device 0 --out-dir $R/RNA-Sc-300M_s29 --train-parquet $REC --budget-nt $BUD > $L/train_300m_s29.log 2>&1
$PY p2_15_solver_comparison.py > $L/p2_15_solver.log 2>&1
$PY -m rna_sc.train --model RNA-Sc-300M --seed 43 --device 0 --out-dir $R/RNA-Sc-300M_s43 --train-parquet $REC --budget-nt $BUD > $L/train_300m_s43.log 2>&1
$PY -m rna_sc.train --model RNA-Sc-650M --seed 29 --device 0 --out-dir $R/RNA-Sc-650M_s29 --train-parquet $REC --budget-nt $BUD > $L/train_650m_s29.log 2>&1
$PY -m rna_sc.train --model RNA-Sc-650M --seed 43 --device 0 --out-dir $R/RNA-Sc-650M_s43 --train-parquet $REC --budget-nt $BUD > $L/train_650m_s43.log 2>&1
echo ALL_TRAIN_DONE