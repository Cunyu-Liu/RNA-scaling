# T-P2.65 求解器跨数据集泛化表（pair-F1，3 种子均值）

cohort：bpRNA-test150† = 同域参考（bpRNA train900/val100 训练，非零样本）；bpRNA-ts0* = 同域扩大 held-out（与 test150 同语料）；其余为独立跨域零样本。
RNAfold = ViennaRNA 热力学专用 baseline（无训练）；其余 = 冻结 LM 表征 + 我方求解器（bpRNA 训，零样本）。

## A. 每模型跨变体最高分

| 模型 | bpRNA-test150† | bpRNA-ts0* | ArchiveII | testsetB | Rfam-temp | Rfam-fam | PDB-TS1 | PDB-TS2 | PDB-TS3 | PDB-TS-hard |
|---|---|---|---|---|---|---|---|---|---|---|
| RNA-Sc-650M | 0.6641 | — | — | — | — | — | — | — | — | — |
| RiNALMo-micro | 0.7448 | — | — | — | — | — | — | — | — | — |
| RiNALMo-mega | 0.7959 | — | — | — | — | — | — | — | — | — |
| RiNALMo-giga | 0.8049 | — | — | — | — | — | — | — | — | — |
| NucleicBERT | 0.5271 | — | — | — | — | — | — | — | — | — |
| RNAfold-MFE | — | 0.5172 | 0.6796 | 0.5430 | 0.8259 | 0.7160 | 0.7244 | 0.8505 | 0.7738 | 0.7480 |
| RNAfold-MEA | — | 0.5296 | 0.6935 | 0.5548 | 0.8478 | 0.7317 | 0.7232 | 0.8469 | 0.7777 | 0.7641 |
| RNAfold-CENTROID | — | 0.5363 | 0.6912 | 0.5577 | 0.8510 | 0.7362 | 0.7168 | 0.8454 | 0.7759 | 0.7463 |

## B. 分变体明细

| 模型/变体 | bpRNA-test150† | bpRNA-ts0* | ArchiveII | testsetB | Rfam-temp | Rfam-fam | PDB-TS1 | PDB-TS2 | PDB-TS3 | PDB-TS-hard |
|---|---|---|---|---|---|---|---|---|---|---|
| RNA-Sc-650M/v15_ft_stack | 0.6588 | — | — | — | — | — | — | — | — | — |
| RNA-Sc-650M/v16_focal_stack | 0.6641 | — | — | — | — | — | — | — | — | — |
| RiNALMo-micro/baseline_frozen | 0.7100 | — | — | — | — | — | — | — | — | — |
| RiNALMo-micro/v15_ft_stack | 0.7448 | — | — | — | — | — | — | — | — | — |
| RiNALMo-mega/baseline_frozen | 0.7687 | — | — | — | — | — | — | — | — | — |
| RiNALMo-mega/v15_ft_stack | 0.7959 | — | — | — | — | — | — | — | — | — |
| RiNALMo-giga/baseline_frozen | 0.7837 | — | — | — | — | — | — | — | — | — |
| RiNALMo-giga/v15_ft_stack | 0.8049 | — | — | — | — | — | — | — | — | — |
| NucleicBERT/baseline_frozen | 0.4580 | — | — | — | — | — | — | — | — | — |
| NucleicBERT/v15_ft_stack | 0.5271 | — | — | — | — | — | — | — | — | — |
| RNAfold-MFE | — | 0.5172 | 0.6796 | 0.5430 | 0.8259 | 0.7160 | 0.7244 | 0.8505 | 0.7738 | 0.7480 |
| RNAfold-MEA | — | 0.5296 | 0.6935 | 0.5548 | 0.8478 | 0.7317 | 0.7232 | 0.8469 | 0.7777 | 0.7641 |
| RNAfold-CENTROID | — | 0.5363 | 0.6912 | 0.5577 | 0.8510 | 0.7362 | 0.7168 | 0.8454 | 0.7759 | 0.7463 |

注：— = 该臂结果尚未产出（GPU 排队中），非 0 分。零样本=目标集不重训/不重校准。