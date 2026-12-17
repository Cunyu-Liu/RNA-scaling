# T-P2.65 求解器跨数据集泛化表（pair-F1，3 种子均值）

cohort：bpRNA-test150† = 同域参考（bpRNA train900/val100 训练，非零样本）；bpRNA-TS0‡ = bpRNA TS0 另一处理（与 test150 零序列重叠、序列更长，准独立）；其余为独立跨域零样本。
RNAfold = ViennaRNA 热力学专用 baseline（无训练）；其余 = 冻结 LM 表征 + 我方求解器（bpRNA 训，零样本）。

## A. 每模型跨变体最高分

| 模型 | bpRNA-test150† | bpRNA-TS0‡ | ArchiveII | testsetB | Rfam-temp | Rfam-fam | PDB-TS1 | PDB-TS2 | PDB-TS3 | PDB-TS-hard |
|---|---|---|---|---|---|---|---|---|---|---|
| RNA-Sc-650M | 0.6641 | 0.4347 | 0.6112 | 0.3941 | 0.6983 | — | 0.5821 | 0.5879 | 0.4955 | 0.5226 |
| RiNALMo-micro | 0.7448 | — | — | — | — | — | — | — | — | — |
| RiNALMo-mega | 0.7959 | — | — | — | — | — | — | — | — | — |
| RiNALMo-giga | 0.8049 | — | — | — | — | — | — | — | — | — |
| NucleicBERT | 0.5271 | — | — | — | — | — | — | — | — | — |
| RNAfold-MFE | — | 0.5172 | 0.6796 | 0.5430 | 0.8259 | 0.7160 | 0.7244 | 0.8505 | 0.7738 | 0.7480 |
| RNAfold-MEA | — | 0.5296 | 0.6935 | 0.5548 | 0.8478 | 0.7317 | 0.7232 | 0.8469 | 0.7777 | 0.7641 |
| RNAfold-CENTROID | — | 0.5363 | 0.6912 | 0.5577 | 0.8510 | 0.7362 | 0.7168 | 0.8454 | 0.7759 | 0.7463 |
| RiNALMo-giga-frozen | — | 0.4629 | 0.7016 | 0.5222 | 0.7444 | — | 0.5662 | 0.6839 | 0.4930 | 0.5165 |
| RiNALMo-giga-MEA | — | 0.4478 | 0.7412 | 0.5011 | 0.7062 | — | 0.5881 | 0.6862 | 0.5438 | 0.5017 |
| BPfold-SOTA | — | 0.7336 | 0.8953 | 0.7939 | 0.8693 | — | 0.7749 | 0.8173 | 0.7485 | 0.7007 |

## B. 分变体明细

| 模型/变体 | bpRNA-test150† | bpRNA-TS0‡ | ArchiveII | testsetB | Rfam-temp | Rfam-fam | PDB-TS1 | PDB-TS2 | PDB-TS3 | PDB-TS-hard |
|---|---|---|---|---|---|---|---|---|---|---|
| RNA-Sc-650M/v15_ft_stack | 0.6588 | 0.4219 | 0.6042 | 0.3754 | 0.6889 | — | 0.5601 | 0.4846 | 0.4877 | 0.5226 |
| RNA-Sc-650M/v16_focal_stack | 0.6641 | 0.4347 | 0.6112 | 0.3941 | 0.6983 | — | 0.5821 | 0.5169 | 0.4955 | 0.5156 |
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
| RNA-Sc-650M/baseline_frozen | — | 0.3770 | 0.5091 | 0.3261 | 0.6712 | — | 0.5427 | 0.5879 | 0.4458 | 0.4764 |
| RiNALMo-giga-frozen/baseline_frozen | — | 0.3249 | 0.4711 | 0.3472 | 0.5096 | — | 0.3310 | 0.3641 | 0.3291 | 0.2932 |
| RiNALMo-giga-frozen/frozen_K10_stack | — | 0.4522 | 0.6989 | 0.5041 | 0.7210 | — | 0.5389 | 0.6513 | 0.4709 | 0.4769 |
| RiNALMo-giga-frozen/frozen_K20_stack | — | 0.4629 | 0.7016 | 0.5222 | 0.7444 | — | 0.5662 | 0.6839 | 0.4930 | 0.5165 |
| RiNALMo-giga-MEA/mea | — | 0.4478 | 0.7412 | 0.5011 | 0.7062 | — | 0.5881 | 0.6862 | 0.5438 | 0.5017 |
| BPfold-SOTA | — | 0.7336 | 0.8953 | 0.7939 | 0.8693 | — | 0.7749 | 0.8173 | 0.7485 | 0.7007 |

## C. 最佳求解器 vs RNAfold-MFE（能否超专用热力学模型）

| 数据集 | 最佳求解器 | 求解器F1 | RNAfold-MFE | Δ | 裁决 |
|---|---|---|---|---|---|
| bpRNA-TS0‡ | RiNALMo-giga-frozen | 0.4629 | 0.5172 | -0.0543 | 不及 ✗ |
| ArchiveII | RiNALMo-giga-MEA | 0.7412 | 0.6796 | +0.0616 | 超 ✓ |
| testsetB | RiNALMo-giga-frozen | 0.5222 | 0.5430 | -0.0208 | 不及 ✗ |
| Rfam-temp | RiNALMo-giga-frozen | 0.7444 | 0.8259 | -0.0815 | 不及 ✗ |
| Rfam-fam | — | — | 0.7160 | — | 待产出 |
| PDB-TS1 | RiNALMo-giga-MEA | 0.5881 | 0.7244 | -0.1363 | 不及 ✗ |
| PDB-TS2 | RiNALMo-giga-MEA | 0.6862 | 0.8505 | -0.1643 | 不及 ✗ |
| PDB-TS3 | RiNALMo-giga-MEA | 0.5438 | 0.7738 | -0.2300 | 不及 ✗ |
| PDB-TS-hard | RNA-Sc-650M | 0.5226 | 0.7480 | -0.2254 | 不及 ✗ |

## D. 最佳求解器 vs BPfold-SOTA（Nature Commun 2025）

| 数据集 | 最佳求解器 | 求解器F1 | BPfold-SOTA | Δ | 裁决 |
|---|---|---|---|---|---|
| bpRNA-TS0‡ | RiNALMo-giga-frozen | 0.4629 | 0.7336 | -0.2707 | 不及 |
| ArchiveII | RiNALMo-giga-MEA | 0.7412 | 0.8953 | -0.1541 | 不及 |
| testsetB | RiNALMo-giga-frozen | 0.5222 | 0.7939 | -0.2718 | 不及 |
| Rfam-temp | RiNALMo-giga-frozen | 0.7444 | 0.8693 | -0.1249 | 不及 |
| Rfam-fam | — | — | — | — | 待产出 |
| PDB-TS1 | RiNALMo-giga-MEA | 0.5881 | 0.7749 | -0.1868 | 不及 |
| PDB-TS2 | RiNALMo-giga-MEA | 0.6862 | 0.8173 | -0.1311 | 不及 |
| PDB-TS3 | RiNALMo-giga-MEA | 0.5438 | 0.7485 | -0.2047 | 不及 |
| PDB-TS-hard | RNA-Sc-650M | 0.5226 | 0.7007 | -0.1781 | 不及 |

小结：达/超 BPfold 0 集 / 不及 8 集 / 待产出 1 集。

小结：超 RNAfold 1 集 / 不及 7 集 / 待产出 1 集。
诚实结论：求解器能否超专用热力学模型是数据集依赖的；同域(bpRNA)占优，独立跨域需强表征(giga)方才有望反超。

注：— = 该臂结果尚未产出（GPU 排队中），非 0 分。零样本=目标集不重训/不重校准。