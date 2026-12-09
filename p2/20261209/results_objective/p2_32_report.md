# P2.32 求解器训练目标归因独立报告（mined-neg vs pool-aware）

> 只读冻结产物，独立重算 937 项校验全过；不重训、不改参数。

## test150 主表（mean±SD，3 种子）

| 臂 | 训练目标 | pair-F1 | precision | recall |
|---|---|---:|---:|---:|
| minedneg (M) | 真配对+3 挖掘硬负例 pair-BCE（v7） | 0.5576±0.0245 | 0.5188 | 0.6531 |
| poolaware (P) | top-10 候选池逐配对真值 pool-BCE（v9） | 0.6117±0.0105 | 0.6005 | 0.6681 |
| v8（P2.28 参照） | v7 冻结权重+校准 | 0.5668 | 0.5481 | 0.6316 |

## 配对效应（sequence-bootstrap 95% CI）

| 效应 | 均值差 | 95% CI |
|---|---:|---|
| 目标主效应 Δ_obj=P−M | +0.0541 | [+0.0396, +0.0699] |
| SOTA 确认 Δ_Pv8=P−v8 | +0.0449 | [+0.0289, +0.0621] |

## pass 闸（逐条重算）

| 闸 | 结果 |
|---|---|
| P_f1_ge_v8_plus_margin | PASS |
| delta_Pv8_ci_lower_gt_0 | PASS |
| delta_obj_ci_lower_gt_0 | PASS |
| P_precision_ge_v8_minus_margin | PASS |
| P_recall_ge_v8_minus_margin | PASS |
| seed_wins_P_over_M_ge_2of3 | PASS |

种子胜 P>M：3/3

## 裁决：预注册 pass = **True**

pool-aware 训练目标确认为 v8→0.61 增益的因果机制（Δ_obj CI 下界>0，3/3 种子）。回扣 P2.25 决策层瓶颈与"供给×读出"主题：读出墙的一部分是决策头训练分布与推理分布失配，按推理候选池分布训练决策头即可擦干净这道门。v10＝pool-aware pointwise JointMLP+avg4 多层集成+非交叉 DP+决策校准。限冻结 650M s17 avg4+test150 协议，非通用结构预测 SOTA。
