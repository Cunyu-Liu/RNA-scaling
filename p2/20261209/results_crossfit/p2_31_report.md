# P2.31 cross-fit pointwise 独立确认与 2×2 机制归因报告

> 只读冻结产物，独立重算 1863 项校验全过；不重训、不改参数。

## test150 主表（mean±SD，3 种子）

| 臂 | 池 | 网格 | pair-F1 | precision | recall |
|---|---|---|---:|---:|---:|
| insample_orig | in-sample | original | 0.6088±0.0119 | 0.6187 | 0.6335 |
| insample_ext | in-sample | extended | 0.6117±0.0105 | 0.6005 | 0.6681 |
| crossfit_orig | cross-fit | original | 0.6058±0.0122 | 0.6072 | 0.6426 |
| crossfit_ext | cross-fit | extended | 0.5987±0.0275 | 0.6139 | 0.6297 |
| v8（P2.28 参照） | in-sample | original | 0.5668 | 0.5481 | 0.6316 |

## 析因效应（配对 sequence-bootstrap 95% CI）

| 效应 | 均值差 | 95% CI |
|---|---:|---|
| cross-fit 主效应 Δ_pool=mean(C,D)−mean(A,B) | -0.0080 | [-0.0179, +0.0017] |
| grid 主效应 Δ_grid=mean(B,D)−mean(A,C) | -0.0021 | [-0.0092, +0.0058] |
| SOTA 确认 Δ_Dv8=D−v8 | +0.0319 | [+0.0137, +0.0492] |
| 交互 (D−C)−(B−A) | -0.0099 | [-0.0192, -0.0010] |

## pass 闸（逐条重算）

| 闸 | 结果 |
|---|---|
| D_f1_ge_v8_plus_margin | PASS |
| delta_Dv8_ci_lower_gt_0 | PASS |
| delta_pool_ci_lower_gt_0 | FAIL |
| D_precision_ge_v8_minus_margin | PASS |
| D_recall_ge_v8_minus_margin | PASS |
| seed_wins_D_over_B_ge_2of3 | FAIL |

种子胜 D>B：1/3

## 裁决：预注册 pass = **False**

未通过预注册：只登记机制诊断，不更新 SOTA。需检查 Δ_pool/Δ_grid 归因与逐种子稳定性。
