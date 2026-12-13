# P2.52 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4589, fail: 0
- FTlearn test150 F1: 0.6578±0.0072
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FTlearn−FTv15: -0.0010 CI[-0.0021,-0.0000]
- 逐种子 FTlearn>FTv15: 0/3

## gates

- FTlearn_f1_ge_FTv15_plus_margin: False
- delta_FTlearn_FTv15_ci_lower_gt_0: False
- FTlearn_precision_ge_FTv15_minus_margin: True
- FTlearn_recall_ge_FTv15_minus_margin: True
- seed_wins_FTlearn_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
