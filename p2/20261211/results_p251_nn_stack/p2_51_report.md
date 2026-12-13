# P2.51 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4592, fail: 0
- FTnn test150 F1: 0.6543±0.0124
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FTnn−FTv15: -0.0045 CI[-0.0076,-0.0016]
- 逐种子 FTnn>FTv15: 1/3

## gates

- FTnn_f1_ge_FTv15_plus_margin: False
- delta_FTnn_FTv15_ci_lower_gt_0: False
- FTnn_precision_ge_FTv15_minus_margin: True
- FTnn_recall_ge_FTv15_minus_margin: True
- seed_wins_FTnn_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
