# P2.45 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4606, fail: 0
- FT20F test150 F1: 0.6522±0.0079
- FT10 test150 F1: 0.6457（v14 登记 0.6413）
- 主端点 Δ_FT20F−FT10: +0.0065 CI[-0.0035,+0.0163]
- 逐种子 FT20F>FT10: 3/3

## gates

- FT20F_f1_ge_FT10_plus_margin: False
- delta_FT20F_FT10_ci_lower_gt_0: False
- FT20F_precision_ge_FT10_minus_margin: True
- FT20F_recall_ge_FT10_minus_margin: True
- seed_wins_FT20F_over_FT10_ge_2of3: True
- FT10_mean_within_v14_tol: True
