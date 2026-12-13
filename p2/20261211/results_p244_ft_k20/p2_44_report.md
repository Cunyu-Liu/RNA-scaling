# P2.44 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4601, fail: 0
- FT20 test150 F1: 0.6341±0.0243
- FT10 test150 F1: 0.6457（v14 登记 0.6413）
- 主端点 Δ_FT20−FT10: -0.0116 CI[-0.0220,-0.0008]
- 逐种子 FT20>FT10: 1/3

## gates

- FT20_f1_ge_FT10_plus_margin: False
- delta_FT20_FT10_ci_lower_gt_0: False
- FT20_precision_ge_FT10_minus_margin: True
- FT20_recall_ge_FT10_minus_margin: True
- seed_wins_FT20_over_FT10_ge_2of3: False
- FT10_mean_within_v14_tol: True
