# P2.46 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4607, fail: 0
- FT8 test150 F1: 0.6154±0.0214
- FT4 test150 F1: 0.6373（v14 登记 0.6413）
- 主端点 Δ_FT8−FT4: -0.0219 CI[-0.0352,-0.0081]
- 逐种子 FT8>FT4: 0/3

## gates

- FT8_f1_ge_FT4_plus_margin: False
- delta_FT8_FT4_ci_lower_gt_0: False
- FT8_precision_ge_FT4_minus_margin: False
- FT8_recall_ge_FT4_minus_margin: True
- seed_wins_FT8_over_FT4_ge_2of3: False
- FT4_mean_within_v14_tol: True
