# P2.43 独立校验报告

- pass = **True**（verification_pass=True, prereg_pass=True）
- checks: 4587, fail: 0
- FT test150 F1: 0.6413±0.0139
- PW test150 F1: 0.6117（v10 登记 0.6117）
- 主端点 Δ_SP−PW: +0.0297 CI[+0.0150,+0.0451]
- 逐种子 SP>PW: 3/3

## gates

- FT_f1_ge_PW_plus_margin: True
- delta_FT_PW_ci_lower_gt_0: True
- FT_precision_ge_PW_minus_margin: True
- FT_recall_ge_PW_minus_margin: True
- seed_wins_FT_over_PW_ge_2of3: True
- PW_mean_within_v10_tol: True
