# P2.49 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4586, fail: 0
- FTstack test150 F1: 0.6542±0.0111
- FT test150 F1: 0.6461（v14 登记 0.6413）
- 主端点 Δ_FTstack−FT: +0.0082 CI[+0.0014,+0.0148]
- 逐种子 FTstack>FT: 3/3

## gates

- FTstack_f1_ge_FT_plus_margin: False
- delta_FTstack_FT_ci_lower_gt_0: True
- FTstack_precision_ge_FT_minus_margin: True
- FTstack_recall_ge_FT_minus_margin: True
- seed_wins_FTstack_over_FT_ge_2of3: True
- FT_mean_within_v14_tol: True
