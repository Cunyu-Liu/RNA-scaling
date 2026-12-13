# P2.59 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4615, fail: 0
- FT10Fstack test150 F1: 0.6472±0.0112
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FT10Fstack−FTv15: -0.0116 CI[-0.0217,-0.0004]
- 逐种子 FT10Fstack>FTv15: 1/3
- w_base per-seed (v15/ft10f): [[0.5, 0.5], [0.5, 1.0], [0.5, 0.25]]

## gates

- FT10Fstack_f1_ge_FTv15_plus_margin: False
- delta_FT10Fstack_FTv15_ci_lower_gt_0: False
- FT10Fstack_precision_ge_FTv15_minus_margin: True
- FT10Fstack_recall_ge_FTv15_minus_margin: False
- seed_wins_FT10Fstack_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
