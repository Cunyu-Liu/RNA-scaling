# P2.60 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4615, fail: 0
- FT30Fstack test150 F1: 0.6548±0.0070
- FT20Fstack test150 F1: 0.6641（P2.58 登记 0.6641）
- 主端点 Δ_FT30Fstack−FT20Fstack: -0.0093 CI[-0.0183,-0.0007]
- 逐种子 FT30Fstack>FT20Fstack: 0/3
- K30 test 池召回: 0.9515（K20: 0.9181）

## gates

- FT30Fstack_f1_ge_FT20Fstack_plus_margin: False
- delta_FT30Fstack_FT20Fstack_ci_lower_gt_0: False
- FT30Fstack_precision_ge_FT20Fstack_minus_margin: True
- FT30Fstack_recall_ge_FT20Fstack_minus_margin: True
- seed_wins_FT30Fstack_over_FT20Fstack_ge_2of3: False
- FT20Fstack_mean_within_focal20_tol: True
