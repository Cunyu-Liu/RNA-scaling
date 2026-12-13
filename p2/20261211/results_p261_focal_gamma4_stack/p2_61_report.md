# P2.61 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4615, fail: 0
- FT20F4stack test150 F1: 0.6484±0.0055
- FT20F2stack test150 F1: 0.6641（P2.58 登记 0.6641）
- 主端点 Δ_FT20F4stack−FT20F2stack: -0.0157 CI[-0.0257,-0.0067]
- 逐种子 FT20F4stack>FT20F2stack: 0/3
- K20c test 池召回: 0.9181（K20: 0.9181）

## gates

- FT20F4stack_f1_ge_FT20F2stack_plus_margin: False
- delta_FT20F4stack_FT20F2stack_ci_lower_gt_0: False
- FT20F4stack_precision_ge_FT20F2stack_minus_margin: True
- FT20F4stack_recall_ge_FT20F2stack_minus_margin: True
- seed_wins_FT20F4stack_over_FT20F2stack_ge_2of3: False
- FT20F2stack_mean_within_focal20_tol: True
