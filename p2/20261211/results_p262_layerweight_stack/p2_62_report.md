# P2.62 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4621, fail: 0
- FTlwFstack test150 F1: 0.6643±0.0113
- FTavg4Fstack test150 F1: 0.6641（P2.58 登记 0.6641）
- 主端点 Δ_FTlwFstack−FTavg4Fstack: +0.0002 CI[-0.0073,+0.0075]
- 逐种子 FTlwFstack>FTavg4Fstack: 1/3
- layer_weights per-seed: [[0.26187, 0.26205, 0.24864, 0.22744], [0.26365, 0.26332, 0.25324, 0.21979], [0.26154, 0.2608, 0.25327, 0.22439]]

## gates

- FTlwFstack_f1_ge_FTavg4Fstack_plus_margin: False
- delta_FTlwFstack_FTavg4Fstack_ci_lower_gt_0: False
- FTlwFstack_precision_ge_FTavg4Fstack_minus_margin: True
- FTlwFstack_recall_ge_FTavg4Fstack_minus_margin: True
- seed_wins_FTlwFstack_over_FTavg4Fstack_ge_2of3: False
- FTavg4Fstack_mean_within_focal20_tol: True
