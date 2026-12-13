# P2.48 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4600, fail: 0
- IXFT test150 F1: 0.6331±0.0147
- FT test150 F1: 0.6457（v14 登记 0.6413）
- 主端点 Δ_IXFT−FT: -0.0126 CI[-0.0253,-0.0006]
- 逐种子 IXFT>FT: 1/3

## gates

- IXFT_f1_ge_FT_plus_margin: False
- delta_IXFT_FT_ci_lower_gt_0: False
- IXFT_precision_ge_FT_minus_margin: True
- IXFT_recall_ge_FT_minus_margin: True
- seed_wins_IXFT_over_FT_ge_2of3: False
- FT_mean_within_v14_tol: True
