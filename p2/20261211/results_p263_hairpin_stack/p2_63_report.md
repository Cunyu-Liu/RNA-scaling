# P2.63 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4609, fail: 0
- FT20Fhp test150 F1: 0.6654±0.0049
- FT20Fstack test150 F1: 0.6641（P2.58 登记 0.6641）
- 主端点 Δ_FT20Fhp−FT20Fstack: +0.0013 CI[-0.0027,+0.0054]
- 逐种子 FT20Fhp>FT20Fstack: 1/3
- (w_base,w_loop) per-seed: [[0.25, 0.0], [2.0, 0.1], [0.25, 0.0]]

## gates

- FT20Fhp_f1_ge_FT20Fstack_plus_margin: False
- delta_FT20Fhp_FT20Fstack_ci_lower_gt_0: False
- FT20Fhp_precision_ge_FT20Fstack_minus_margin: True
- FT20Fhp_recall_ge_FT20Fstack_minus_margin: True
- seed_wins_FT20Fhp_over_FT20Fstack_ge_2of3: False
- FT20Fstack_mean_within_focal20_tol: True
