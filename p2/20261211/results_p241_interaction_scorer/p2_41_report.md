# P2.41 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4587, fail: 0
- IX test150 F1: 0.5992±0.0037
- PW test150 F1: 0.6117（v10 登记 0.6117）
- 主端点 Δ_SP−PW: -0.0125 CI[-0.0216,-0.0033]
- 逐种子 SP>PW: 0/3

## gates

- IX_f1_ge_PW_plus_margin: False
- delta_IX_PW_ci_lower_gt_0: False
- IX_precision_ge_PW_minus_margin: True
- IX_recall_ge_PW_minus_margin: True
- seed_wins_IX_over_PW_ge_2of3: False
- PW_mean_within_v10_tol: True
