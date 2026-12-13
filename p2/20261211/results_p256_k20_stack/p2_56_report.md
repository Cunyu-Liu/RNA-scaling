# P2.56 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4613, fail: 0
- FT20stack test150 F1: 0.6411±0.0249
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FT20stack−FTv15: -0.0177 CI[-0.0284,-0.0063]
- 逐种子 FT20stack>FTv15: 1/3
- K20 test 池召回: 0.9181（K10: 0.8460）
- 描述性：FT20stack vs P2.44 FT20 标准 Nussinov 0.6341

## gates

- FT20stack_f1_ge_FTv15_plus_margin: False
- delta_FT20stack_FTv15_ci_lower_gt_0: False
- FT20stack_precision_ge_FTv15_minus_margin: False
- FT20stack_recall_ge_FTv15_minus_margin: True
- seed_wins_FT20stack_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
