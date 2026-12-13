# P2.58 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4613, fail: 0
- FT20Fstack test150 F1: 0.6641±0.0027
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FT20Fstack−FTv15: +0.0053 CI[-0.0062,+0.0178]
- 逐种子 FT20Fstack>FTv15: 3/3
- K20 test 池召回: 0.9181（K10: 0.8460）
- 描述性：vs P2.45 FT20F focal K20 标准 0.6522（堆叠增益）；vs P2.56 FT20stack BCE K20+堆叠 0.6411（隔离 focal）

## gates

- FT20Fstack_f1_ge_FTv15_plus_margin: False
- delta_FT20Fstack_FTv15_ci_lower_gt_0: False
- FT20Fstack_precision_ge_FTv15_minus_margin: True
- FT20Fstack_recall_ge_FTv15_minus_margin: True
- seed_wins_FT20Fstack_over_FTv15_ge_2of3: True
- FTv15_mean_within_v15_tol: True
