# P2.53 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4609, fail: 0
- FTuv test150 F1: 0.6583±0.0060
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FTuv−FTv15: -0.0005 CI[-0.0017,+0.0006]
- 逐种子 FTuv>FTv15: 0/3
- (u,v) per-seed: [[0.5, 0.25], [0.5, 0.5], [0.5, 0.25]]；w_base per-seed: [0.5, 0.5, 0.5]

## gates

- FTuv_f1_ge_FTv15_plus_margin: False
- delta_FTuv_FTv15_ci_lower_gt_0: False
- FTuv_precision_ge_FTv15_minus_margin: True
- FTuv_recall_ge_FTv15_minus_margin: True
- seed_wins_FTuv_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
