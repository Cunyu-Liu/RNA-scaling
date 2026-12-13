# P2.54 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4607, fail: 0
- FTturner test150 F1: 0.6574±0.0095
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FTturner−FTv15: -0.0014 CI[-0.0057,+0.0029]
- 逐种子 FTturner>FTv15: 1/3
- w_base_turner per-seed: [0.25, 0.25, 0.25]；w_base_v15 per-seed: [0.5, 0.5, 0.5]

## gates

- FTturner_f1_ge_FTv15_plus_margin: False
- delta_FTturner_FTv15_ci_lower_gt_0: False
- FTturner_precision_ge_FTv15_minus_margin: True
- FTturner_recall_ge_FTv15_minus_margin: True
- seed_wins_FTturner_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
