# P2.57 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4606, fail: 0
- FTjoint test150 F1: 0.6588±0.0071
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FTjoint−FTv15: -0.0000 CI[-0.0054,+0.0058]
- 逐种子 FTjoint>FTv15: 1/3
- joint (temp,w_base) per-seed: [[4.0, 0.5], [4.0, 0.5], [4.0, 0.5]]

## gates

- FTjoint_f1_ge_FTv15_plus_margin: False
- delta_FTjoint_FTv15_ci_lower_gt_0: False
- FTjoint_precision_ge_FTv15_minus_margin: True
- FTjoint_recall_ge_FTv15_minus_margin: True
- seed_wins_FTjoint_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
