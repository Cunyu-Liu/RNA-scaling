# P2.55 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 4608, fail: 0
- FTmea test150 F1: 0.6511±0.0058
- FTv15 test150 F1: 0.6588（v15 登记 0.6588）
- 主端点 Δ_FTmea−FTv15: -0.0077 CI[-0.0208,+0.0067]
- 逐种子 FTmea>FTv15: 0/3
- (gamma,w_base) per-seed: [[8.0, 2.0], [8.0, 2.0], [8.0, 2.0]]；w_base_v15 per-seed: [0.5, 0.5, 0.5]

## gates

- FTmea_f1_ge_FTv15_plus_margin: False
- delta_FTmea_FTv15_ci_lower_gt_0: False
- FTmea_precision_ge_FTv15_minus_margin: True
- FTmea_recall_ge_FTv15_minus_margin: False
- seed_wins_FTmea_over_FTv15_ge_2of3: False
- FTv15_mean_within_v15_tol: True
