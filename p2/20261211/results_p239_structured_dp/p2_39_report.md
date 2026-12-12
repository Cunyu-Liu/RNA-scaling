# P2.39 独立校验报告

- pass = **False**（verification_pass=False, prereg_pass=False）
- checks: 4589, fail: 1
- SP test150 F1: 0.3349±0.0271
- PW test150 F1: 0.5884（v10 登记 0.6117）
- 主端点 Δ_SP−PW: -0.2535 CI[-0.2923,-0.2157]
- 逐种子 SP>PW: 0/3

## gates

- SP_f1_ge_PW_plus_margin: False
- delta_SP_PW_ci_lower_gt_0: False
- SP_precision_ge_PW_minus_margin: False
- SP_recall_ge_PW_minus_margin: False
- seed_wins_SP_over_PW_ge_2of3: False
- PW_mean_within_v10_tol: False

## failures

- PW_protocol_consistency: 0.5883829470901218 vs 0.6117
