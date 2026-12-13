# P2.47 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 639, fail: 0
- ENS test150 F1: 0.6401（P 0.6161/R 0.7131）
- v14 seedmean F1: 0.6413（登记 0.6413，最佳单种子 0.6572）
- 主端点 Δ_ens−v14: -0.0013 CI[-0.0151,+0.0122]

## gates

- ens_f1_ge_v14_plus_margin: False
- delta_ens_v14_ci_lower_gt_0: False
- ens_precision_ge_v14_minus_margin: False
- ens_recall_ge_v14_minus_margin: True
- ens_f1_ge_v14_best_minus_tol: False
- v14_mean_within_tol: True
