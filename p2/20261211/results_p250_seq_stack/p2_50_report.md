# P2.50 独立校验报告

- pass = **True**（verification_pass=True, prereg_pass=True）
- checks: 4586, fail: 0
- FTseq test150 F1: 0.6588±0.0067
- FT test150 F1: 0.6461（v14 登记 0.6413）
- 主端点 Δ_FTseq−FT: +0.0127 CI[+0.0046,+0.0209]
- 逐种子 FTseq>FT: 3/3

## gates

- FTseq_f1_ge_FT_plus_margin: True
- delta_FTseq_FT_ci_lower_gt_0: True
- FTseq_precision_ge_FT_minus_margin: True
- FTseq_recall_ge_FT_minus_margin: True
- seed_wins_FTseq_over_FT_ge_2of3: True
- FT_mean_within_v14_tol: True
