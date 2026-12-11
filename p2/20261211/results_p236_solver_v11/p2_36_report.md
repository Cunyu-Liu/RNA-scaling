# P2.36 独立校验报告

- pass = **False**（verification_pass=True, prereg_pass=False）
- checks: 9203, fail: 0
- candidate arm: R2K10（validation 选择）
- R1K10 (v10 复现): 0.6117
- candidate test150 F1: 0.6112±0.0099

- delta_self10: -0.0005 CI[-0.0128,+0.0111]
- delta_K20: -0.0092 CI[-0.0202,+0.0018]
- delta_self20: +0.0158 CI[+0.0075,+0.0245]
- delta_cand: -0.0005 CI[-0.0126,+0.0111]

## gates

- repro_R1K10_all_seeds: True
- cand_f1_ge_R1K10_plus_margin: False
- delta_cand_ci_lower_gt_0: False
- cand_precision_ge_R1K10_minus_margin: True
- cand_recall_ge_R1K10_minus_margin: True
- seed_wins_cand_ge_2of3: False
