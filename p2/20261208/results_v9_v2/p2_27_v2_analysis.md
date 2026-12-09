# P2.27 v2 求解器 v9 修订版独立分析

> 只读冻结产物（solver_v9_listwise_v2.json / predictions.jsonl / candidate_pools.json / freeze_manifest.json / provenance.json），
> v8 参照来自 P2.28 v8_calibrated_frozen；不重训、不改参数。完整性校验 623 项全部通过后才产出本报告。

## 跨 seed 总体（test150，mean±SD，ddof=1）

| 指标 | pointwise-pool | listwise-pool v9 | v8 (P2.28) |
|---|---:|---:|---:|
| pair-F1 | 0.5987±0.0275 | 0.5881±0.0129 | 0.5668 |
| precision | 0.6139±0.0095 | 0.5718±0.0217 | 0.5481 |
| recall | 0.6297±0.0485 | 0.6558±0.0196 | 0.6316 |

## 每 seed test150

| seed | 臂 | F1 | precision | recall | F1 95% CI |
|---|---|---:|---:|---:|---|
| 2701 | pointwise_pool | 0.5691 | 0.6148 | 0.5749 | [0.5211, 0.6160] |
| 2701 | listwise_pool_v9 | 0.5742 | 0.5635 | 0.6356 | [0.5217, 0.6259] |
| 2702 | pointwise_pool | 0.6036 | 0.6041 | 0.6468 | [0.5505, 0.6539] |
| 2702 | listwise_pool_v9 | 0.5906 | 0.5555 | 0.6746 | [0.5413, 0.6387] |
| 2703 | pointwise_pool | 0.6236 | 0.6229 | 0.6674 | [0.5707, 0.6753] |
| 2703 | listwise_pool_v9 | 0.5996 | 0.5965 | 0.6573 | [0.5515, 0.6466] |

## 配对效应（sequence-bootstrap，seed-mean）

- Δ_lp = listwise − pointwise: **-0.0106**，95% CI [-0.0266, +0.0040]，正效应序列比例 0.427
- Δ_lv8 = listwise − v8: **+0.0213**，95% CI [+0.0053, +0.0375]，正效应序列比例 0.540

每 seed Δ_lp：
- seed 2701: +0.0051，CI [-0.0178, +0.0279]
- seed 2702: -0.0130，CI [-0.0320, +0.0056]
- seed 2703: -0.0240，CI [-0.0442, -0.0046]

## 长度分层（seed-mean 逐序列 F1）

| 长度 | n | pointwise | listwise | v8 | Δ_lp | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| <80 | 81 | 0.7621 | 0.7709 | 0.7410 | +0.0088 | [-0.0105, +0.0289] |
| 80-159 | 47 | 0.4548 | 0.4075 | 0.3980 | -0.0473 | [-0.0743, -0.0203] |
| >=160 | 22 | 0.3047 | 0.3011 | 0.2861 | -0.0037 | [-0.0345, +0.0274] |

## 距离分层（micro，3 seeds 合计）

| 距离 | pointwise F1 | listwise F1 | v8 F1 | Δ_lp |
|---|---:|---:|---:|---:|
| 4-10 | 0.5760 | 0.5588 | 0.5711 | -0.0172 |
| 11-30 | 0.5740 | 0.5534 | 0.5401 | -0.0207 |
| >30 | 0.5570 | 0.5431 | 0.4940 | -0.0138 |

## 互补性分层（micro，3 seeds 合计）

| 类型 | pointwise F1 | listwise F1 | v8 F1 | Δ_lp |
|---|---:|---:|---:|---:|
| complementary | 0.5872 | 0.5699 | 0.5400 | -0.0173 |
| noncomplementary | 0.2925 | 0.3225 | 0.3771 | +0.0300 |

## 候选与排序诊断（test150，跨 seed 平均）

| 指标 | pointwise-pool | listwise-pool v9 |
|---|---:|---:|
| candidate recall（全部真配对，micro） | 0.8460 | 0.8460 |
| candidate recall（eligible j−i≥4，micro） | 0.8482 | 0.8482 |
| candidate recall（eligible，macro＝P2.25 口径） | 0.8929 | 0.8929 |
| 候选集 Oracle F1（eligible，macro＝P2.25 口径） | 0.9303 | 0.9303 |
| 全池直出 F1（含非法短配对，非 Oracle） | 0.0607 | 0.0607 |
| true-pair score percentile | 0.9015 | 0.8853 |
| pred-pair score percentile | 0.9202 | 0.8882 |

口径说明：P2.25 登记值（eligible recall 0.8929、候选集 Oracle 0.9303）为逐序列 macro 平均；本表 micro 为跨序列合并计数。两口径在同一冻结池上重算一致（macro 行与 P2.25 逐位吻合）。“全池直出 F1”是把整个候选池当作预测的平凡基线，不是 Oracle；候选集 Oracle 指池内完美精度选择的上界。

池召回（重算 val/test）：val 0.7740，test 0.8460；池内无真配对计数：val 2，test 1，train 4（训练/val loss 跳过，test 仍全量计入）。

## 十项 pass 闸（逐条重算）

| 闸 | 结果 | 依据 |
|---|---|---|
| val_f1_listwise_ge_pointwise | FAIL | val F1 0.3854 >= 0.3875 |
| test_f1_listwise_ge_pointwise_plus_0.01 | FAIL | test F1 0.5881 >= 0.5987 + 0.01 |
| test_f1_listwise_ge_v8_plus_0.01 | PASS | test F1 0.5881 >= v8 + 0.01 |
| paired_ci_lp_lower_gt_0 | FAIL | Δ_lp CI lower -0.0266 > 0 |
| paired_ci_lv8_lower_gt_0 | PASS | Δ_lv8 CI lower +0.0053 > 0 |
| precision_vs_pointwise | FAIL | precision 0.5718 >= 0.6139 - 0.02 |
| precision_vs_v8 | PASS | precision >= v8 - 0.02 |
| recall_vs_pointwise | PASS | recall 0.6558 >= 0.6297 - 0.02 |
| recall_vs_v8 | PASS | recall >= v8 - 0.02 |
| seed_wins_ge_2of3 | FAIL | seed wins 1/3 >= 2 |

校准边界命中（任一模型）：True；seed wins = 1/3。

## 裁决

预注册 pass = **False**（summary 登记与独立重算一致）。
