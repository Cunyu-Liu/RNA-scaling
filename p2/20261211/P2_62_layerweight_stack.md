# P2.62 预注册：学习式层加权读出 × focal K20 × 堆叠（读出表征精细化，刷分杠杆㉑·读出判别强化，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：focal γ2 K20+堆叠=0.6641 新绝对最高（P2.58，focal 隔离 +2.30pp 显著，K20+γ2 最优）。选择 gap（oracle 0.964 vs 0.664）在读出判别力。Q5 确证配对知识**分布于顶层 L24-27**，当前读出用 avg4（四层简单平均）。本卡检验**学习式层加权**（softmax 权重替代简单平均，让模型强调信息量最大的层）是否进一步提升判别→升 F1 beyond 0.6641。复用 P2.45 FT20F（avg4）ckpt 作基线（无重训），仅训练层加权读出。

## 1. 机制假设
- H_layerweight：配对知识在 L24-27 分布不均（Q5 分布式 locus）；avg4 简单平均等权对待四层，学习式 softmax 层加权可强调配对信息量最大的层→更优表征→读出判别增强→升 F1 beyond avg4（0.6641）。
- 回扣：Q5 配对知识分布式 locus（测评发现的规律）→读出表征应自适应层信息量；本卡是读出表征精细化（avg4→学习加权），与 focal 硬负例判别（P2.58）正交可叠加，直接回扣"读出判别力是选择 gap 可撬动杠杆"。

## 2. 冻结设计
- **FTavg4Fstack**＝avg4 复现（P2.45 FT20F ckpt γ2,α0.5 + K20 池 + GC 堆叠，w_base∈{0,0.25,0.5,1,2} K20 val 校准 + P2.45 FT20F 温度/阈值）＝P2.58 复现。
- **FTlwFstack**＝学习式层加权读出（layer_logits 4 维 nn.Parameter，softmax 加权 L24-27 替代 avg4；top-4 微调 + 头 + layer_logits 联合 AdamW，focal γ2,α0.5，K20 池训练，val 早停 patience6/max60，reset_top 到 base）+ K20 池 + GC 堆叠（同 w_base 网格 K20 val 校准）+ 扩展网格 validation-only 温度/阈值校准（p31.calibrate_grid）。
- 2 臂 ×3 种子 {2701,2702,2703}；选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。
- 两臂同 K20 池、同 focal γ2、同堆叠、同校准协议；唯一差异是读出表征聚合（学习 softmax 层加权 vs avg4 简单平均，及对应 ckpt/校准）。

## 3. 主端点与 pass（六条）
- Δ_FTlwFstack−FTavg4Fstack 逐序列配对 CI（2000 draws，种子 6201）；次要 Δ_FTlwFstack−v8（6202）。
- pass：FTlwFstack mean F1 ≥ FTavg4Fstack+0.01；Δ CI 下界>0；FTlwFstack precision/recall ≥ FTavg4Fstack−0.02；种子胜≥2/3；FTavg4Fstack mean∈[0.6541,0.6741]（P2.58 复现 0.6641±0.01）。
- pass=TRUE→v16（学习层加权+focal K20+堆叠 DP）刷分成功·读出表征精细化；pass=FALSE→诚实阴性 S29，focal γ2 K20+堆叠（0.6641）保持新绝对峰值（若层加权不优于 avg4，说明四层信息量均衡或微调已适应，简单平均已足）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝；训练 val 早停曲线+学习层权重落盘。
- 远端 `results/P2_62_layerweight_stack/` → 本地 `补证_P2_20261125/results/P2_62_layerweight_stack/`；29874 GPU；~40-70min（层加权读出训练 3 种子+复用 FT20F ckpt 推理+w_base 校准 DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_62_report.py`（ARMS FTlwFstack/FTavg4Fstack、delta_FTlwFstack_FTavg4Fstack/delta_FTlwFstack_v8、CI_SEEDS 6201/6202、w_base per-arm 校准 freeze、池签名、ckpt sha、stacking-aware 预测一致性、六闸重算）。