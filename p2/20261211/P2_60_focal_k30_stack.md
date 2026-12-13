# P2.60 预注册：focal K30 读出 × 堆叠（硬负例剂量响应，刷分杠杆⑲·读出判别强化，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：P2.58 focal K20+堆叠=0.6641 新绝对最高（focal 隔离效应 +2.30pp CI 下界>0 显著）；P2.59 同池隔离确证 **focal 增益 K20 特异**（K10 硬负例不足反而有害）。机制＝focal 硬负例判别需要足够多硬负例。本卡沿**硬负例剂量响应**继续：K30 池（更多硬负例 + 更高召回）+ focal 读出 + GC 堆叠，检验是否超越 focal K20（0.6641）。复用 P2.45 FT20F ckpt 作 K20 基线（无重训），仅训练 focal K30。

## 1. 机制假设
- H_k30focal：K30 池提供更多硬负例（focal 判别训练信号更足）+ 更高召回上界（~0.95 vs K20 0.918）；focal 读出拒假缓解 K30 假候选稀释→recall↑ 且 precision 保持→升 F1 beyond focal K20（0.6641）。
- 回扣：focal 硬负例判别（P2.58 确证）×供给召回（K30）×堆叠决策（v15）；本卡是硬负例剂量响应的延伸（K10 有害→K20 显著→K30 ?），直接回扣"focal 增益依赖硬负例数量"的边界诊断（P2.59）。

## 2. 冻结设计
- **FT20Fstack**＝focal K20 复现（P2.45 FT20F ckpt γ2,α0.5 + K20 池 + GC 堆叠，w_base∈{0,0.25,0.5,1,2} K20 val 校准 + P2.45 FT20F 温度/阈值）＝P2.58 复现。
- **FT30Fstack**＝focal K30 读出（train_ft_focal γ2,α0.5，top-4 微调，K30 池 p36.make_pools_k k=30 训练，val 早停 patience6/max60，reset_top 到 base）+ K30 池 + GC 堆叠（同 w_base 网格 K30 val 校准）+ 扩展网格 validation-only 温度/阈值校准（p31.calibrate_grid）。
- 2 臂 ×3 种子 {2701,2702,2703}；选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。
- 两臂同 focal γ2、同堆叠、同校准协议；唯一差异是池大小 K30 vs K20（及对应 ckpt/校准）。

## 3. 主端点与 pass（六条）
- Δ_FT30Fstack−FT20Fstack 逐序列配对 CI（2000 draws，种子 6001）；次要 Δ_FT30Fstack−v8（6002）。
- pass：FT30Fstack mean F1 ≥ FT20Fstack+0.01；Δ CI 下界>0；FT30Fstack precision/recall ≥ FT20Fstack−0.02；种子胜≥2/3；FT20Fstack mean∈[0.6541,0.6741]（P2.58 复现 0.6641±0.01）。
- pass=TRUE→v16（focal K30+堆叠 DP）刷分成功·硬负例剂量响应延伸；pass=FALSE→诚实阴性 S27，focal K20+堆叠（0.6641）保持新绝对峰值（若 K30 不优于 K20，说明 K20 为 focal 硬负例最优剂量，K30 假候选稀释超过召回增益）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝；训练 val 早停曲线落盘。
- 远端 `results/P2_60_focal_k30_stack/` → 本地 `补证_P2_20261125/results/P2_60_focal_k30_stack/`；29874 GPU；~40-70min（focal K30 训练 3 种子+K30 池生成+复用 FT20F ckpt 推理+w_base 校准 DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_60_report.py`（ARMS FT30Fstack/FT20Fstack、delta_FT30Fstack_FT20Fstack/delta_FT30Fstack_v8、CI_SEEDS 6001/6002、w_base per-arm 校准 freeze、池签名 K20/K30、ckpt sha、stacking-aware 预测一致性、六闸重算）。