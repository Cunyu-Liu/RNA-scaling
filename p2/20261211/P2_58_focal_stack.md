# P2.58 预注册：focal 硬负例读出 × K20 × 堆叠先验（刷分杠杆⑰·读出×决策×供给 triple 交互，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：决策层热力学/解码目标/供给交互/校准四方向均饱和（P2.51–P2.57），v15=0.6588 峰值。选择 gap（oracle 0.93 vs 0.66）源于**读出打分判别力**。P2.45 focal 硬负例读出（γ2,α0.5,K20）是唯一带正方向信号的读出杠杆（precision 0.626→0.641，3/3 种子方向，绝对 0.6522>v14，但 CI 跨零未显著）。P2.56 确证堆叠先验助 K20（+0.70pp）。本卡检验**读出×决策×供给 triple 交互**：focal 读出（拒假增强）+ K20 大池（高召回）+ GC 堆叠（决策拒假）三者叠加是否超越 v15。复用 P2.45 FT20F ckpt（无重训）。

## 1. 机制假设
- H_focal_stack：focal 硬负例训练提升读出判别（precision↑，P2.45 方向信号）→缓解 K20 大池假候选稀释（P2.56 瓶颈）→K20 高召回（0.918）可用→叠加 GC 堆叠决策拒假→升 F1 beyond v15。
- 回扣：读出适应（P2.43）+ 硬负例判别（P2.45）+ 堆叠先验（P2.50）+ 供给召回（P2.44/56）是测评发现的因果链各环节；本卡是其**triple 交互**——更优读出是否解锁大池供给×堆叠决策。直接回扣"选择 gap 在读出判别力"的诊断（P2.56/57）。

## 2. 冻结设计
- **FTv15**＝v15 复现：P2.43 FT ckpt（K10 训练）+ K10 池 + GC 堆叠（w_base K10 val 校准）+ v14 温度/阈值。
- **FT20Fstack**＝P2.45 FT20F ckpt（focal K20 训练，γ2,α0.5，sha 校验）+ K20 池（p36.make_pools_k k=20）+ GC 堆叠（w_base∈{0,0.25,0.5,1,2} K20 val 校准）+ P2.45 FT20F 温度/阈值 per-seed。
- 2 臂 ×3 种子 {2701,2702,2703}；选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。
- 两臂各用自身池/损失训练的 ckpt 与校准（公平）；差异是读出损失（focal vs BCE）+池大小（K20 vs K10）。

## 3. 主端点与 pass（六条）
- Δ_FT20Fstack−FTv15 逐序列配对 CI（2000 draws，种子 5801）；次要 Δ_FT20Fstack−v8（5802）。
- pass：FT20Fstack mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FT20Fstack precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现）。
- pass=TRUE→v16（focal+K20+堆叠 DP）刷分成功·读出×决策×供给 triple 交互；pass=FALSE→诚实阴性 S25，v15 保持。
- 另报描述性对照：FT20Fstack vs P2.56 FT20stack（BCE K20+堆叠 0.6411）——focal 读出对 K20+堆叠的增益（隔离 focal，非 pass 闸）；及 vs P2.45 FT20F（focal K20 标准 0.6522）——堆叠对 focal K20 的增益。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验（P2.43 FT + P2.45 FT20F）；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_58_focal_stack/` → 本地 `补证_P2_20261125/results/P2_58_focal_stack/`；29874 GPU；~10-20min（复用 ckpt 推理+K20 池生成+w_base 校准 DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_58_report.py`（ARMS FT20Fstack/FTv15、delta_FT20Fstack_FTv15/delta_FT20Fstack_v8、CI_SEEDS 5801/5802、w_base per-arm 校准 freeze、池签名 K10/K20、ckpt sha、stacking-aware 预测一致性、六闸重算）。