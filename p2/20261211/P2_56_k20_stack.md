# P2.56 预注册：K20 大池 × v15 堆叠先验交互（刷分杠杆⑮·供给×决策交互，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：热力学堆叠方向饱和（P2.51–P2.54）+ MEA 解码阴性（P2.55），v15=0.6588 峰值。candidate-oracle K10 0.93 / K20 0.964 vs 实际 0.66——选择 gap 仍在。P2.44 K20 大池（召回 0.846→0.918）在 **v14 标准 Nussinov** 下阴性（0.6341，决策层拒不掉多余假候选）。本卡检验**供给×决策交互**：v15 的 GC 缩放堆叠先验增强了决策层拒假能力，是否能**解锁 K20 大池的更高召回**？复用 P2.44 已训 K20 ckpt（无重训），仅推理端加堆叠先验。

## 1. 机制假设
- H_k20stack：K20 池召回上界更高（0.918 vs 0.846，oracle 0.964 vs 0.93），但 v14 标准 DP 拒不掉多余假候选（P2.44 阴性）。v15 堆叠先验偏好螺旋、拒孤立假配对→决策层拒假能力增强→K20 的更高召回可转化为更高 F1→升 F1 beyond v15。
- 回扣：supply（候选池召回）×decision（堆叠先验拒假）是测评发现的两大杠杆；本卡检验其**交互**——更优决策层是否解锁更高召回供给。直接回扣"供给非读出适应后瓶颈"（P2.44）与"堆叠先验范式突破"（P2.50）的因果链。

## 2. 冻结设计
- **FTv15**＝v15 复现：P2.43 FT ckpt（K10 训练）+ K10 池（v9.make_pools）+ GC 缩放堆叠（w_base∈{0,0.25,0.5,1,2} K10 val 校准）+ v14 温度/阈值（P2.43 per-seed）。
- **FT20stack**＝P2.44 FT20 ckpt（K20 训练，sha 校验）+ K20 池（p36.make_pools_k k=20）+ GC 缩放堆叠（同 w_base 网格 K20 val 校准）+ P2.44 FT20 温度/阈值 per-seed。
- 2 臂 ×3 种子 {2701,2702,2703}；选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。
- 两臂各用自身池训练的 ckpt 与校准（公平：各臂为自身供给分布适应）；唯一差异是池大小 K10/K20（及对应 ckpt/校准）。

## 3. 主端点与 pass（六条）
- Δ_FT20stack−FTv15 逐序列配对 CI（2000 draws，种子 5601）；次要 Δ_FT20stack−v8（5602）。
- pass：FT20stack mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FT20stack precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现）。
- pass=TRUE→v16（K20+堆叠 DP）刷分成功·供给×决策交互解锁；pass=FALSE→诚实阴性 S23，v15 保持（若 K20+堆叠仍不优于 K10+堆叠，说明 K10 供给已足，大池假候选即便堆叠先验也难拒）。
- 另报描述性对照：FT20stack vs P2.44 FT20（0.6341，标准 Nussinov）——堆叠先验对 K20 的增益（非 pass 闸）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验（P2.43 FT + P2.44 FT20）；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_56_k20_stack/` → 本地 `补证_P2_20261125/results/P2_56_k20_stack/`；29874 GPU；~10-20min（复用 ckpt 推理+K20 池生成+w_base 校准 DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_56_report.py`（ARMS FT20stack/FTv15、delta_FT20stack_FTv15/delta_FT20stack_v8、CI_SEEDS 5601/5602、w_base per-arm 校准 freeze、池签名 K10/K20、ckpt sha、stacking-aware 预测一致性、六闸重算）。