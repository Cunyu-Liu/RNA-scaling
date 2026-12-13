# P2.45 预注册：硬负例感知读出训练（focal loss + K20 池，刷分杠杆④，v15 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数"。
缘起：P2.44 干净阴性确证——K20 池召回 0.918（>K10 0.846）但 FT20(plain pool-BCE) F1 0.6341 < FT10(v14)0.6457，Δ−0.0116 CI[−0.0220,−0.0008]。**供给（池召回）在读出适应后非绑定约束；决策层拒干扰不足**才是剩余 oracle gap（candidate-oracle K20 0.964 vs v14 0.641）所在。K20 引入的高分假配对（hard negatives）未被读出拒绝，反伤精度。

## 1. 机制假设
- H_focal：在 K20 高召回池上，用 **focal loss**（γ=2，硬例聚焦）替代 plain pool-BCE 训读出头，使学习聚焦于决策边界上的硬负例（高分假配对）与硬正例→提升干扰拒绝判别→把 K20 召回优势转化为 pair-F1 增益，超越 v14。
- 回扣 supply×readout：P2.25（供给召回）× P2.43（读出适应）× P2.44（暴露读出拒干扰短板）→ P2.45 针对性补强读出判别（真正联合优化）。升华：分布匹配（v10）→层适应（v14）→**硬例判别（v15）**，决策层是绑定约束的逐级逼近。

## 2. 冻结设计
- 同 P2.43/P2.44：encoder L0-23 冻结，微调 L24-27+JointMLP 头；avg4_top 表征；AdamW 顶层 lr1e-4/头 lr1e-3；60ep/patience6 val 早停；扩展网格 validation-only 校准；非交叉 DP。
- **候选池 K=20**（v7 老师在冻结 avg4 上 top-20，p36.make_pools_k k=20；固定池，与 P2.44 FT20 同池签名）。
- 2 臂 ×3 种子 {2701,2702,2703}：
  - **FT10**＝v14 复现（top-4 微调 + K10 池 + plain pool-BCE，精确复现 P2.43/P2.44 FT10）。
  - **FT20F**＝top-4 微调 + K20 池 + **focal loss**（γ=2，α=0.5；FL=−(1−p_t)^γ·log(p_t)，p_t=sigmoid(z) if true else 1−sigmoid(z)）。
- focal 仅改训练损失；校准/DP/评估与 plain 完全一致（隔离损失函数效应）。
- freeze 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FT20F−FT10 逐序列配对 CI（2000 draws，种子 4501）；次要 Δ_FT20F−v8（4502）。
- 跨 run 参考：FT20F vs P2.44 FT20(plain K20) 逐序列配对（同 test150/同种子，描述性 focal 效应）。
- pass：FT20F mean F1 ≥ FT10+0.01；Δ_FT20F−FT10 CI 下界>0；FT20F precision/recall ≥ FT10−0.02；种子胜≥2/3；FT10 mean∈[0.6313,0.6513]（v14 复现 ±0.01）。
- pass=TRUE→v15（硬例判别读出）刷分成功（fail-closed finalize PPT11/sec45）；pass=FALSE→focal 无稳健额外增益，诚实阴性 S12，v14 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_45_focal_k20/` → 本地 `补证_P2_20261125/results/P2_45_focal_k20/`；29874 GPU free≥10GB；~2-3h。
- 限冻结 650M_s17 + bpRNA test150 协议；900 序列小数据过拟合 caveat（val 早停，focal 硬例聚焦需防过拟合）；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_45_report.py`（仿 p2_44，ARMS FT20F/FT10、delta_FT20F_FT10/delta_FT20F_v8、CI_SEEDS 4501/4502、objective FT20F=top_finetune_focal_k20 / FT10=top_finetune_pool_bce、V14_MEAN 0.6413±0.01）。