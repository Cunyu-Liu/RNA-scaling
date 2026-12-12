# P2.41 预注册：交互特征增强打分器（刷分杠杆①，v13 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"求解器不断刷高分数（SOTA 非目标），重点实现"。
现状：v10=0.6117（JointMLP 端点拼接 2d+9 + pool-aware + 非交叉 DP）；决策层 oracle gap（K10 0.93 vs 0.61）。自洽/K扩容/结构化/listwise/COV 均阴性（平台）。本卡测试**显式端点交互特征**是否提升判别→升分。复用 p2_25/26/28/31/v9 池/校准/DP/freeze。

## 1. 机制假设
- JointMLP 仅拼接 [h_i,h_j]，端点间的乘性/差分交互须隐式学习。显式加入 h_i*h_j（元素乘）与 |h_i−h_j|（元素差）提供配对相容性的直接归纳偏置（互补/相似几何），可能提升候选池内判别→升 pair-F1。
- 回扣 P2.25 决策层瓶颈：更强判别特征擦除部分打分误差。

## 2. 冻结设计
- avg4（P2.28 缓存只读）/seed17 900-100-test150/老师 top-10 池（v7）/扩展网格 validation-only 校准/非交叉 DP（j−i≥4）。
- 种子 {2701,2702,2703}（同 v10，PW 精确复现）。
- 2 臂：
  - **PW**＝v10 JointMLP(2d+9→512→128→1) 点级 pool-BCE（v9.train_arm，精确复现 v10）。
  - **IX**＝InteractionMLP(4d+9→768→256→1, dropout0.1)，特征 [h_i,h_j,h_i*h_j,|h_i−h_j|,dist,onehot_i,onehot_j]，**同 pool-BCE 目标/同配方**（AdamW lr1e-3/wd0.01，60ep/patience6，val pool-BCE loss 早停），同种子初始权重逐位相同、shuffle 配对。
- freeze 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_IX−PW 逐序列配对 CI（2000 draws，种子 4101）；Δ_IX−v8（4102）。
- pass：IX mean F1 ≥ PW+0.01；Δ_IX−PW CI 下界>0；IX precision/recall ≥ PW−0.02；种子胜≥2/3；PW mean∈[0.6017,0.6217]（v10 复现）。
- pass=TRUE→v13 交互增强求解器（fail-closed finalize PPT11/sec45）；pass=FALSE→交互特征无稳健增益，诚实阴性 S9，v10 保持，转下一刷分杠杆（微调 T-P2.43）。

## 4. fail-closed / 产物 / 边界
- cache/split/encoder sha 三方校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_41_interaction_scorer/` → 本地 `补证_P2_20261125/results/P2_41_interaction_scorer/`；29874 轻 GPU ~1–2h。
- 限冻结 650M_s17 avg4 + test150 协议；非通用结构预测 SOTA。
- 刷分路线图：①交互特征（本卡）→②端到端微调（T-P2.43，高杠杆，改叙事）→③大池+负例→④热力学先验→⑤集成。