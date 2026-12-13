# P2.57 预注册：堆叠 DP 联合校准（刷分杠杆⑯·决策校准适应，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：v15（0.6588）为决策层热力学/解码目标/供给交互三方向饱和后的稳健峰值（P2.51–P2.56 全阴/中性）。v15 复用 v14 的温度/长度阈值/距离偏移（为**标准 Nussinov** 校准）+ 仅 w_base 为堆叠 DP 校准。**决策层已变（加堆叠先验），但基础校准未随之适应**——堆叠 bonus 改变分数分布与最优 precision/recall 工作点。本卡检验：为堆叠 DP **联合重校准** (temperature, length_thresholds, distance_offsets, w_base) 是否找到更优工作点→升 F1 beyond v15。

## 1. 机制假设
- H_jointcal：v14 温度/阈值为标准 DP 校准；堆叠先验偏好螺旋、改变有效分数尺度与假阳性结构→最优温度/阈值随之移动。联合坐标上升重校准（以堆叠 DP 的 val F1 为目标）→更优 precision/recall 平衡→升 F1 跨越 +1pp 边际。
- 回扣：决策层结构先验（v15）是测评发现的范式突破；本卡是其**校准适应**（决策层变了，校准应随之），属读出→决策链的精细化，非新机制。

## 2. 冻结设计
- 复用 P2.43 三个 v14 ckpt（top-4，sha 校验）；K10 固定老师池。
- **FTv15**＝v15 复现（v14 温度/阈值固定 + w_base∈{0,0.25,0.5,1,2} val 校准）。
- **FTjoint**＝联合坐标上升：从 v14 params + w_base=0 起，依次优化 w_base（5 网格）→temperature（8 网格 TEMPERATURES_V2）→length_thresholds（3 bin×7 THRESHOLDS，bin 计数≥20 才调）→distance_offsets（3 bin×7，bin 对数≥200 才调），2 pass；每步以堆叠 DP val (f1,precision) 严格大于才更新。
- 2 臂 ×3 种子 {2701,2702,2703}；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FTjoint−FTv15 逐序列配对 CI（2000 draws，种子 5701）；次要 Δ_FTjoint−v8（5702）。
- pass：FTjoint mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FTjoint precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现）。
- pass=TRUE→v16（联合校准堆叠 DP）刷分成功·决策校准适应；pass=FALSE→诚实阴性 S24，v15 保持（若联合校准不优于固定 v14 校准+w_base，说明 v14 校准对堆叠 DP 已近最优，或 val 过拟合未转移）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_57_joint_calib/` → 本地 `补证_P2_20261125/results/P2_57_joint_calib/`；29874 GPU；~25-35min（复用 ckpt 推理+联合坐标上升 val 堆叠 DP+test）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_57_report.py`（ARMS FTjoint/FTv15、delta_FTjoint_FTv15/delta_FTjoint_v8、CI_SEEDS 5701/5702、联合校准 params/w_base freeze、池签名、ckpt sha、stacking-aware 预测一致性、六闸重算）。