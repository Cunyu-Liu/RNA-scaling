# P2.55 预注册：MEA 期望精度解码（刷分杠杆⑭·范式转变，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：热力学堆叠先验方向已饱和（P2.51 手工表阴 / P2.52 学习权重中性 / P2.53 低维校准中性 / P2.54 真实 Turner 中性），v15（0.6588）为该方向稳健峰值。瓶颈分析：test 池召回上界 0.846，求解器 recall 0.720、precision 0.641（36% 假阳性是主缺口）。当前 DP 为 Viterbi 式（最大化校准分数联合和），**并非直接优化 F1**。本卡转向 **MEA（Maximum Expected Accuracy）解码**：最大化期望逐位精度（配对正确 + 未配对正确），直接对齐评估指标 F1，是决策层的范式转变（非热力学调参）。

## 1. 机制假设
- H_mea：头经 pool-BCE 训练（`binary_cross_entropy_with_logits`），sigmoid(raw_logit) 即模型估计的配对概率 p_ij。MEA 权重 w_ij = γ·p_ij − (1−q_i) − (1−q_j)（q_i=Σ_j p_ij 为位置 i 配对边际概率），等价于最大化期望精度（推导：MEA(S)=const+Σ_{(i,j)∈S}[γ·p_ij−(1−q_i)−(1−q_j)]）。惩罚"可能未配对位置被配对"→抑制假阳性→升 precision/F1 beyond v15。
- 回扣：决策层 oracle gap 在主缺口 precision（36% 假阳性）；Viterbi 最大化联合似然≠最大化 F1。MEA 直接优化期望精度，是"读出概率→决策目标对齐"的范式升华，与热力学先验（v15）正交可叠加。

## 2. 冻结设计
- 复用 P2.43 三个 v14 ckpt（top-4，sha 校验）；K10 固定老师池。
- **MEA 解码**：p_ij=sigmoid(raw_ij)（pool 内，native BCE 概率，T_prob=1）；q_i=Σ_{j:(i,j)∈pool} p_ij（双向累加）；w_ij=γ·p_ij−(1−q_i)−(1−q_j)（pool 内，其余 −1e9）；stacking_nussinov(w, gc_stack_bonus(w_base))（GC 缩放堆叠先验与 v15 同，w_base val 校准）。**MEA 不经 v14 decision_matrix 温度/阈值校准**（各臂为自身解码目标校准）。
- 2 臂 ×3 种子 {2701,2702,2703}：**FTv15**＝v15 复现（Viterbi decision_matrix+GC 堆叠，w_base val 校准）vs **FTmea**（MEA+GC 堆叠，γ∈{0.5,1,2,4,8}×w_base∈{0,0.25,0.5,1,2} 共 25 组合 val 联合校准）。
- 选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FTmea−FTv15 逐序列配对 CI（2000 draws，种子 5501）；次要 Δ_FTmea−v8（5502）。
- pass：FTmea mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FTmea precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现）。
- pass=TRUE→v16（MEA 期望精度解码 DP）刷分成功·决策目标对齐范式升华；pass=FALSE→诚实阴性 S22，v15 保持（若 MEA 不优于 Viterbi，说明校准分数联合和已是 F1 的良好代理）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_55_mea_decode/` → 本地 `补证_P2_20261125/results/P2_55_mea_decode/`；29874 GPU；~15-30min（复用 ckpt 推理+25 组合 val MEA DP+test DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_55_report.py`（ARMS FTmea/FTv15、delta_FTmea_FTv15/delta_FTmea_v8、CI_SEEDS 5501/5502、(γ,w_base)/w_base 校准 freeze、val 曲线选择一致性、池签名、ckpt sha、MEA 预测一致性、六闸重算）。