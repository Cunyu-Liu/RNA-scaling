# P2.49 预注册：热力学堆叠先验融合 DP（刷分杠杆⑧·范式突破，v15 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数"+"重点实现"。
缘起：七增量杠杆系统测绘确证 v14（pool-aware+base 头+top-4）为冻结+DP 范式内峰值，决策层 oracle gap（0.93–0.96 vs 0.64）需范式突破。本卡引入**热力学堆叠先验**：RNA 二级结构中相邻堆叠配对（(i,j) 与 (i+1,j-1)）形成螺旋、能量稳定；当前 Nussinov DP 仅最大化独立配对分数和，忽略堆叠协同。融合堆叠先验→偏好螺旋、拒绝孤立假配对→升 precision/F1。

## 1. 机制假设
- H_stack：在 v14 微调读出分数上，DP 决策融合堆叠先验（相邻堆叠配对加稳定 bonus）→更准确的螺旋选择→升 pair-F1 beyond v14。
- 回扣 supply×readout：读出适应（v14）+ **决策层物理先验**（堆叠），首次在读出端之外引入结构先验，突破独立配对 DP 范式。

## 2. 冻结设计
- 复用 P2.43 三个 v14 微调 ckpt（top-4，sha 校验）；K10 固定老师池；avg4_top 表征。
- **stacking-aware Nussinov**：choice-2 配对 (i,j) 时，若内层最优解配对 (i+1,j-1)（paired 指示表），加堆叠 bonus w_stack；否则仅 score[i,j]。paired[i,j] 表记录最优解是否配对 (i,j)。
- 2 臂 ×3 种子 {2701,2702,2703}：**FT**＝v14 复现（标准 Nussinov，w_stack=0）vs **FTstack**（stacking-aware，w_stack 验证集校准）。
- w_stack 网格 {0,0.25,0.5,1.0,2.0} validation-only 校准（与温度/阈值联合或单独）；扩展网格温度校准；freeze 后 test 一次。
- 非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FTstack−FT 逐序列配对 CI（2000 draws，种子 4901）；次要 Δ_FTstack−v8（4902）。
- pass：FTstack mean F1 ≥ FT+0.01；Δ CI 下界>0；FTstack precision/recall ≥ FT−0.02；种子胜≥2/3；FT mean∈[0.6313,0.6513]（v14 复现）。
- pass=TRUE→v15（热力学堆叠 DP）刷分成功·范式突破；pass=FALSE→堆叠先验无稳健增益，诚实阴性 S16，v14 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_49_stack_prior/` → 本地 `补证_P2_20261125/results/P2_49_stack_prior/`；29874 GPU；~30-60min（复用 ckpt 推理+stacking DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_49_report.py`（ARMS FTstack/FT、delta_FTstack_FT/delta_FTstack_v8、CI_SEEDS 4901/4902、w_stack 校准 freeze、池签名、ckpt sha）。