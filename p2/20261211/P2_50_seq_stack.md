# P2.50 预注册：序列依赖堆叠先验（简化最近邻，刷分杠杆⑨·范式强化，v15 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数"+"重点实现"。
缘起：P2.49 均匀堆叠先验首个统计显著升分（+0.82pp CI 下界>0，3/3 种子，0.6542 最高），但差 +1pp 实用边际 0.0019。本卡强化为**序列依赖堆叠先验**（简化最近邻）：不同碱基堆叠步稳定性不同（GC 堆叠更稳定），堆叠 bonus 按堆叠四碱基的 GC 含量调制→更物理准确的螺旋稳定先验→更大增益跨越实用边际。

## 1. 机制假设
- H_seqstack：均匀 w_stack 忽略堆叠步序列依赖性；GC 富集堆叠更稳定（最近邻热力学）。按堆叠四碱基 GC 含量调制 bonus→更准确螺旋选择→升 F1 跨越 +1pp 边际。
- 回扣：P2.49 确证堆叠先验有效（显著），本卡强化物理先验精度（序列依赖），范式突破方向深化。

## 2. 冻结设计
- 复用 P2.43 三个 v14 ckpt（top-4，sha 校验）；K10 固定老师池；v14 温度/阈值 per-seed 复用。
- **序列依赖 stacking-aware Nussinov**：stack_bonus[i,j] = w_base × stability(ids[i],ids[j],ids[i+1],ids[j-1])，stability = 1 + 0.5×(GC_count/4)（GC 富集堆叠 bonus 更高）；配对 (i,j) 且内层配对 (i+1,j-1) 时加 stack_bonus[i,j]。
- 2 臂 ×3 种子 {2701,2702,2703}：**FT**＝v14 复现（标准 Nussinov）vs **FTseq**（序列依赖 stacking，w_base 验证集校准）。
- w_base 网格 {0,0.25,0.5,1.0,2.0} validation-only 校准；freeze 后 test 一次。
- 非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FTseq−FT 逐序列配对 CI（2000 draws，种子 5001）；次要 Δ_FTseq−v8（5002）。
- pass：FTseq mean F1 ≥ FT+0.01；Δ CI 下界>0；FTseq precision/recall ≥ FT−0.02；种子胜≥2/3；FT mean∈[0.6313,0.6513]（v14 复现）。
- pass=TRUE→v15（序列依赖堆叠 DP）刷分成功·范式突破跨越边际；pass=FALSE→序列依赖强化无稳健额外增益，诚实阴性 S17，v14 保持（P2.49 均匀堆叠仍为显著方向）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_50_seq_stack/` → 本地 `补证_P2_20261125/results/P2_50_seq_stack/`；29874 GPU；~10-20min（复用 ckpt 推理+序列依赖 stacking DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_50_report.py`（ARMS FTseq/FT、delta_FTseq_FT/delta_FTseq_v8、CI_SEEDS 5001/5002、w_base 校准 freeze、池签名、ckpt sha、stacking-aware 预测一致性）。