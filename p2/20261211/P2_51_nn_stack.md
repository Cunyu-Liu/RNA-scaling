# P2.51 预注册：完整最近邻堆叠能量表（刷分杠杆⑩·范式深化，v16 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数"+"重点实现"。
缘起：P2.50 序列依赖堆叠（GC 含量缩放）v15 范式突破成功（0.6588 六闸全过）。本卡深化为**完整最近邻堆叠能量表**：不同二核苷酸步堆叠稳定性不同（Turner 热力学序），用 16 步相对稳定性权重表替代 GC 含量粗缩放→更物理准确→进一步升分。

## 1. 机制假设
- H_nn：GC 含量缩放（P2.50）忽略堆叠步特异性（如 CG/GC vs GC/CG 稳定性不同）；完整最近邻权重表（16 二核苷酸步相对稳定性）→更准确螺旋稳定先验→升 F1 beyond v15。
- 回扣：P2.50 确证序列依赖堆叠有效（v15），本卡深化物理先验精度（完整最近邻），范式突破方向深化。

## 2. 冻结设计
- 复用 P2.43 三个 v14 ckpt（top-4，sha 校验）；K10 固定老师池；v14 温度/阈值 per-seed 复用。
- **最近邻 stacking-aware Nussinov**：stack_bonus[i,j] = w_base × nn_weight[step]，step=(ids[i],ids[i+1],ids[j-1],ids[j]) 二核苷酸步；nn_weight 16 步相对稳定性表（GC/CG 富集步更高，源于 Turner 序）；配对 (i,j) 且内层配对 (i+1,j-1) 时加 stack_bonus[i,j]。
- 2 臂 ×3 种子 {2701,2702,2703}：**FTv15**＝P2.50 复现（GC 缩放 stacking）vs **FTnn**（完整最近邻 stacking，w_base 验证集校准）。
- w_base 网格 {0,0.25,0.5,1.0,2.0} validation-only 校准；freeze 后 test 一次。
- 非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FTnn−FTv15 逐序列配对 CI（2000 draws，种子 5101）；次要 Δ_FTnn−v8（5102）。
- pass：FTnn mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FTnn precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现 ±0.01）。
- pass=TRUE→v16（完整最近邻堆叠 DP）刷分成功；pass=FALSE→完整最近邻无稳健额外增益，诚实阴性 S18，v15 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_51_nn_stack/` → 本地 `补证_P2_20261125/results/P2_51_nn_stack/`；29874 GPU；~10-20min（复用 ckpt 推理+最近邻 stacking DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_51_report.py`（ARMS FTnn/FTv15、delta_FTnn_FTv15/delta_FTnn_v8、CI_SEEDS 5101/5102、w_base 校准 freeze、池签名、ckpt sha、stacking-aware 预测一致性）。