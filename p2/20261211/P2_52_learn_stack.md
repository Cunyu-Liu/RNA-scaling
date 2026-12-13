# P2.52 预注册：学习式堆叠权重（正则化验证集坐标上升，刷分杠杆⑪，v16 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数"+"重点实现"。
缘起：P2.51 手工最近邻权重表阴性（劣于 GC 缩放 v15）——手工近似未捕捉真实热力学。本卡改为**从数据学习** 16 步堆叠权重：验证集坐标上升优化 + L2 收缩正则化（向 GC 缩放先验收缩，防 100 序列过拟合）→数据驱动捕捉真实堆叠偏好→升 F1 beyond v15。

## 1. 机制假设
- H_learn：手工权重（P2.51）不准；从验证集 F1 学习 16 步权重（正则化收缩向 GC 先验）→数据驱动捕捉真实堆叠稳定性→升 F1 beyond v15。
- 回扣：v15 GC 缩放有效（先验），P2.51 手工表无效（近似不准），本卡数据驱动学习（正则化）是 principled 综合。

## 2. 冻结设计
- 复用 P2.43 三个 v14 ckpt（top-4，sha 校验）；K10 固定老师池；v14 温度/阈值 per-seed 复用。
- **学习式 stacking-aware Nussinov**：stack_bonus[i,j]=w_base×learned_weight[step]；learned_weight 16 步从验证集 F1 坐标上升学习，L2 收缩向 GC 缩放先验（λ 收缩强度）；w_base 网格 {0,0.25,0.5,1,2} 联合校准。
- 学习仅用 validation（100 序列），freeze 后 test150 一次（held-out 防过拟合验证）。
- 2 臂 ×3 种子 {2701,2702,2703}：**FTv15**＝GC 缩放 stacking（v15 复现）vs **FTlearn**（学习式权重）。
- 非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FTlearn−FTv15 逐序列配对 CI（2000 draws，种子 5201）；次要 Δ_FTlearn−v8（5202）。
- pass：FTlearn mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FTlearn precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现）。
- pass=TRUE→v16（学习式堆叠 DP）刷分成功；pass=FALSE→学习式无稳健额外增益（或过拟合），诚实阴性 S19，v15 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 学习权重 + 收缩强度 λ 冻结于 freeze_manifest（可复现）。
- 远端 `results/P2_52_learn_stack/` → 本地 `补证_P2_20261125/results/P2_52_learn_stack/`；29874 GPU；~15-30min（坐标上升学习+推理）。
- 限冻结 650M_s17 + bpRNA test150；100 序列学习过拟合 caveat（L2 收缩 + held-out test 验证）；非通用结构预测 SOTA。
- 独立校验 `p2_52_report.py`（ARMS FTlearn/FTv15、delta_FTlearn_FTv15/delta_FTlearn_v8、CI_SEEDS 5201/5202、学习权重 freeze、池签名、ckpt sha、stacking-aware 预测一致性）。