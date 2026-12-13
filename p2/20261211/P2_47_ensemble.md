# P2.47 预注册：v14 多种子读出集成推理（刷分杠杆⑥，v15 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数"。
缘起：增量杠杆（交互/供给/focal/深度）系统测绘后，v14（top-4 适应）为稳健峰值 0.6413。决策层 oracle gap 仍在。本卡试**集成推理**（ variance-reduction）：平均 P2.43 三个 v14 微调模型的原始配对分数后再校准+DP，检验集成是否降低种子方差、提升 pair-F1。复用已训 ckpt（无需重训，纯推理+校准），高效。

## 1. 机制假设
- H_ens：v14 三种子（2701/2702/2703）微调读出各有方差（per-seed F1 0.657/0.631/0.635，SD 0.0139）。平均三者原始分数（logit 级）→降低决策方差→更稳的配对判别→升 pair-F1 beyond 单种子均值。
- 回扣 supply×readout：读出适应（v14）+ 集成方差缩减（读出端推理优化），不改供给/表征/训练目标。

## 2. 冻结设计
- 加载 P2.43 三个 finetune_FT_seed{2701,2702,2703}.pt（top-4 L24-27 + JointMLP 头，sha 校验）。
- 对 val/test 每序列：三模型各算 raw 分数矩阵（p43.arm_scores_ft），**逐元素平均**得 ensemble raw。
- 候选池 K=10（v7 老师在冻结 avg4 top-10，与 v14 同池签名）。
- 校准：ensemble val raw + bonus → 扩展网格 validation-only 校准（温度+长度/距离阈值），freeze 后 test 一次。
- 对照：v14 单种子均值（P2.43 登记 0.6413，per-seq seedmean）。
- 非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass
- Δ_ens−v14seedmean 逐序列配对 CI（2000 draws，种子 4701）；次要 Δ_ens−v8（4702）。
- pass：ens mean F1 ≥ v14seedmean+0.01；Δ CI 下界>0；ens precision/recall ≥ v14−0.02；ens F1 ≥ v14 最佳单种子（0.6572）−0.005（集成不应显著劣于最佳成员）；v14seedmean∈[0.6313,0.6513] 复现。
- pass=TRUE→v15（集成读出）刷分成功；pass=FALSE→集成无稳健增益，诚实阴性 S14，v14 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder sha + ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_47_ensemble/` → 本地 `补证_P2_20261125/results/P2_47_ensemble/`；29874 GPU；~10-20min（纯推理，3 模型×1150 序列前向）。
- 限冻结 650M_s17 + bpRNA test150；集成是推理优化（非新训练），test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_47_report.py`（ens vs v14seedmean、delta_ens_v14/delta_ens_v8、CI_SEEDS 4701/4702、ckpt sha、池签名、校准 freeze）。