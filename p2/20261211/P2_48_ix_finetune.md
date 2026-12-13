# P2.48 预注册：交互增强打分器 + 顶层微调（刷分杠杆⑦，v15 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数"。
缘起：P2.41 交互特征（h_i*h_j, |h_i-h_j|）在**冻结**表征上阴性（0.5992<v10）。但 v14 确证**微调顶层**是杠杆。本卡检验：交互特征 + **微调顶层**（而非冻结）是否超越 v14（端点拼接 + 微调）。机制＝微调表征已适应配对，交互项给头更强判别表达。

## 1. 机制假设
- H_ixft：冻结表征上交互项无益（P2.41，表征未适应配对，交互噪声）；微调顶层后表征适应配对，交互项（乘积/差）捕捉位置间非线性关系→更强判别→升 F1 beyond v14。
- 回扣 supply×readout：读出适应（v14）+ 打分器表达力（交互项），读出端联合增强。

## 2. 冻结设计
- encoder L0-23 冻结，微调 L24-27（top-4）+ InteractionJointMLP 头；avg4_top 表征；pool-BCE；AdamW 顶层 lr1e-4/头 lr1e-3；60ep/patience6 val 早停；扩展网格 validation-only 校准；非交叉 DP。
- 头输入 = [h_i, h_j, h_i*h_j, |h_i-h_j|, distance, left_onehot, right_onehot]（4d+9）→512→128→1。
- 候选池 K=10（v7 老师冻结 avg4 top-10，与 v14 同池）。
- 2 臂 ×3 种子 {2701,2702,2703}：**FT**＝v14 复现（base JointMLP 2d+9 + top-4）vs **IXFT**（InteractionJointMLP 4d+9 + top-4）。
- freeze 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_IXFT−FT 逐序列配对 CI（2000 draws，种子 4801）；次要 Δ_IXFT−v8（4802）。
- pass：IXFT mean F1 ≥ FT+0.01；Δ CI 下界>0；IXFT precision/recall ≥ FT−0.02；种子胜≥2/3；FT mean∈[0.6313,0.6513]（v14 复现）。
- pass=TRUE→v15（交互+微调）刷分成功；pass=FALSE→交互项即便微调也无稳健增益，诚实阴性 S15，v14 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_48_ix_finetune/` → 本地 `补证_P2_20261125/results/P2_48_ix_finetune/`；29874 GPU；~2-3h。
- 限冻结 650M_s17 + bpRNA test150；900 序列过拟合 caveat（val 早停）；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_48_report.py`（ARMS IXFT/FT、delta_IXFT_FT/delta_IXFT_v8、CI_SEEDS 4801/4802、objective、V14_MEAN 0.6413±0.01）。