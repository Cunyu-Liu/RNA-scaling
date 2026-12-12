# P2.43 预注册：顶层部分微调 + 配对头（刷分杠杆②，高杠杆，v14 候选）

状态：**已冻结（2026-12-13）**。授权依据：用户"不断刷高求解器分数（SOTA 非目标），重点实现"。
缘起：P2.41 确证打分器架构调整（交互特征/宽度）无增益，**冻结表征限制是瓶颈**（pair-probe net AUC 仅 +0.018，端点特征饱和）。本卡微调编码器**顶层**（Q5 深层配对知识所在）适应配对任务，预期升分。复用 p2_25/26/28/31/v9 池/校准/DP/freeze。

## 1. 机制假设
- Q5：配对知识主要在深层（末层≈avg4，P2.34）；冻结 avg4 端点特征判别有限（net AUC +0.018）。
- 假设 H_ft：微调顶层（L24-27）使表征适应配对判别（而非 MLM），提升候选池内判别→升 pair-F1。底层冻结保留通用语法/组成知识，顶层适应配对——"读出层任务适应"。
- 回扣 supply×readout：供给（预训练知识）固定，读出端不仅需 solver（P2.32 分布匹配），还需**读出层任务适应**——第三道门的进一步擦除。

## 2. 冻结设计
- 编码器 RNA-Sc-650M_s17（28层 d1408 ALiBi）；**冻结 L0-23，微调 L24-27（top4）+ JointMLP 配对头**。表征＝微调后 top4 层均值（avg4_top）。
- 数据 bpRNA seed17 900/100/test150；候选池＝冻结 v7 老师在**冻结 avg4**上的 top-10（固定池，隔离表征适应效应；池不随微调变）。
- 2 臂 ×3 种子 {2701,2702,2703}：
  - **PW**＝v10 冻结 JointMLP 点级 pool-BCE（v9.train_arm，精确复现 v10，对照）。
  - **FT**＝顶层微调：每序列前向全 28 层（底层 no_grad 冻结，top4 可训），avg4_top 端点特征→JointMLP(2d+9→512→128→1)→pool-BCE（真配对+池负例），反传仅 top4+头。AdamW lr1e-4（微调皮小）/wd0.01，头 lr1e-3；60ep/patience6，val pool-BCE loss 早停。
- 校准：扩展网格 validation-only（FT 用微调后表征重算 val/test raw 分数）；非交叉 DP（j−i≥4）。
- freeze 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FT−PW 逐序列配对 CI（2000 draws，种子 4301）；Δ_FT−v8（4302）。
- pass：FT mean F1 ≥ PW+0.01；Δ_FT−PW CI 下界>0；FT precision/recall ≥ PW−0.02；种子胜≥2/3；PW mean∈[0.6017,0.6217]。
- pass=TRUE→v14 顶层适应求解器（fail-closed finalize PPT11/sec45；叙事更新为"读出层任务适应"）；pass=FALSE→顶层适应无稳健增益，诚实阴性 S10，v10 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线（含顶层微调前向/反传）+重跑拒绝。
- 远端 `results/P2_43_top_finetune/` → 本地 `补证_P2_20261125/results/P2_43_top_finetune/`；29874 GPU。
- **算力**：top4 微调 ~5-7GB（冻结底层 no_grad，optimizer 仅 top4+头），free≥10GB 门控；每序列全 28 层前向 ×900×epochs，~2-3h/3种子。batch=1 序列防 OOM，expandable_segments。
- **边界**：微调改"纯冻结读出"叙事为"读出层任务适应"（仍非全量微调，底层通用知识冻结）；限 bpRNA test150 协议；900 训练序列小，val 早停防过拟合，test150 留出验泛化；非通用结构预测 SOTA。
- **泛化 caveat**：小数据微调有过拟合风险，test150 held-out 检验；若升分但 test 不泛化则诚实报告。