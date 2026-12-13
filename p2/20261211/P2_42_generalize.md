# P2.42 预注册：v15 求解器跨模型/跨数据集泛化（Nat Commun 必需，待授权重 GPU）

状态：**设计冻结（2026-12-13），待授权部署**。授权依据：用户"模糊不泛化结论不能发 Nat Commun"。
缘起：v15（pool-aware+top-4 适应+GC 缩放序列依赖堆叠 DP，0.6588）当前限单家族（RNA-Sc-650M_s17）单协议（bpRNA test150）。Nat Commun 要求机制泛化证据。本卡设计跨模型/跨数据集/因果干预三层泛化检验。

## 1. 泛化假设
- H_gen：v15 的因果杠杆（分布匹配 + 读出适应 + 决策结构先验）非 650M_s17/bpRNA 特异，应跨模型/跨数据集稳健。
- 回扣 supply×readout×decision-structure：三级机制若泛化，则方法学贡献成立（非协议内巧合）。

## 2. 三层泛化设计
### 层 A：跨外部模型（表征泛化）
- 在 RiNALMo（micro/mega/giga）+ NucleicBERT 表征上跑 v10/v14/v15 求解器（pool-aware 头 + top-4 适应 + 堆叠 DP）。
- 对照：各模型冻结 baseline（v7/v8）。检验 v15 增益（分布匹配/适应/堆叠）是否跨模型一致。
- 需：外部模型 bpRNA hidden cache（前向推理）+ 各模型层数适配（top-4 相对深度）。重 GPU（多模型前向）。
- 依赖 rna-ft-eval 泳道 RiNALMo/NucleicBERT 基础设施（需协调，避免冲突）。

### 层 B：跨数据集（协议泛化）
- bpRNA test150 + ArchiveII + RNAStralign（独立测试集）。
- v15 在 bpRNA 训练/校准，ArchiveII/RNAStralign 零样本测试（held-out 数据集）。
- 检验 pair-F1 增益跨数据集稳健（非 bpRNA 过拟合）。

### 层 C：因果干预泛化
- P2.9 擦除 / P1 去 rRNA 干预跨模型重复，检验读出层机制（Q5）跨模型一致。
- 已有 P2.9/P1 单模型证据，扩展到外部模型。

## 3. 主端点与 pass
- 层 A：v15 vs baseline 增益跨 ≥3 外部模型方向一致（≥2/3 模型 ΔCI 下界>0）。
- 层 B：v15 跨 ≥2 独立数据集 pair-F1 > baseline（ΔCI 下界>0）。
- 层 C：读出层机制跨模型定性一致。
- 综合 pass：三层均稳健→方法学贡献泛化成立（Nat Commun 级）；任一不稳健→诚实登记局限。

## 4. fail-closed / 产物 / 边界 / 算力
- 预注册冻结 + 多种子 + 配对 CI + 独立校验 + freeze 后 test 一次。
- 重 GPU（多模型前向 + 多数据集），需授权 + 协调 rna-ft-eval 泳道。
- 远端 results/P2_42_generalize/ → 本地 + 29375 同步。
- 边界：外部模型表征质量各异（需报告）；跨数据集分布漂移（需报告）；非通用结构预测 SOTA 主张。

## 5. 执行前置
- 确认外部模型权重可用（RiNALMo micro/mega/giga、NucleicBERT）+ bpRNA hidden cache 生成。
- 协调 rna-ft-eval 泳道 GPU（避免与 modification 任务冲突）。
- 用户授权重 GPU 多模型实验。