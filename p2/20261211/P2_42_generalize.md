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
## 6. 部署就绪补充（2026-12-14，基础设施建成+冒烟通过，重 GPU 仍待授权）
### 6.1 每模型冻结老师（消除 v7 池老师混杂）
- 关键发现：`v9.train_teacher(hidden_tr, recs_tr, d, device, seed, tag)` 为 **cache-generic** v7-recipe 老师（hard-neg BCE，固定 6 epoch，无 val 访问），不依赖 RNA-Sc。故每外部模型在**其自身 avg4 cache** 上独立训老师 → 生成候选池，彻底消除"v7 池老师训于 RNA-Sc avg4"的跨模型混杂。基线臂 = 该模型冻结老师 pointwise（v7 等价）。
### 6.2 通用 runner（p2_42_run_solver.py，已建成）
- 三臂（每模型×3 种子{2701,2702,2703}，val 校准，freeze 后 test 一次）：
  - **v10_frozen**：pool-aware pointwise 头（冻结外部 avg4，K10）；
  - **v14_ft**：外部编码器 top-4 相对深度微调 + JointMLP 头（复用 p43.train_ft，`p43.TOP_LAYERS` 按模型 override 为 [L-4..L-1]，适配器 enc.blocks 接口一致）；
  - **v15_ft_stack**：v14 FT 打分 + GC 缩放序列依赖堆叠 DP（p58.calibrate_w/evaluate_gc，w_base val 校准）。
- 抽取（p2_42_extract_external.py）→ P2.28 兼容 cache（top4 相对深度，pre-final-LN block 输出，[CLS]/[SEP] 剥离）→ v9.load_p28_hidden fail-closed 读回校验。
### 6.3 冒烟证据（CPU，非真实指标）
- 抽取：RiNALMo-micro top4[8-11] dim480 `CACHE_OK`（读回全过）；NucleicBERT 32 层 top4[28-31] dim1024 finite、blocks 可微调。
- runner --smoke（合成 cache+合成编码器）：baseline/v10/v14/v15 四臂端到端跑通，FT 找到合法 checkpoint（池非退化），summary 写出。F1=0 为随机合成特征无信号所致（预期，仅验证接线）。
### 6.4 部署仍待
- 重 GPU 多模型前向（mega/giga 2.6GB）+ top-4 微调 + 协调 rna-ft-eval 泳道（现有 efg_s2/rra_scheduler 在跑），需用户授权。
- 层 B（ArchiveII/RNAStralign 零样本）/层 C（P2.9/P1 因果干预跨模型）按 §2 设计，待层 A 授权后接续。

## 7. 层C 因果干预跨模型设计（2026-12-14，准备文档闭环，待授权）
### 7.1 基础（P2.9/P1 单模型证据）
- P2.9 INLP 线性擦除（prereg/P2_9.md）：rel 深度{0.3,0.5,0.7,0.9}迭代投影掉家族/结构可线性读出方向 vs 等秩随机方向对照，度量 ΔMLM masked-token loss。**RNA-Sc 上弱/阴性**：擦除不完全（AUC0.64）、ΔMLM 仅+0.003 → 降级 E1"擦除不完全、因果弱"，弱佐证 Q5。
- P1 去 rRNA：650M 回浅消失，最佳层 L27/rel1.00，de-rRNA F1 0.4585 全档最高。
### 7.2 跨模型设计
- 在外部模型（RiNALMo micro/mega/giga、NucleicBERT）表征上重复 INLP 擦除（用 p2_42_external_adapter 取逐层 hidden，rel 深度按各模型 L 换算），随机方向对照在位，度量 ΔMLM（各模型原生 MLM 头）+ 探针可读深度并置。
- 检验"可读早于因果可用"/读出墙机制（Q5）是否跨模型定性一致。
### 7.3 边界与优先级
- **诚实 caveat**：P2.9 在 RNA-Sc 即弱（擦除不完全），层C 为探索性/定性互证，非强 pass 闸；若跨模型擦除仍不完全→诚实登记"线性擦除因果判决受限"，不夸大。
- 实现需 INLP 投影 + 各模型 MLM loss（适配器已就绪）；重 GPU，待授权 + 协调泳道。层A/B 为强泛化主检验，层C 优先级低于 A/B。
### 7.4 三层准备状态
- 层A：抽取+runner+每模型老师+部署驱动 run_p2_42.sh（建成，冒烟过）。
- 层B：ArchiveII 2466 + testsetB 428 两独立数据集 + 零样本 harness p2_42_layerb_zeroshot.py（建成）。
- 层C：设计冻结（本节），实现待授权。回归校验 p2_42_regression_rnasc.py 运行中（验证 runner 忠实）。
