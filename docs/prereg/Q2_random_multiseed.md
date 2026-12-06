# Q2 预注册补强：大模型随机初始化三种子

版本：2026-12-06。目的：把“大随机模型不能替代预训练权重结构”从单种子 E1 stress test 提升为可审计的主文证据候选。

## 判决问题

在同一 recovered split、同一 probe 数据量、同一层选择和同一 probe seed 规则下，650M、1.2B、2.5B 的随机初始化模型，是否有任一规模的 family F1 超过 pretrained 650M 参考模型？

预注册主判据：对每个随机模型报告三训练种子 `{17,29,43}` 的 F1 与样本 SD；只有在看结果前定义的“随机 F1 是否超过 pretrained 650M F1”比较中，才可改变 Q2 结论。一次随机 seed 超过不构成普遍结论；三种子均值和方向必须同时报告。

## 固定协议

- 模型：标准 RNA-Sc 架构族，650M/1.2B/2.5B，随机初始化，不做 MLM 更新。
- 随机种子：17、29、43；每个规模三个独立初始化。
- split：同一 `release22_split_8080_recovered.parquet`，family_validation → family_test。
- 样本：family_validation 顺序前 20,000 条，family_test 顺序前 4,000 条；ACGU、T→U、256 nt。
- 表征：每层非 pad token mean-pool，eval、无输入 mask。
- probe：普通线性头，AdamW lr=1e-3、weight_decay=0.01、8 epochs、batch 256。
- probe seed：每层固定 `layer_seed=17+layer`；随机模型与 pretrained 参考完全相同。
- best-layer：每个模型遍历全部层，用同一 family_test macro-F1 规则取最大值；不得按模型类型更换规则。该规则延续现行 Q1/P2.16 描述性协议，因此结果升级后仍需注明“best-layer on family_test”及其 E2 限制。
- 参考：用同一 runner、同一 recovered split、同一 20k/4k 和同一层规则重跑 pretrained 650M s17；旧 0.4107 仅作核对值，不在结果缺失时回填。

## 统计与结论门

对每个规模报告三种子 F1、均值、样本 SD（ddof=1）、超过 pretrained 650M 参考的种子数和均值差。主判据使用三种子均值的双侧 t(2) 95% CI 与固定参考比较：CI 下界严格高于参考才算“强超过”；点估计高于参考但 CI 跨参考为“不确定”；CI 上界不高于参考为“未超过”。若三种子输出缺失、协议字段不符、或参考模型未用同一 runner，则整项降级为未完成。

- CI 上界不高于参考：支持“在测试范围内，参数量本身没有替代预训练权重结构”。
- 点估计超过参考但 CI 跨参考：写“种子不稳定的探索性信号”，不升级主文强结论。
- CI 下界严格高于参考：撤回“预训练不可替代”的强表述，改写为“该 family probe 下预训练优势在更大随机模型处减弱/消失”，并复核层选择偏差。

本实验不追求 1T：当前硬件上 1T 随机模型的显存需求约为 TB 级，无法作为合理的必要性判据。

## 输出与 provenance

脚本：`staging/q2_random_multiseed.py`。结果目录：`results/P2_Q2_random_multiseed/`。必须同时存在：

1. 每个 scale×seed 的层级结果和 best-layer 结果；
2. `summary.json`（三种子统计和判据）；
3. `provenance.json`（split 路径/身份、样本数、层规则、probe seed 规则、模型架构、运行环境）；
4. 运行日志，且 `cpu_fallback_count=0`。

任何结果不得与原始 split 的 1M–100M 主曲线混合；本实验只回答 Q2 的权重结构替代问题。
