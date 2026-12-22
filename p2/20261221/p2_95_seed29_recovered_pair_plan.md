---
experiment: P2.95
parent: P2.92
stage: frozen before seed-29 recovered-corpus pair training
model: RNA-Sc-100M
encoder_seed: 29
corpus: release22_split_8080_recovered.parquet
corpus_sha256: bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658
readout_seeds: [2701, 2702, 2703]
primary_outcome: candidate AP interaction, equal family weights
---

# 100M 种子 29 在 recovered 语料上的 2B/5.9B 从头配对

原归档中没有种子 29 的 5.9B 权重，也没有可重放原配方的完整语料。本实验不再把旧的原语料 2B 权重与新权重配对：种子 29 的 2B 和 5.9B 两档均从独立初始化开始，使用同一份 recovered 语料和同一预训练环境。两档是同一训练种子、同一语料下的配对预算条件。

## 预训练设置

- 模型：RNA-Sc-100M；预训练种子 29；完整 recovered 训练集 `release22_split_8080_recovered.parquet`，SHA-256 `bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658`。
- 原有 `rna_sc.train` 配方：23 层、576 维、9 头、2304 前馈；ALiBi；1024-nt 上下文；单碱基词表；MLM 15%（80/10/10）；batch 16,384 有效 nt；AdamW（β=0.9/0.95，weight decay 0.1），基础学习率 3e-4，梯度裁剪 1.0，余弦学习率。
- 两档标称预算与学习率日程分别为 2,000,000,000 nt（warmup 10,000,000 nt）和 5,900,000,000 nt（warmup 29,500,000 nt）。两档均无早停，每 100,000,000 nt 验证并保存检查点。
- 读出使用每份训练 manifest 中实际保存的最后一个检查点，沿用 P2.92 的末个 100M 间隔检查点口径。记录实际检查点 nt、step、文件名和 SHA-256。两档在同一台 RTX 5090 主机、同一 `venv` 环境顺序训练，避免环境差异混入预算对比。
- 验证流使用同一份 recovered parquet。共享 `rna_sc.train` 源码不变，仅通过启动包装器把其验证路径指向 recovered 语料。

## 读出与评价

- 完全复用 P2.92 冻结的 49 条 RNA、31 个新 snoRNA 家族面板、教师候选池、898 条训练 RNA、逐 RNA 正负例清单、训练日程与四个读出定义（双线性、挖掘负例 MLP、等量池负例 MLP、完整池 MLP）。
- 每头使用三个读出种子 2701、2702、2703，12 轮、1,356 次更新、207,660 次正例呈现和 713,219 次负例呈现；末轮权重。四个读出的训练预算一致，双线性头单独标注算量差异。
- 主终点为等量池负例 MLP 相对挖掘负例 MLP 的 AP 预算交互：在 5.9B 上的（等量池−挖掘）减去在 2B 上的（等量池−挖掘）。每条 RNA 先在三个读出种子上平均，再在家族内平均，最后家族等权。采用与 P2.92 相同的 10,000 次整家族配对 bootstrap（随机种子 9202）给出 95% 区间。
- 报告两档绝对 AP、两档池减挖掘差、预算交互、逐读出种子交互与留一家族范围。正的交互点估计与区间用于检查方向与幅度是否支持 P2.92 的 +0.0191 观测；不把旧 2B 权重混入本实验的交互。

## 归档

训练检查点和日志写入 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/runs_p295/`，读出评分、权重和统计表归档到 `results/P2_95_seed29_recovered_pair/`，同步到 29375 的 `/home/cunyuliu/rna-sc-p2/p2_84_budget_readout/results/P2_95_seed29_recovered_pair/`。确认后的实验代码推送 GitHub。
