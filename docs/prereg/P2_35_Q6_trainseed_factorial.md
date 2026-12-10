# P2.35 预注册：Q6 预算干预训练种子级析因（最小 30M 细胞，可扩展）

版本：2026-12-11（冻结）。把 Q6-B 预算效应从固定权重 measurement repeats 升级为**训练种子级**重复。

## 判决问题
固定主语料（recovered corpus）与架构，额外曝光（2B→5.9B nt）对 family 读出的负向小尺度效应是否在**独立训练种子**下稳健？

## 设计（最小细胞）
-  scale：30M（论文中负向预算效应最稳健的尺度：locked −3.31±2.15 0/10、best-full −5.86±0.91 0/10）。
- 因素：budget {2B=1900122218, 5.9B=5900000000} × training seed {17,29,43} = 6 run。
- 语料：固定 recovered corpus（`release22_split_8080_recovered.parquet`，sha256 bc6dc877…），与 recovered 300M/650M 三种子同队列。
- 训练：rna_sc.train 冻结配方（BASE_LR 3e-4、warmup、CKPT_NT 100M），`RNA_SC_SPLIT_8080` 导出指向 recovered parquet，本地 parquet 优先，expandable_segments，日志轮转，kill 用 PID。
- 终点：每 run 终点 ckpt family macro-F1（recovered pool，20k/4k，layer_seed=17+layer，best-layer on family-test，与 P2.18 同协议）。
- 估计量：5.9B−2B 的**按训练种子配对**差值，3 种子 mean±SD（ddof=1）+ 逐种子符号。

## 队列边界
recovered-split cohort，**不与原始 split 1M–100M 主曲线或原始 split 预算 measurement repeats 合并**。本细胞提供 30M 的训练种子级预算效应（recovered 队列）；原始 split 的 measurement repeats 仍为另一口径。

## 扩展
30M 细胞完成后，按算力扩展 100M（探索性负向）与 300M/650M（2B 三种子已有 recovered run，补 5.9B 三种子）。Q6-A 语料配方训练种子级析因需 replica corpus parquet（当前路径缺，另行准备）。

## 纪律
先 smoke（30M --smoke-nt 小预算）验证驱动；fail-closed manifest final_nt≥budget；不抢占姊妹篇 GPU（空闲显存门控）；产物落共享路径使 29375/29874 可读；sha256 核验拉回。

## 产物
`runs_q6fact/RNA-Sc-30M_s{seed}_b{2B,59}/`（manifest+ckpt）→ probe `results/P2_35_Q6_trainseed_factorial/`（逐 run family F1 + 配对预算效应 summary.json + provenance.json）。