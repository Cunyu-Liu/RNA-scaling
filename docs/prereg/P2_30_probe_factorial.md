# P2.30 预注册：balanced/meanpool 2×2 探针析因

版本：2026-12-11（冻结）。描述性析因（E2），无 SOTA 门。

## 目的
把 fig2a "Balanced LM vs Mean-pool LM" 的捆绑协议差异分解为可归因因子。两者输入表征相同（非 pad token 均值池化），差异是协议捆绑，不可单归因类别加权。

## 设计
- 因子 A 类别加权 {none, cap10 逆频率（cap=10）}；因子 B 优化协议 {full-batch Adam lr0.05 200 步, mini-batch AdamW lr1e-3 wd0.01 8ep batch256}。
- 四细胞：meanpool=(none,minibatch)、balanced=(cap10,fullbatch)、(none,fullbatch)、(cap10,minibatch)。
- 六档 s17 冻结表征（1M/10M/30M/100M/300M/650M），同一 mean-pool 输入。
- 双世界：family（family_validation 20k→family_test 4k，cluster-disjoint）；random（family_validation 24k 按 i%5 分区，both pretraining-held-out）。
- probe 种子 {17,29,43}；每层 layer_seed=seed+layer。
- best-layer on eval 规则对各细胞一致（含层选择 caveat）。

## 端点
- 各细胞 family/random best-layer macro-F1 与 Δ=random−family（3 种子均值）。
- 因子主效应：类别加权（cap10−none，跨优化协议平均）、优化协议（fullbatch−minibatch，跨加权平均）；交互（cap10 效应在 fullbatch vs minibatch 之差）。

## 纪律
fail-closed：summary 已存在拒绝重跑；CPU fallback 拒绝；产物落共享路径；sha256 核验拉回。

## 产物
`results/P2_30_probe_factorial/`：arms.json、summary.json（aggregate 主效应+交互）、provenance.json。