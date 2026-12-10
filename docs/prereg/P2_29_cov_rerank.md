# P2.29 预注册：forward-COV 条件重打分（攻 v10 剩余 oracle gap）

版本：2026-12-11（设计冻结；排队，待 P2.34/P2.30 释放 GPU）。描述性/机制干预，非通用 SOTA。

## 判决问题
v10 的 candidate-set Oracle（K10≈0.930）与实际 pair-F1（0.6117）之间仍有 gap，位于候选评分→全局匹配转化。前向 COV 是 probe-free 的配对知识信号（Q5：遮蔽伙伴位置测概率响应），能否作为条件重打分特征回收部分 gap？

## 机制依据
P2.25 定位瓶颈在决策层（候选生成 recall K10=0.893 已高）；P2.32 确认 pool-aware 训练分布匹配是因果变量。COV 前向共变（650M +0.0957，5/5 种子正）提供与静态 hidden 互补的**前向计算配对证据**。把 COV 响应作为候选对的条件特征加入决策头重打分，检验"前向条件信息能否改善池内排序"。

## 设计
- 冻结 v10 pool-aware JointMLP（P2.32 P 臂）+ avg4 表征 + seed17 900/100/test150 + top-10 in-sample 池。
- 对候选池每对 (i,j) 计算 COV 特征：遮蔽 j，将 j 真伙伴碱基替换为互补/非互补，测 i 处概率响应差（复用 run_p2_3_cov 协议，CTRL 扣除组成响应）。
- 两臂：A=v10 原始决策（无 COV）；B=v10 + COV 条件重打分（COV 特征拼接到 JointMLP 输入或作为排序 bonus，validation-only 拟合权重/温度）。
- 3 种子 {2701,2702,2703}；validation-only 扩展网格校准；冻结后 test150 每臂每种子恰评一次。

## 端点
- test150 pair-F1/precision/recall mean±SD；Δ_B−A 逐序列配对 sequence-bootstrap 95% CI（2000 draws）。
- 描述性报告 COV 重打分增益；无通用 SOTA 门。pass（机制确认）：Δ_B−A CI 下界>0 且 ≥2/3 种子 B>A。

## 算力与排队
COV 逐候选对前向开销大（test150×K10×替换×序列），中-重 GPU；排队待 P2.34/P2.30 完成。可先在 validation 子集估开销再定 test 全量。

## 纪律
fail-closed：summary 已存在拒绝重跑；encoder/split 签名校验；CPU fallback 拒绝；产物落共享路径 sha256 核验。

## 产物
`results/P2_29_cov_rerank/`：summary.json、predictions.jsonl、freeze_manifest.json、provenance.json、cov_features/。