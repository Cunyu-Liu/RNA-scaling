# P2.25 solver 候选召回与 candidate-set ceiling

## 目的

判断 v7 armB 的 pair-F1=0.5472 主要受候选集合召回限制，还是受候选排序、阈值校准和全局匹配限制。

## 固定对象

- 表征。冻结 RNA-Sc 650M s17
- 数据。与 v3、v7 相同的 bpRNA test150 协议
- 训练。使用已有 v7 joint scorer，不重新训练第一轮诊断
- 真实标签。每条序列的配对集合
- 分层。序列长度、配对距离、是否跨长程区间

## 候选池

对每个位置 i 生成候选 j，并保留距离和合法碱基字段。按已有 scorer 分数取 K=1、5、10、20、50 和全候选六种池。

每个候选池必须报告以下三个量。

1. True-partner candidate recall。真实 partner 是否进入候选池。
2. Candidate-set Oracle F1。假设候选池内的真实 partner 可以被完美选择时的 pair-F1 上限。
3. 实际 solver pair-F1、precision 和 recall。

## 判定规则

- candidate recall 或 candidate-set Oracle F1 明显低于 0.5472。瓶颈在候选生成，下一步扩大候选池或对全候选使用 joint interaction scoring。
- candidate-set Oracle F1 高于 0.8，而实际 pair-F1 仍低于 0.6。瓶颈在阈值、校准或全局匹配，下一步做 temperature calibration、长度/距离分层阈值和 structured/listwise loss。
- 候选池和匹配都较高，但完整结构 F1 仍低。检查非嵌套 DP 假设、跨层表征融合和 pseudoknot 子集，不能继续把问题归因于候选召回。

## 统计和报告

- 所有 K 使用相同 test150 和相同隐藏状态。
- 只在 validation 上选择阈值，test150 只报告冻结结果。
- 分层结果至少给出 bootstrap 95% CI，bootstrap 单位为 sequence。
- candidate recall、candidate-set Oracle F1、pair AUC、pair-F1 分开报告。
- 这项诊断不承担跨模型泛化结论，也不把 test150 pair-F1 写成通用结构预测性能。

## 进入主文的条件

只有当 candidate-set ceiling 明确定位了 v7 的主要损失来源，且一个预先指定的修改在同一 validation/test 协议下提高 pair-F1，才在 Fig. 4 增加一个候选召回面板。否则完整结果放 Supplementary Information。

## 实施状态（2026-12-06）

实现脚本为 `补证_P2_20261125/staging/p2_25_solver_candidate_recall.py`，远程副本为 `/home/cunyuliu/rna-sc-p2/p2_25_solver_candidate_recall.py`。脚本复用 P2.24 的冻结 JointMLP、650M s17 四层 hidden average、test[:150] 和 armB 的 validation threshold 与 soft-complementarity bonus。候选池按每个位置的 top-K 取无向 union，额外报告距离小于 4 的真配对，因为它们不属于 v7 的合法候选域。

P2.25 已于 2026-12-06 在 29874 完成。结果见 `补证_P2_20261125/results/P2_25_candidate_recall/candidate_recall.json` 与 `p2_25_report.md`：K=10 的 eligible candidate recall=0.8929、Oracle F1=0.9303、实际 F1=0.5483；K=20/50/all 的实际 F1 不再提高。判决为：候选生成已不是主要瓶颈，候选选择、阈值校准与全局匹配是下一阶段瓶颈。原始 JSON sha256 为 `0ef56046efee03f62da22b51a101ffaa62915756bb77b58937bdc537120de0b5`。
