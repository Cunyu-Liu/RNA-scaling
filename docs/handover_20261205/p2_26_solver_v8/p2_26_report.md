# P2.26 solver v8：决策层温度与分层校准报告

## 协议

- 冻结 RNA-Sc-650M s17 表征与 P2.24 v7 JointMLP。
- 与 v7 相同的 validation/test 划分；主分析 top-10 candidate pool，全候选作敏感性分析。
- 只在 100 条 validation 上拟合温度、长度分层阈值和距离分层偏移；test150 只评估冻结参数。
- v8 DP 效用为 `raw/T + bonus − length_threshold − distance_offset`；v7 基线使用原始 mask-and-keep 规则，二者不混用。
- 原始 JSON：`solver_v8_calibration.json`，sha256 `28617683ac422981e28367b0c50cf89e5844b6629fa73f63a282a89154b8738b`。

## 冻结参数

- temperature = 0.5
- length thresholds (`<80`, `80–159`, `>=160`) = [-0.5, -1.0, -1.0]
- distance offsets (`4–10`, `11–30`, `>30`) = [1.0, -1.0, 0.5]
- 三个长度分层与三个距离分层均有足够 validation 样本，无 global fallback。

## 结果

| 协议 | pair-F1 | precision | recall | F1 95% CI |
|---|---:|---:|---:|---|
| v7 validation | 0.3435 | 0.3169 | 0.4252 | [0.2899, 0.3996] |
| v8 validation | 0.3563 | 0.3219 | 0.4558 | [0.3028, 0.4121] |
| v7 test150 复现 | 0.5471 | 0.5400 | 0.5910 | [0.4973, 0.5956] |
| **v8 test150 K=10（主）** | **0.5668** | **0.5481** | **0.6316** | **[0.5172, 0.6145]** |
| v8 test150 all candidates | 0.5730 | 0.5507 | 0.6427 | [0.5244, 0.6211] |

v8 K=10 相对 v7 复现基线提升 +0.0197 pair-F1；相对 v7 报告值 0.5472 提升 +0.0196。validation 同步提高 +0.0127，precision 与 recall 同时提高，因此不是单一阈值的 precision–recall 互换。

## 机制结论

P2.25 已证明候选召回不是主要瓶颈；P2.26 把改进集中在候选池内的决策效用。温度缩放改变分数动态范围，长度/距离分层阈值与偏移允许不同结构上下文使用不同决策边界，全局 DP 在这些校准后的效用上做一致性匹配。提升同时来自 precision 与 recall，说明校准不是简单“多预测”或“少预测”，而是改善了候选选择与全局匹配的相对排序。

## 边界

- 这是冻结 650M 表征、bpRNA test150 协议的提出 solver 结果，不是通用结构预测 SOTA。
- 参数只在 validation 上选择；test150 未参与调参。
- 与 Oracle 1.0 仍有差距，后续应测试 structured/listwise 目标与跨模型/跨任务泛化，而不是继续扩大候选池。
