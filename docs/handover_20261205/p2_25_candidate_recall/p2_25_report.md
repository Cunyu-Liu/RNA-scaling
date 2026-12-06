# P2.25 候选召回与 candidate-set ceiling 报告

## 协议

- 冻结 RNA-Sc-650M s17 表征与 P2.24 v7 JointMLP。
- bpRNA `test[:150]`，四层 hidden average，armB soft-complementarity bonus=0.5。
- 候选池按每个位置 top-K 取无向 union，合法距离 `j-i>=4`。
- `candidate_recall_eligible` 只计算合法距离内的真配对；`candidate_recall_all` 把距离小于 4 的真配对也计入。
- candidate-set Oracle F1 假设候选池内真配对可被完美选择；实际 F1 使用冻结 v7 Nussinov readout。
- 原始 JSON：`candidate_recall.json`，sha256 `0ef56046efee03f62da22b51a101ffaa62915756bb77b58937bdc537120de0b5`。

## 结果

| K | mean pool size | eligible candidate recall | Oracle F1 (eligible) | actual v7 armB F1 | precision | recall |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 87.2 | 0.6211 | 0.7111 | 0.5190 | — | — |
| 5 | 368.6 | 0.8257 | 0.8798 | 0.5441 | — | — |
| 10 | 695.9 | 0.8929 | 0.9303 | 0.5483 | — | — |
| 20 | 1317.8 | 0.9441 | 0.9640 | 0.5483 | — | — |
| 50 | 3047.0 | 0.9827 | 0.9874 | 0.5471 | — | — |
| all | 6578.3 | 0.9933 | 0.9933 | 0.5471 | 0.5400 | 0.5910 |

全候选实际结果复现 v7 armB 参考值 0.5472（差异来自 JSON 舍入）。

## 机制判决

1. **候选生成不是主要瓶颈**：K=10 时 eligible candidate recall 已达 0.8929，K=20 后实际 F1 不再增长。
2. **候选集上界远高于实际 F1**：K=10 的 Oracle F1 为 0.9303，而实际仅 0.5483，中间约 0.38 的差距来自候选选择、阈值校准与全局匹配。
3. **继续扩大候选池收益很小**：K=10 到 all 的实际 F1 为 0.5483→0.5471，没有单调提升。
4. **下一步应作用于决策层**：温度校准、长度/距离分层阈值、structured/listwise 目标，而不是继续增加候选或叠加表征组件。

## 边界

- 这是 test150 候选配对读出协议的诊断，不是通用结构预测性能。
- candidate-set Oracle 是候选池内完美选择的上界，不代表当前 scorer 能达到。
- 距离小于 4 的真配对不属于 v7 合法候选域，已单独报告。
