# P2.26 solver v8：温度与长度/距离分层决策校准

## 目的

P2.25 表明 v7 的候选召回不是主要瓶颈：K=10 的 true-partner recall 为 0.8929、candidate-set Oracle F1 为 0.9303，而实际 pair-F1 仅 0.5483；扩大候选池几乎不提升实际 F1。P2.26 因此只改进候选池内的决策、校准和全局匹配，不扩大候选生成，也不新增预训练。

## 固定对象

- 冻结 RNA-Sc-650M s17 表征与 P2.24 `jointmlp_best.pt`。
- 与 v7 相同的四层 hidden average、JointMLP、soft-complementarity bonus=0.5。
- 与 v7 相同的 bpRNA 划分：`random.Random(17)` 取 1000 条 train，shuffle 后最后 100 条为 validation，test 为 `test[:150]`。
- 主分析候选池为 P2.25 的 top-10 per-position unordered union；全候选作为敏感性分析。

## 冻结的校准参数

1. **温度 T**：网格 `{0.5, 0.75, 1.0, 1.25, 1.5, 2.0}`，作用于 JointMLP raw score，soft bonus 在温度缩放后加入。
2. **长度分层阈值**：`<80`、`80–159`、`>=160` nt 三档，每档阈值网格 `{-1.0,-0.5,0.0,0.5,1.0,1.5,2.0}`。
3. **距离分层偏移**：`4–10`、`11–30`、`>30` nt 三档，每档偏移网格与阈值相同。
4. **坐标下降顺序**：先全局 T+threshold，再长度阈值，再距离偏移；每步只在 validation 上最大化 mean pair-F1。并列时优先 precision 更高者。v8 的 DP 效用为 `raw/T + bonus − length_threshold − distance_offset`；v7 基线仍使用原始 `mask(raw+bonus > thrB)` 后保留原分，二者不混用。
5. 若某长度分层少于 20 条 validation 序列，或某距离分层少于 200 个候选配对，则继承全局参数并记录 `fallback_global=true`。

## 判定规则

- 若冻结参数在 test150 上显著超过 v7 armB 0.5472，并且 validation 也同步提高，则 v8 作为新的提出 solver。
- 若 validation 提高但 test150 不提高，则判为校准过拟合，不更新 SOTA。
- 若 validation 不提高，则停止叠加校准组件，转向 structured/listwise 训练；不得用 test150 调参。

## 报告

- validation 坐标下降曲线、最终参数、各分层样本量。
- test150 pair-F1、precision、recall 与 sequence bootstrap 95% CI。
- K=10 主结果与 all-candidate 敏感性结果分列。
- 与 v7 armB 0.5472 的同协议差值。

## 实施状态（2026-12-06）

脚本、validation-only 参数选择和 test150 评估已完成。P2.25 已完成，P2.26 的原始 JSON 与报告分别位于 `补证_P2_20261125/results/P2_26_solver_v8/solver_v8_calibration.json` 和同目录 `p2_26_report.md`。Q6 layer-lock 八臂仍等待 650M s43 训练结束和 GPU 释放，不影响 P2.26 的冻结表征分析。
