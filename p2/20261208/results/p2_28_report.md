# P2.28 统一 solver 基准：结果校验与报告

> 本报告只消费冻结后的 `summary.json` / `provenance.json` / `predictions.jsonl` / `freeze_manifest.json`，不重新训练、不改参数、不改摘要数值。所有校验门通过后才产出本文件。

## 协议

- 划分：seed 17，900 train / 100 validation / test[:150]；新训练臂共享 init seed 2801、3 epochs、validation-BCE 选 epoch、只在 validation 上选阈值。
- 表征：RNA-Sc-650M_s17，encoder sha256 `0631ccb128900f84…`（完整值见 provenance.json）。
- 阈值网格 [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]；tie-break：(val pair-F1, val precision), then smaller threshold。
- freeze_manifest sha256 `aec22c7cda457e1e…`，与 provenance 记录一致。

## 校验门（fail-closed，全部通过）

| 校验 | 结果 |
|---|---|
| 协议旗标（seed17/2801、3 epochs、validation-only、freeze-before-test、test-once） | PASS |
| 11 臂齐全（summary） | PASS |
| 每臂恰好 150 序列、索引无缺无重 | PASS |
| 跨臂 ids/true 一致；逐行五指标重算一致；v8 pred ⊆ K10 候选池 | PASS |
| 全部 CI 有限、有序、落在 [0,1] | PASS |
| summary test 指标 = predictions 逐序列均值 | PASS |
| freeze 哈希与 provenance 一致；freeze/summary/provenance 决策参数逐臂一致 | PASS |
| provenance 完整（encoder/冻结输入/新训练 checkpoint 哈希分组一致） | PASS |
| 类别与可部署排名重算一致；S0 排除；Oracle=1.0 单列 | PASS |
| S2 ≡ v3_minus_softcomp（逐序列预测与指标一致） | PASS |
| v7 复现偏差 abs(Δ) ≤ 0.01 | PASS |

## test150 主表（按可部署排名排序）

| 排名 | 臂 | 类型 | pair-F1 | F1 95% CI | precision | recall | paired-pos F1 | pos-F1 macro |
|---:|---|---|---:|---|---:|---:|---:|---:|
| 1 | v8_calibrated_frozen | 冻结复用（P2.26，K10） | 0.5668 | [0.5209, 0.6144] | 0.5481 | 0.6316 | 0.7162 | 0.7423 |
| 2 | v7_jointmlp_armB_frozen | 冻结复用（P2.24） | 0.5471 | [0.4942, 0.5981] | 0.5400 | 0.5910 | 0.7077 | 0.7377 |
| 3 | v3_full | 新训练 | 0.5351 | [0.4881, 0.5818] | 0.5387 | 0.5918 | 0.6791 | 0.7027 |
| 4 | v3_minus_threshold0 | 新训练 | 0.5351 | [0.4877, 0.5824] | 0.5387 | 0.5918 | 0.6791 | 0.7027 |
| 5 | S2_bilinear_DP | 新训练 | 0.5349 | [0.4867, 0.5811] | 0.5387 | 0.5915 | 0.6794 | 0.7030 |
| 6 | v3_minus_softcomp | 新训练 | 0.5349 | [0.4894, 0.5828] | 0.5387 | 0.5915 | 0.6794 | 0.7030 |
| 7 | v3_minus_distance | 新训练 | 0.5220 | [0.4762, 0.5683] | 0.5117 | 0.5856 | 0.6721 | 0.7008 |
| 8 | v3_minus_multilayer_L15 | 新训练 | 0.4655 | [0.4189, 0.5094] | 0.4503 | 0.5308 | 0.6539 | 0.6716 |
| 9 | S1_bilinear_greedy | 新训练 | 0.3768 | [0.3365, 0.4165] | 0.4311 | 0.3727 | 0.5590 | 0.6353 |
| 10 | v2_xattn_hardcomp_DP | 新训练 | 0.2946 | [0.2595, 0.3283] | 0.4286 | 0.2647 | 0.4408 | 0.5687 |
| — | S0_linear_position_probe | **构造性下界**（不参与排名） | 0.0317 | [0.0277, 0.0359] | 0.0175 | 0.3855 | 0.5788 | 0.6642 |

S0 为线性位置探针枚举全部合法配对（允许交叉），是构造性下界，不是可部署结构预测器。

## Oracle（单列，构造上界）

- Oracle：pred=true 构造得到，pair-F1 = precision = recall = **1.0000**；不是可部署方法，不参与排名，也不作为训练臂。

## 冻结复用臂（不计入新训练臂）

- **v7_jointmlp_armB_frozen**：复用 P2.24 冻结 JointMLP armB（raw + 0.5 soft bonus，mask(>thr=0.5) + DP），test150 pair-F1 = 0.5471。
  - 复现门：stored 0.5472 → reproduced 0.5471，Δ = -0.0001，|Δ| ≤ 0.01 通过。
- **v8_calibrated_frozen**：复用 P2.26 冻结校准（temperature=0.5，长度阈值 [-0.5, -1.0, -1.0]，距离偏移 [1.0, -1.0, 0.5]），作用于 v7-armB **top-10 候选池（K10 协议）** + 无 mask DP；test150 pair-F1 = 0.5668。predictions 中逐序列校验 pred ⊆ K10 候选池。
- v7/v8 在本基准中只做冻结复测，用于协议对齐与复现校验，**不作为新训练臂**计入训练结论。

## 等价性与消融

- **S2_bilinear_DP ≡ v3_minus_softcomp**：统一协议下共享 scorer、阈值与 readout，逐序列预测完全一致（已校验），二者等价由构造保证。

消融 ΔF1（相对 v3_full，由 predictions.jsonl 逐序列配对重算的派生量，非摘要数值；95% bootstrap CI，seed 2828+，draws 2000）：

| 消融臂 | ΔF1 vs v3_full | 95% CI |
|---|---:|---|
| v3_minus_softcomp | -0.0002 | [-0.0006, +0.0000] |
| v3_minus_multilayer_L15 | -0.0696 | [-0.0938, -0.0440] |
| v3_minus_distance | -0.0131 | [-0.0291, +0.0032] |
| v3_minus_threshold0 | +0.0000 | [+0.0000, +0.0000] |

## 边界

- 这是冻结 RNA-Sc-650M_s17 表征、bpRNA test150 协议下的 solver 比较，不是通用结构预测 SOTA。
- 所有选择只在 validation 上完成；test 只评估一次；本报告未改动任何摘要数值。
- 与 Oracle 1.0 的差距是构造上界差距，不代表可部署方法可达。
