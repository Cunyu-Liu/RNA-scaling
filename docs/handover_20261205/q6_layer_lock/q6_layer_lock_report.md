# Q6 layer-lock 重分析报告

## 协议

- 复用 P2.11/P2.12 的 30M/100M/300M/650M s17 2B/5.9B checkpoint 对。
- 每个 data seed 固定 20k validation / 4k test 子样，test 子样按类分层切为 layer-selection 与 locked-evaluation 两半。
- 每层 probe 在 validation 上训练；selection half 选层，locked half 评估。
- 10 个 measurement pairs/尺度；sequence bootstrap 95% CI 按每个 pair 的 locked 序列重采样。
- 单样本类确定性分到 selection half，并在原始 JSON 记录。
- 原始汇总：`paired_summary.json`，sha256 `8a7d7173b0dcae1546f390bd88a6055d939adb6eb96b9bf58df311747bacc516`。

## 结果

| 尺度 | locked-layer 5.9B−2B | 正号 pair | CI 跨 0 | best-full 5.9B−2B | 正号 pair | CI 跨 0 |
|---|---:|---:|---:|---:|---:|---:|
| 30M | −3.31±2.15pp | 0/10 | 7/10 | −5.86±0.91pp | 0/10 | 0/10 |
| 100M | −2.46±3.90pp | 3/10 | 10/10 | −1.65±1.42pp | 1/10 | 10/10 |
| 300M | +4.79±3.07pp | 10/10 | 9/10 | −0.74±4.38pp | 5/10 | 9/10 |
| 650M | +3.60±3.58pp | 9/10 | 10/10 | +3.06±2.68pp | 9/10 | 9/10 |

## 判决

1. **30M**：负预算效应最稳健。locked-layer 与 best-full 均为负，best-full 的 10 个 pair CI 全部不跨零。小尺度过训/额外 exposure 受损的结论不依赖最佳层选择。
2. **100M**：方向为负，但 locked-layer 10 个 CI 全部跨零，只能写探索性负趋势，不能写稳健效应。
3. **300M**：层选择敏感。best-full 近零且不确定，locked-layer 均值转正且 10/10 pair 为正，但 9/10 CI 跨零。不能把符号变化写成稳健 supply effect；更准确的说法是 exposure 改变 readout accessibility，且层选择 protocol 会影响判决。
4. **650M**：正方向在两种口径下均为 9/10 pair 为正，但 CI 仍跨零，保持探索性正趋势。

## 对主文的约束

- Q6 主文继续使用“协议/通道依赖的 exposure 响应”，不升级为普遍预算规律。
- 300M 必须同时报告 best-full 与 locked-layer，或明确标注层选择敏感性。
- 30M 的负效应可作为最稳健的小尺度结果；100M/650M 保留区间与方向，不夸大显著性。
