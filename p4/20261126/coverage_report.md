# P4 数字逐位断言与覆盖率报告

## 输入与规则

- 组装稿：`论文重写_P1_20261125/DRAFT_v2_20261125.md`（SHA256 `60df5445e5e3e9eb053160bcc653c5469cd3d0e3ef33859ad0b880e1d0183e93`）。
- 溯源表：`sections/*_numbers.csv` 共 779 行、14 份；空表也计入。
- 权威源：只读备份 evidence/eval、项目 P0 对账表与已登记文本/代码行段。P2 汇总未被这些表直接引用时不另行推断数值。
- 容差：按正文/登记显示精度采用半单位舍入区间（如三位小数 ±0.0005）；pp、百分数、B/M/k 单位显式换算。派生值只有在公式操作数也能落到声明 evidence 时才通过。
- CSV 中 `missing_registration` 是正文有数字而本节溯源表未登记；`true_error` 是已登记但来源缺失、字段无法解析或值不匹配。脚本不修改论文。

## 总结

- 溯源断言：**777/779 pass**，2 fail；其中 726 行使用显示舍入，41 行使用派生重算。
- 正文数字覆盖率（出现次数）：**2177/2190 = 99.41%**。
- 正文数字覆盖率（本节唯一字面量）：**1085/1096 = 99.00%**。
- 未覆盖：11 组；真错误：2 条；黑名单违禁命中：**0**。
- 未覆盖项分类：13 组章节编号、2 组旧稿行号定位（L598/L622）；无实验结果数值。
- 旧值 provenance 豁免：3 处（仅记录，不当作违禁）。

## 真错误（交主代理裁决）

以下为断言失败，不自动等同于论文数值错误；当前两条均表现为溯源定位不充分。

| ID | section | item | registered value | reason |
|---|---|---|---|---|
| R0492 | sec46_q6 | extended exposure | 5.9B nt | unmatched registered values: 5.9B |
| R0634 | sec47_crosscut | S13b v1 trained family points | 30 | no resolvable source reference |

## 未覆盖数字清单

以下包含章节号、模型/层/种子标识、图文件名、协议常数等全部数值字面量；它们未被静默排除，是否补登记由主代理裁决。

| ID | section | literal | DRAFT lines | example context |
|---|---|---:|---:|---|
| U0001 | appendix_provenance | `598` | 514;516 | This appendix records which historical numbers were replaced or demoted during P0 adjudication and why they must not be mixed with the current results. The decisive sources are the |
| U0002 | appendix_provenance | `622` | 514;516 | This appendix records which historical numbers were replaced or demoted during P0 adjudication and why they must not be mixed with the current results. The decisive sources are the |
| U0003 | sec3_methods | `3.2` | 82 | ## 3.2 Family-level isolation and the two-world evaluation |
| U0004 | sec3_methods | `3.4` | 96 | ## 3.4 Controls and comparison boundaries |
| U0005 | sec3_methods | `3.5` | 100 | ## 3.5 Statistical plan and seed coverage |
| U0006 | sec42_q2 | `4.2` | 148 | ### 4.2 Is the gain real? Learned weights outperform architectural and weight-statistic controls |
| U0007 | sec42_q2 | `4.6` | 142 | Readout depth also fails to follow a monotone deepening trend. Under the original-split protocol, the best-layer relative depth reaches 0.957 at 300M and then falls to 0.296 at 650 |
| U0008 | sec43_q3 | `4.2` | 178 | This section asks how much the learned-weight advantage established in Section 4.2 is worth when evaluation requires generalization to held-out families. The decisive experiments a |
| U0009 | sec44_q4 | `4.6` | 231 | The c1Mcs arm separates exposure duration from epoch count within this comparison. At 2.22 epochs, it reproduces the rise and decline: macro-F1 peaks at 0.2437 at 0.5B nt, falls to |
| U0010 | sec45_q5 | `4.6` | 253 | **Figure 3d caption.** The recovered-split extension (P2.33) probes every layer of the 300M and 650M terminal checkpoints for three training seeds (s17, s29, s43) under the same 20 |
| U0011 | sec46_q6 | `4.6` | 353 | ### 4.6 What determines knowledge supply? Corpus composition, budget position, and scale |

## 黑名单检索门

| 规则 | 违禁命中 |
|---|---:|
| not yet learned | 0 |
| zero-gain | 0 |
| unqualified corpus dominance | 0 |
| M/机制已证明 | 0 |
| 逐种子谷/10M valley | 0 |
| finite-channel | 0 |
| APE/RIPE | 0 |
| all 3 seeds | 0 |
| old +1.85（非 provenance） | 0 |
| cross-protocol +8.59（非 provenance） | 0 |

### 违禁命中明细

无；组装稿检索门清零。

### 旧值 provenance 语境（豁免）

- old +1.85 L419: **Rfam enrichment supplies an orthogonal but deliberately bounded test.** At matched 1.9B terminal checkpoints and s17-against-s17 coverage, rfamcap changes family F1 from 0.2466 to 0.2880 at 30M (+4.14 pp) and from 0.3263 to 0.3297 at 100M (+0.34 pp). The terminal structure contrasts now use paired-F1, not true macro-F1: rfamcap-minus-main is +1.77 pp at 30M (0.5933@L11 versus 0.5756@L3) and +0.14 pp at 100M (0.5904@L22 versus 0.5890@L22), with randinit floors of 0.5794 and 0.5875, respectively. A five-probe-seed remeasurement (P2.14; probe seeds {17,29,43,61,79}, frozen sample) confirms the 30M structure lever is robustly positive: rfamcap-minus-main is +2.03 ± 0.39 pp (5/5 positive, SEM 0.17), consistent with the single-seed +1.77 pp; the 100M structure effect remains small (+0.14 pp single-seed) and within probe noise. Together with family +4.14/+0.34 pp, this gives channel-specific two-scale decay: both channels shrink with capacity, but the family lever remains larger than the structure lever. De-rRNA reaggregation retains the rfamcap family effects at +4.49/+0.32 pp at 30M/100M, independently supporting the headline direction in non-rRNA families. The earlier 100M family interim contrast of +1.85 pp mixed a 0.2B arm with a terminal-budget control and remains withdrawn from the controlled comparison and reserved for an appendix trajectory; the old checkpoint-unresolved structure estimate is likewise withdrawn and documented in Appendix A. The adjudicated structure effect cannot explain the approximately +0.10 cross-model structure difference. These rfamcap results are E2 for the five-seed 30M structure arm and E1 for the single-seed 100M contrast, separate from the E2 controlled corpus contrasts and E2 pre-registered budget decisions above. External models remain observational anchors whose architecture, recipe, exposure, and corpus are confounded, so neither that structure gap nor a universal corpus-versus-parameter ranking is attributable from these arms.
- old +1.85 L526: The rfamcap 100M midpoint value `0.3448@L18` at 0.2B nt and its `+1.85 pp` contrast against main-line 100M `0.3263@L21` are **demoted to trajectory observations**. The comparator was a 1.9B terminal checkpoint, so the difference mixed corpus composition with budget; the main arms also lack matched 0.2B checkpoints, preventing a clean midpoint comparison (P0/B1). The adjudicated iso-budget terminal values are rfamcap `0.3297@L13` versus main `0.3263@L21`, giving `+0.34 pp` at 100M; at 30M, the terminal rfamcap value is `0.2880@L8`, giving `+4.14 pp` against `0.2466@L8`.
- cross-protocol +8.59 L540: The descriptive difference `0.4491 − 0.3632 = +8.59 pp` is **invalid as a budget-effect headline** because it crosses probe protocols, sample counts, layer windows, and probe-seed rules. Only `+1.15 pp` enters the original-terminal factorial table; a retest-based budget effect would require applying the same retest protocol to the 2.0B weights. The earlier `+6.5 pp` rendering of the 650M-minus-300M retest difference is also replaced by the correctly rounded `+6.65 pp` (or `+6.6 pp` to one decimal).

## 产物与复跑

- 逐条结果：`发布_P4_20261126/assertion_results.csv`。
- 复跑：`python3 发布_P4_20261126/assert_numbers.py`。
- 脚本以报告生成成功为退出 0；是否有发布阻断以本报告的 true error、missing registration 与 blacklist 计数为准。
