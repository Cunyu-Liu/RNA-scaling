# 查新报告 — 本项目工作是否已有预印本/发表（2026-12-03）

> 方法：arXiv API（export.arxiv.org，多组定向查询，按提交日期降序）+ bioRxiv API 标题扫描 + 已知文献核对。
> 限制：EuropePMC/SemanticScholar 从本机网络超时/限流，bioRxiv 全文检索不可用，故 bioRxiv 覆盖以标题扫描+已知文献为主；arXiv 覆盖较全。
> 结论：**未发现与本项目核心贡献重复的预印本或已发表论文**。本项目组合贡献（受控 1M→650M 参数阶梯 + 家族级/随机切分泄漏归因 + 结构"读出墙/缺求解器" + 配对求解器方法学 + 语料×预算×尺度供给门控）在检索范围内无直接先例。

## 检索式与命中评估
| 检索式 | 代表命中 | 与本项目关系 |
|---|---|---|
| RNA language model + scaling | Eco-RNA《Scaling RNA Foundation Models through Iterative Refinement》(arXiv 2610.13106, 2026-10) | **不同**：80M 模型调"推理深度/迭代次数"scaling，评 RNAGym fitness；非参数阶梯+家族切分泄漏+迁移/读出分析 |
| RNA language model（最新） | SAE-RNA（SAE 可解释性）、A Comparative Review of RNA Language Models（综述）、BEACON（benchmark）、RiNALMo、GoForth、Reflection Pretraining | **不同**：SAE-RNA 做稀疏自编码器可解释性（本项目明确不搬 SAE）；综述/benchmark 不做受控归因；RiNALMo 为外部锚点 |
| RNA + scaling law | 多为单细胞/无关；无 RNA LM 参数 scaling law 受控研究 | 无重复 |
| RNA language model + transfer / homology+leakage / secondary structure+linear probe | arXiv 无直接命中 | 无重复 |
| RNA foundation model | RIBOSPAN（长上下文 RNA FM, 2026-08）、Eco-RNA、单细胞若干 | **不同**：架构/长上下文/推理深度，非泄漏归因+读出墙 |
| 借鉴源 | Hallee & Gleghorn（bioRxiv 2026.11.19.767884，**蛋白** ESMC 可解释性） | 仅借鉴呈现方法；对象为蛋白，非 RNA；本项目为 RNA 受控测评，不重复 |

## 本项目独有贡献（检索未见先例）
1. 受控同配方 1M→650M 参数阶梯 + 预注册斜率饱和判据 + 三种子/单种子分列。
2. 家族级 vs 随机切分"双世界"泄漏归因三角（k-mer 基线吃满红利、对照仅 11–18%）。
3. 结构知识"读出墙"：COV 前向共变 + Partner-Oracle + 匹配先验扣除，定位"缺配对求解器而非缺预训练"。
4. 配对求解器对照 + 提出求解器（方法学贡献，P2.15/19）。
5. 语料配方×预算×尺度供给门控（家族过训/大档欠训/结构单调/random 免疫三通道）。
6. de-rRNA 干预消除 650M 回浅（P1）。

## 风险与后续
- 若后续出现 RNA 受控 scaling/泄漏归因预印本，需引用并差异化（本项目护城河=受控归因+家族级真泛化+求解器）。
- 建议投稿前再复查 arXiv/bioRxiv 一次（关键词：RNA language model scaling / family split leakage / structure readout / pairing solver）。