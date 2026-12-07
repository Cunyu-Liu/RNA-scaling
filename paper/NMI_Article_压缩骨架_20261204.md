# Nature Machine Intelligence Article 压缩骨架

> 版本：2026-12-06。目标期刊为 *Nature Machine Intelligence*，文章类型为 Article。本文档把 RNA-Sc 六问稿压缩为主文不超过 3,500 词、摘要 100–150 词、最多 6 个 display items 的投稿结构。完整数字、solver 消融、撤回结果和证据溯源进入 Supplementary Information，RNS 与 NOT-BELL 作为 Extended Data 更合适。

## 1. 编辑定位

主文的对象是机器学习读者，RNA 是受控实验场。主张集中在一个机制上：

> **Observed transfer is the product of knowledge supply and readout access, while the evaluation protocol controls which part of that product becomes visible.**

这句话由三个层次支持：

1. 同配方 RNA-Sc 家族内的规模、切分、初始化、语料和预算干预提供受控证据。
2. family、structure、random 三个下游通道显示供给和读出门的不同响应。
3. RiNALMo 和 NucleicBERT 的 COV 只作为观察性跨模型锚点，不承担架构或语料的因果归因。

文章避免把结论写成所有语言模型或所有生物域的普遍定律。可迁移性写成“在受控 RNA 家族内跨任务复现，并在外部模型观察中获得方向性支持”。

## 2. 标题与摘要

### 推荐标题

**Knowledge supply and readout access govern transfer in RNA language models**

### 备选标题

- **Protocol, corpus and readout gates shape transfer in RNA language models**
- **Evaluating transfer through protocol, corpus and readout gates in RNA language models**

### Abstract（130 words，待最终 650M 状态复核）

Scaling scores are often treated as direct measures of learned knowledge, although they also reflect family overlap and downstream readout. We trained a controlled family of RNA language models and evaluated them on family-isolated and random splits with initialization controls, classical sequence baselines and structural interventions. A k-mer model reproduced a +0.355 random-minus-family gap, whereas initialization controls explained only 11–18% of that gap. Pretraining nevertheless produced a partner-dependent probability response of +0.096, although partner-dependent readouts stalled near 0.64 while a Partner-Oracle reached 0.998. Corpus composition and training budget changed family and structural transfer in different ways. These results show that benchmark protocol and readout access are part of the measured transfer phenomenon, so parameter count alone does not identify transferable knowledge.

摘要保留六个数字信息。650M 新训练种子、尚未固化的重测值和跨模型归因不进入摘要。

## 3. 主文结构与字数合同

| 部分 | 目标字数 | 关键任务 |
|---|---:|---|
| Introduction | 400–450 | 说明 benchmark 分数为何不能直接代表知识，提出 supply × readout × protocol |
| Results Q1–Q2 | 450–550 | 规模曲线与 learned-weight exclusion，Fig. 1 |
| Results Q3 | 350–450 | family/random 双世界与组成归因，Fig. 2 |
| Results Q4 | 350–450 | 磨蚀、层位和去 rRNA 干预，Fig. 3 |
| Results Q5 | 550–650 | COV、Oracle、matched prior 与 solver，Fig. 4 |
| Results Q6 | 400–500 | 预算、语料和三通道交互，Fig. 5 |
| Cross-cutting boundary | 150–200 | RNS 与 NOT-BELL，Fig. 6 |
| Discussion | 300–400 | 机制抽象、可迁移边界和实践含义 |

主文总量控制在 3,200–3,500 词。Methods、参考文献和图注单独计入投稿文件，详细实验表和完整数字登记表放补充材料。

## 4. Introduction 写作骨架

Introduction 不使用单独标题，按四段推进。

### 段 1：问题

Scaling 曲线和 benchmark 分数通常被当作模型学到的知识，但同一分数会同时受到数据暴露、切分相似性和下游读出能力影响。RNA 语言模型提供了一个可控场景，因为家族相似性、组成信号和结构读出可以分别操纵。

### 段 2：缺口

现有 RNA benchmark 能比较模型，却难以把学习到的权重结构、家族级真泛化、语料供给和读出访问分开。随机切分尤其可能把家族相似性兑现成看似强的 scaling 红利。

### 段 3：设计

我们训练同配方的 1M–650M RNA-Sc 家族，在 family-isolated 和 random 两个世界中比较，并加入 randinit、moment-matched、经典组成基线、语料替换、预算×尺度干预和结构读出链。

### 段 4：主结果和贡献

本文显示 random 红利主要是协议兑现的组成记忆，真实权重学习存在但家族级增量有限，结构知识存在而线性读出受 partner finding 限制，供给端由语料×预算×尺度交互门控。贡献是把 protocol、supply 和 readout 放入同一可检验框架。

## 5. Results 小节合同

Results 使用 topical subheadings，每节首句直接提出问题，末句逼出下一节。

### 5.1 Scale gains are bounded and require learned weight structure

回答 Q1–Q2。若统一 split 资产可获得，最终版再给六档、三训练种子的 family F1 曲线。当前低尺度 adjudicated 结果来自原始 split，新 300M/650M 端点来自 recovered split，因此高尺度只能作为 split-qualified extension，与旧六档曲线分 cohort 展示。旧高尺度数值只能作为单种子扩展放入 Extended Data，不能进入标题、摘要或统一六档 headline。只写“迁移随规模增加但有界且非单调”，10M 谷限定为均值级现象。段尾提出 Q3，说明 learned-weight effect 尚未区分组成读取。

### 5.2 Random-split scaling is largely composition-level memory

回答 Q3。并列 random/family 曲线、k-mer gap 和 LightGBM family baseline。用三角归因说明 k-mer 吃掉大部分 random 红利，而初始化对照只解释其中一小部分。段尾提出 Q4，说明剩余信号需要定位到层位和训练时间。

### 5.3 Corpus-channel occupancy changes where transfer is readable

回答 Q4。把 10M 时间轴、层×规模图和去 rRNA 干预合并成一条证据链。允许写“去 rRNA 后 650M 浅层回移消失”，把容量重分配解释保留为限定性事后假说。段尾提出 Q5，说明层位变化不能决定结构知识是否存在。

### 5.4 Structural knowledge is present but partner finding limits readout

回答 Q5。面板顺序固定为 trigram floor → COV−CTRL → readout wall → Partner-Oracle → prior-corrected pair probe → solver ladder。COV +0.096、Oracle 0.998、matched-prior 净 +0.030 负责证明知识存在，v3→v8 负责证明改变读出可以回收一部分信号。solver 定位为分离 supply gate 和 readout gate 的实验仪器，v7 不写成跨模型 SOTA。

### 5.5 Corpus, budget and scale gate different transfer channels

回答 Q6。用预算×尺度三通道图和语料替换衰减图说明 family、structure、random 的符号和幅度不同。30M、100M、300M、650M 的重复测量不确定性直接画出，300M 不写成确定方向。段尾回到唯一整合主张，说明参数量不能脱离供给和读出解释迁移。

### 5.6 Cross-cutting diagnostics delimit the mechanism

RNS 和 NOT-BELL 在主文只用一段收束。RNS 说明表征组织质量不能替代下游效用，NOT-BELL 说明蛋白域的信心钟形不能无条件移植到 RNA。完整曲线放 Extended Data，撤回的 RNS 分箱结果和未完成 split 分析只留在 provenance。

## 6. Discussion 压缩骨架

Discussion 不拆小标题，只写三段。

第一段把六问收束为 supply × readout × protocol。规模改变可供知识的容量，语料和预算决定供给位点，切分和读出头决定哪些知识变成可见效用。

第二段讨论机器学习含义。绝对 benchmark 分数是门控后的观测量，random split 可以放大组成记忆，线性 probe 可以低估联合条件知识。求解器结果说明读出设计可以改变结论，但当前 solver 仍限于单一 RNA 家族和 test150 协议。

第三段写边界和实践顺序。外部模型是观察性锚点，跨架构普遍性尚未确证，650M 新训练种子尚未收口。实践上先选语料配方和预算位，再固定评测协议和读出器，最后比较参数量。

## 7. Supplementary Information 分工

- 六问各自的完整数字、逐种子表和统计定义。
- 完整 solver 组件消融、threshold、hard-negative、crossing-allowed 和 validation 细节。
- P2.8 读出位置、P2.9 INLP、P2.10 probe discipline。
- 外部 COV、rfamcap、MLI、attention 和 saliency。
- RNS 全轴诊断、NOT-BELL 的完整采样域、历史值 provenance。
- 650M@5.9B 未固化重测、650M random terminal 缺口、marscorpus/rnacentral 未完成登记。
- 代码、配置、manifest、数字登记表和可复现实验入口。

## 8. Article 投稿前检查

- 主文正文控制在 3,500 词以内，摘要 100–150 词，display items 不超过 6 个。建议使用 5 张结果主图，加 1 张可选的供给×读出×协议机制总图。
- Introduction、Results、Discussion、Methods 的结构符合 Article 要求。Results 和 Methods 使用 topical subheadings，Discussion 不拆小标题。
- 六张图在正文中按 Fig. 1–6 顺序引用，至少 300 dpi，图注写清中心值、误差棒、样本量和统计检验。
- 首次出现时定义 family-level split、COV、Partner-Oracle、matched prior、pair-F1 和 RNS。
- 不在标题和摘要中使用 RNS、NOT-BELL、finite-channel、SOTA 等局部术语。
- 所有单种子结果不画伪误差棒，所有 withdrawn 或 unresolved 结果显式降级。
- 参考文献最终转换为数字引用格式，并为长文条目补充文献标题。
- 数据、代码和逐步协议保持可公开复核，外部模型结论标为 observational。
