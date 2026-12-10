# Tasks — RNA 语言模型迁移学习测评（机理篇）执行手册

> v2026.11.24｜配套 `spec.md`（六问因果链 Q1–Q6）。本文件是唯一执行清单。
> 历史执行台账：备份根 `delta_20261014/交接文档_20261014/02_TASKS_任务分解.md`（v3.27，工程完成记录，保留只读）。本文件按**科学证据增益**重排优先级，不复述工程台账。
> 状态图例：[ ] 未开始 · [~] 进行中 · [x] 完成（附证据）· [!] 受阻。
> 总纪律：**先补证据，再写结论；规划不得写成完成；叙事需要不得替代统计与对照。**
> 补充实验登记入口（2026-12-07）：`补充实验执行总表_20261207.md`——先登记后运行、test 只评一次、失败关闭；29874 可执行、最终产物落 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/` 使 29375 可读；每任务代码确认后上传 GitHub；未经登记不得启动。

## 依赖总图

```
P0 证据对账（无GPU）──→ P1 叙事重构（写作）──→ P4 成稿发布
        │                      ↑
        └──→ P2 低成本补证（分析/已有权重）──┘
                     │（仅当P2留下主张级缺口）
                     └──→ P3 条件触发新训练（需授权+预注册）
```

---

## P0 证据对账与状态冻结（无 GPU，最高优先）

### T-P0.1 项目边界落盘 [x]
- 本地交接已重建为测评项目；APE/RIPE 全套归档至 `历史版本/2026-11-24_APE_RIPE解法篇_独立项目归档/`（2026-11-24）。
- 【意义】防止三项目叙事再混淆（spec §0）。【验收】现行文档 grep 无 RIPE 主线关联。

### T-P0.2 主表重生成与口径统一 [x]（2026-11-25，对账_P0_20261125/）
- 从备份根 `eval_evidence_logs/eval/probe_results.jsonl` + `evidence/s1_final_verdict.json` 重生成六档主表、Δ 表、预算析因表、语料臂表、结构预算矩阵。
- **必须裁决的两处口径差**：
  1. 三种子 std：DRAFT/OUTLINE 用 `s1_seed_table.json`（0.0131/0.0173/0.0162/0.0147），`s1_final_verdict.json` 给 0.0107/0.0141/0.0132/0.0120——确认两文件协议版本，主文统一其一并注明；
  2. 650M@5.9B：单种子终值 0.3747（factorial_verdict）vs 探针种子重测 0.4491±0.015（3 种子，10-12 修正）——主文 headline 用哪个口径必须显式声明，另一口径入附录；"650M@5.9B > 300M@5.9B" 仅在重测口径下成立（3/3 种子），单种子口径下是反转的，不得混写。
- 【意义】Q1/Q6 的所有数字主张必须单一口径可复算。【验收】每张主表附生成脚本+输入文件哈希；口径差登记表入 `current_progress.md`。【失败降级】原始文件缺失则显式标"未复核"，不得引用交接表冒充原始证据。
- **裁决结果（p00_adjudication_summary.md A1/A2）**：①std 差异根因=ddof1 vs ddof0，主文统一样本 SD（0.0131/0.0173/0.0162/0.0147）；②析因主表 650M 预算效应用原始终值协议 +1.15pp，"650M>300M@5.9B"用重测口径（0.4491±0.0147 vs 0.3826±0.0159，3/3 probe seeds，Δ+6.65pp）并显式标注探针种子；跨协议 +8.59pp 不得作 headline；重测 30 值账本无原始行（溯源缺口）→ P2.5 重跑固化。复算 31+13 项全一致（p02a/p02c/p02b manifest）。

### T-P0.3 基线增量口径裁决 [x]（2026-11-25，p03_*）
- DRAFT 内并存两套"LM−基线"：vs k-mer logistic（100M +0.007）与 vs 最强基线分档（30M +0.089 / 100M +0.163，来自 `classical_baselines_extra.json`，注意 100M 0.3394−0.1760=0.1634 是三种子均值口径，而 0.170 是 s17 单种子 pooled 口径）。
- 【意义】Q3 的"贴地板"程度取决于基线与口径；混用会被审稿人一击致命。【验收】统一为"同切分同协议同种子口径的 LM−最强基线"主表，旧口径全部标注或移附录。
- **裁决结果（p00 A3）**：主表=mean-pool LM−LightGBM s17（基线仅 s17 显式标注）：−0.0110/−0.0225/+0.0891/+0.1634/+0.1685/+0.1872；严格同种子列（对 CNN 三种子）：+0.0061/−0.0054/+0.1062/+0.1804；balanced s17 口径 100M LM 0.1696<LightGBM 0.1760（−0.0064）并列呈现。Q3"贴地板"精确化为协议依赖：mean-pool 三种子 30M+ 正增量，balanced 单种子 100M 仍负。

### T-P0.4 未完成臂与远端状态登记 [x]（2026-11-25，p04_*）
- 备份 `status.md`（10-14）：marscorpus 100M/300M、rnacentral 100M/300M 标 RUNNING；rnacentral 三臂无 ckpt；账本中**无 mars/rnacentral 探针行**——登记为"未收口，不得主张三语料谱"。
- rfamcap 双臂已 DONE 且探针在账本（30M 0.2880@L7 / 100M 0.3448@L18 family；100M 0.5924@L20 structure）——收口数字写入 `current_progress.md`，**结构 +0.34pp 不足以解释 +0.10 跨模型差距**的判读入 spec 黑名单。
- 远端只读核查（2026-11-24）：`/root/rna-sc/runs/` 仅 7 个主臂目录；完整 38 run 权重在备份根 `runs_final2_ckpt/runs/`；远端 GPU 被其他课题占用。后续复测以备份权重为准，不假定远端旧路径可用。
- 【意义】诚实边界是叙事可信度的前提。【验收】未完成清单+权重位置+可复测性三列入档。
- **2026-11-25 复核更新**：mars 100M 留 4 ckpt（最新 0.4B nt）/300M 留 2 ckpt（最新 0.2B nt）可复测中期点、30M 目录空；rnacentral 三臂全空。rfamcap 双臂各 2 ckpt（0.2B/1.9B）；**11-24 的 family +1.85pp@100M 系跨预算混算（rfamcap@0.2B vs main@1.9B），iso-budget 终值裁决为 30M +4.14pp/100M +0.34pp**（p00 B1）；rfamcap 100M 结构探针无 ckpt_nt 字段口径未明→P2.1。远端 1×RTX5090 余 ~27GB 可供 P2；/teams 余 823G；/home 仅余 8.2G。

### T-P0.5 DRAFT 内部矛盾清单冻结 [x]（2026-11-25，p05_*）
- 逐条登记（P1 执行的输入）：
  1. §4.4 旧审计"structure information is largely NOT yet learned / 四证据汇聚" vs 同节 COV/Oracle/配对探针"知识在、求解器缺"——**后者为终判，前者作废**；
  2. §4.4 保留的 superseded 数字（1M −0.047 等）与修正后数字（+0.007）并存——主文只留修正版，旧版移 provenance 附录；
  3. Abstract 停在多口径混杂状态（~550 词、15+ 数字）——P1.1 重写；
  4. §5.1 finite-channel 证伪后的修订账户应升为 Q6 主结果，不再 buried 在 Discussion；
  5. 假说 M 的 P5b/P4 证伪分支与"三链账户"表述需统一为"链 b 干预支持、定量形式证伪"。
- 【验收】矛盾清单逐条有裁决与落点章节。
- **裁决落盘**：p05_draft_contradictions.md（五条含行号：旧审计 L598–622 作废；superseded L606–608 移 provenance；Abstract 526 词/73 数字 token；finite-channel L981–997 升格 Q6；假说 M 统一 post-hoc grade-B）+ p05_blacklist_hits.md（10 精确+8 变体命中，P1 清零复核用）。新发现：配对 AUC 100M=0.9397（DRAFT 0.938 勘误）；random 650M −1.85pp 为 5B midpoint（pending 终值）；结构预算第四点 650M +0.84pp（全正非单调）。

---

## P1 叙事重构（写作，依赖 P0）

### T-P1.1 摘要与引言重写为六问链 [x]（2026-11-25，论文重写_P1_20261125/sections/sec0–sec2；摘要 150 词 6 数字）
- 摘要 ≤250 词，单一主线：规模红利多为协议记忆 → 真知识存在但受供给/读出双重门控 → 实践含义。数字 ≤6 个，全部来自 P0 统一口径。
- 引言动机四点保留（D10），但贡献列表改为六问链的五个判决性发现（Q2 排除、Q3 三角、Q4 P1 干预、Q5 读出链、Q6 双通道析因），删除按 H 编号平铺的写法。
- 【意义】读者 30 秒内抓住"一个问题、一条链、一个实践含义"。【验收】摘要每句能指回 spec §2 某一问；引言末段给出链式 roadmap。

### T-P1.2 结果章节按 Q1–Q6 重排 [x]（2026-11-25，sec41–sec47，首三句/末两句合同逐节校验）
- 映射：Q1←§4.1+4.2；Q2←§4.2；Q3←§4.7+4.12；Q4←§4.3+4.6+P1；Q5←§4.4（重写）；Q6←§4.5+4.1 预算段+5.1（升格）；横切←§4.8+4.9。
- 每节首段固定三句：本节回答哪问 / 判决实验是什么 / 现象一句话。每节末段固定两句：逼出下一问 / 本节不能证明什么。
- 【意义】承上启下显式化，环环相扣可检查。【验收】相邻节之间存在显式"上一问答案→下一问"连接句；无孤立发现段。

### T-P1.3 结构故事统一与负结果纪律 [x]（2026-11-25，sec45 统一"知识在、求解器缺"；五负结果各配机制解释；组装稿黑名单检索门通过，仅 provenance 显式作废注记保留旧值）
- §4.4 重写为单一终判叙事：组成地板 → COV 前向证据 → 读出墙 → Oracle → 匹配先验净增量 → "缺求解器"。旧"零增益/未学到"表述全部删除或标作废。
- NOT-BELL、P5b、P4、finite-channel、saliency 五处负结果各配机制解释与边界（D3）。
- 假说 M 全文统一标注"post-hoc, grade-B, 链 b 干预支持 / 定量形式证伪"。
- 【验收】全文检索"not yet learned / zero-gain / 机制已证明"类表述清零（除显式作废注记）。

### T-P1.4 Limitations 缺口诚实化 [x]（2026-11-25，sec6 逐条覆盖黑名单+两项待固化）
- 必含：B3 组成不可分；外部语料双向黑箱；rfamcap 结构 +0.34pp 不支持 +0.10 归因；mars/rnacentral 未收口；单种子档；10M 谷均值级；epoch 覆盖差；rRNA 偏置（de-rRNA 已全存活）；mean-pool 轴仅相对结论。
- 【验收】spec §4 黑名单逐条在 Limitations 或正文限定语中有落点。

### T-P1.5 图表合同执行 [x]（2026-11-25，figs_v6/ canonical 六图：fig1_q1q2_transfer_controls/fig2_q3_dualworld/fig3_q4/fig4_q5_readout_chain/fig5_q6_supply/fig6_crosscut，各附脚本+sha256+png/pdf；重复版本移 alternates/；Fig.5 含三通道预算响应并置）
- 按 spec §6 出 Fig.1–6 终版；每图图注第一句=所回答的问题。
- 新增整合图（Fig.5 右面板候选）：family/structure/random 三通道对预算的响应并置——这是全文最强整合证据，必须一眼可读。
- 【验收】无表外实验入图；旧 figs_v1/figs_v5_r2 中被取代版本移附录或不入主文。

---

## P2 低成本补证（分析/已有权重，无需新训练；依赖 P0）

### T-P2.1 rfamcap 结构通道补档 [x]（2026-11-26，results/P2_1/，105 层行；旧 0.5924@L20 两 ckpt 均不重现→撤回，新终预算结构效应 30M +1.77pp/100M +0.14pp，randinit 对照在位；paired-F1 与真 macro-F1 分列）
- 备份权重在 `runs_final2_ckpt/runs/`（30M/100M rfamcap，各 0.2B/1.9B 两 ckpt）；30M 结构探针缺失（账本仅 100M）。补 30M（及 300M 若权重在）结构 probe + randinit 对照。
- **2026-11-25 追加**：100M 既有结构探针（0.5924@L20）账本无 ckpt_nt 字段，0.2B/1.9B 口径未明——两 ckpt 都重跑并显式记录；family 终值口径已裁决为 30M +4.14pp/100M +0.34pp（p00 B1），结构数字须同口径复核。
- 【意义】把"语料杠杆的通道特异性"从单点升级为双尺度：family 通道 +4.14/+0.34pp（终预算）vs 结构通道 +0.34pp@100M（待 ckpt 固化）。【验收】结构预算矩阵扩 rfamcap 列。【不做后果】"语料效应通道特异"仅单尺度，主张降级 E1。

### T-P2.2 RNS×COV 连续相关 [x]（2026-11-26，results/P2_2/：逐序列 ρ=−0.2966 CI[−0.4732,−0.1128] n=108；source ρ=−0.80 n=5 描述；RNS 不作强结构代理）
- 按序列/家族聚合 RNS@10 与 COV−CTRL，对标蛋白 RNS–TMscore −0.70。
- 【意义】横切诊断闭环：表征组织与前向结构知识是否相关，决定 RNS 能否作结构可靠性代理。【验收】Spearman+散点入 evidence。

### T-P2.3 外部模型前向共变 [x]（2026-11-26，results/P2_3/：micro +0.1134/mega +0.1998/giga +0.2477/NB +0.0108，randinit≈0；RNA-FM 权重缺失登记；sanity300 协议等价逐位验证通过、硬件残差 3.9e-5 容差 1e-4 放行，results/sanity300/）
- RiNALMo 三档 + RNA-FM + NB 的 COV−CTRL（协议同 Q5，randinit 对照）。
- 【意义】"读出墙跨模型"主张的互证；NB 电池组已部分覆盖（MLI），COV 口径补齐。【验收】跨模型 COV 表。【不做后果】Q5 结论限定自训家族。

### T-P2.4 RNS 分箱控长度分层 [!]→**终裁不做**（2026-11-26，split_final_adjudication.md：原 split 不可恢复，重建簇拓扑变化致 train 泄漏；旧 +18%/+29% 因脚本缺陷撤回为历史参照，轴依赖机制未裁决）
- 【意义】轴依赖警示（+18%/+29% 反向）的机制裁决：组成通道 vs "长而常见"。【验收】控长度后方向是否翻转的判决表。

### T-P2.5 650M@5.9B 重测口径固化 [!]→**终裁不做**（2026-11-26：原 split 不可恢复无法重跑补行；重测值降"交接记录引用、未复核"移附录；主文 650M 预算效应=原始终值 +1.15pp 单种子 E1）
- 将 10-12 探针种子重测（0.4491±0.0147）的协议、种子、样本量写入 methods 与 evidence，与 factorial_verdict 单种子值的关系显式化（P0.2 的执行面）。
- **2026-11-25 追加（溯源缺口）**：重测 30 个 seed×layer 值在 probe_results_b59_family.jsonl 中无原始行（30/30 MISSING，p02b）——必须用备份 650M/300M_b59 权重按原协议（8k/4k、probe seeds 29/43/61、层窗 300M L19–23/650M L23–27）重跑并补账本行；完成前"650M>300M@5.9B"标"重测协议待固化"。
- 【意义】Q6 的"预算助欠训尺度"主张在最大尺度上的稳健性证据。【验收】重测协议可复算；主文口径单一。

### T-P2.8 结构读出位置实验 [x]（2026-11-27，results/P2_8/p2_8_report.md：读出位置影响绝对可读性但预训练特异净增量小、旋转对照不塌缩→排除"墙是位置伪影"，强化 Q5；per-token 口径非 pair-level 直接复现）
- 保住主张：Q5"配对知识在、缺配对求解器"。检验 ~0.64 读出墙是否为**读出位置**伪影（我们此前只换读出头，未换读出位置）。
- 设计：RNA-Sc-650M/100M+randinit17；同 bpRNA 配对任务同切分；读出位置 {resid_post, attn_query, attn_key, ffn_up/gate}（model.py 加 forward hook 捕获，评测 instrumentation 非结构创新）；线性探针训到收敛；度量=配对位点位置 F1+pair AUC（扣匹配先验 0.922）；对照=randinit+随机旋转方向。
- 判据：Q/K 显著破墙→"墙部分在读出位置"（正结果）；仍撞墙→确认墙在伙伴寻找求解器（强化原主张）。两结果都可写。
- 【验收】读出位置×净增量判决表+对照在位。【降级】若 hook 不可行则限残差流口径并标注。

### T-P2.9 线性擦除因果实验 [x]（2026-11-27，results/P2_9/p2_9_report.md：擦除配对方向 MLM 仅升+0.003、INLP 12 轮 AUC 仍 0.64 擦除不完全→按预注册降级"擦除不完全、因果信号弱、判决受限"E1；未复现论文深层致损，不新增强主张）
- 保住主张：Q4 信号位置/可用、Q5 知识因果可用。补"可读 vs 因果可用"因果维度（我们有 COV/P1，无表征擦除检验）。
- 设计：多深度（rel 0.3/0.5/0.7/0.9）INLP 式线性投影擦除可线性读出的家族/结构方向，测 MLM 损失升幅；对照=擦除等量随机方向。比较探针可读深度 vs 擦除致损深度。
- 判据：复现"可读早于因果可用"→读出墙获因果互证；擦除即致损→信息因果可用、墙更可能在求解器。
- 【验收】可读深度 vs 擦除致损深度差距表+随机方向对照。【降级】擦除不收敛则标未定。

### T-P2.12 100M 档重测 + 三档新值替换 [x]（2026-11-28，results/P2_12/p2_12_report.md；四档多种子新表 headline 替换旧单种子，旧值归档 appendix A.9）
- 100M/30M 多种子重测（复用 P2.11 脚本/恢复版 split，权重经服务器1 共享盘本地拷贝 sha256 核验）；四档配对预算效应：30M −5.86±0.91（0/10）、100M −1.65±1.42（1/10）负稳健、650M +3.06±2.68（9/10）正稳健、300M −0.74±4.38（5/10）不确定。跨尺度符号倾向获 3/4 档多种子支持。污染 caveat 必带；DRAFT sec46/sec6/appendix + fig5 口径 + 组会 PPT Q6 页已更新；assert 黑名单 0、无新增 fail。

### T-P2.13 全项目单次测量审计与完善 [x]（2026-11-28，results/P2_13/audit_single_measurement.md；A 级 COV/factorial/外部 COV/rfamcap 30M 已补，rfamcap 100M 缓议）
- 系统排查单训练种子/单探针种子/单运行/单池即出结论项，分 A/B/C（审计清单落盘）。**A 级已补：Q5 COV 多种子（P2_13，650M 0.0937±0.0097/100M 0.0210±0.0036，5/5 正）入稿 sec45；Q6 factorial 四档（P2.12）；外部 COV 多种子（P2_14，micro/mega/giga/NB 全 5/5 正）入稿 sec45；rfamcap 结构 30M 多种子（P2_14，+2.03±0.39pp，5/5 正）入稿 sec46**。**rfamcap 结构 100M 多种子缓议**（效应+0.14pp 噪声内、共享 GPU 成本高，保留单种子 E1，脚本落盘备未来）。B 级（Q1 300M/650M 多训练种子等）显式 E1 限定入 sec6；C 级（S13b/S6/S12/S14）描述性标注。

### T-P2.10 探针纪律审计 [x]（2026-11-27，results/P2_10/p2_10_report.md：收敛纪律确立——旧高分含拟合伪影；旋转对照揭示 per-token 度量判别力有限；非饱和+先验扣除为 Q5 正确口径）
- 审计现有 readout_heads/probe 是否训到收敛；attention 头配对比补随机旋转对照；结构度量统一位置 F1（非饱和）；登记非线性头领先中拟合伪影占比。不新增主张，提升 Q5 可信度。
- 【验收】审计清单+随机旋转对照值。

### T-P2.7 650M random 通道终值补测 [!]→**终裁不做**（2026-11-26：原 split 不可恢复；random 免疫限三尺度终值 E2，650M midpoint 入附录）
- b59_random_delta.json 的 650M −1.85pp 为 5B midpoint（0.6067@L24）对 2B 终值，pending 未收口。用备份 RNA-Sc-650M_s17_b59 权重补 random 切分终值探针（同 eval_matrix 协议）。
- 【意义】random 通道"预算免疫"主张的第四尺度终值支撑。【验收】四尺度 random 预算差全终值口径。【不做后果】免疫主张限定三尺度，650M 标中期点。

### T-P2.6 de-rRNA 分层覆盖新臂 [x]（2026-11-26，results/P2_6/：18/18 run 既有 20k 部分全过，rfamcap +4.49/+0.32、复刻 +8.80/+2.57/+0.70、b59 −5.80/−3.08/+4.17/+1.27pp；8k/4k 小节 PENDING_P2_5）
- rfamcap/语料复刻/b59 臂的 headline 数字补 de-rRNA 重算（红队 E 纪律的扩展面）。
- 【验收】新臂结构性结论均由非 rRNA 家族独立支撑，或显式标注未过。

---

## P3 条件触发新训练（需独立授权 + 预注册；默认不执行）

> 触发原则：仅当 P2 后某条**主文主张**仍缺证据，且该主张值得保留时。先冻结判据/种子/终点/排除规则，再开机。

### T-P3.1 语谱臂补全（mars/rnacentral）[!]（维持不触发）
- 触发条件：主文主张"三语料谱梯度"。当前主张可退为"两语料配方对比（r22 vs RiNALMo 复刻）+ rfamcap 正交点"，则**不触发**。
- 预注册：同 2B 预算同配方；rnacentral 需重建 parquet（备份未含）；判据=语料梯度方向与衰减形态。
- 【失败降级】删除三语料谱表述，保留两配方+正交点。

### T-P3.2 300M/650M 多种子 [~]→**recovered-split extension 运行中**（2026-12-06：原始 split 不可恢复，因此不能把新运行与 1M–100M 原始 split 结果合并为统一六档曲线。应用户要求，300M/650M 的 s29/s43 高尺度接续训练已启动，终点后需完成 recovered-split family probes、split cohort 标记和 provenance 闭合。）
- 触发条件：用户明确要求高尺度三种子扩展。当前目标是形成 split-qualified extension，不把它升级为原始 split 的统一六档因果证据。
- 预注册：3 种子×2 档，斜率 CI 判据沿用 ε=0.03。300M/650M 新臂使用 `release22_split_8080_recovered.parquet`，旧 1M–100M 结果使用原始 split。
- 【失败降级】若终点或 provenance 未闭合，正文只保留 1M–100M 原始 split E3 趋势，并将高尺度结果标为未完成或 split-qualified 描述性扩展。

### T-P3.3 跨模型结构差距归因臂 [!]
- 触发条件：必须解释 +0.10 结构差距。设计：本架构 × RiNALMo 曝光制度（多 epoch 36M 序列）臂，分离"语料配方 vs 曝光制度"。rfamcap 已排除"纯 Rfam 富集"解释。
- 【失败降级】+0.10 保持"联合 corpus-architecture-recipe 效应，语料为首要嫌疑但未隔离"（现行诚实表述）。

---

## P4 成稿与发布（依赖 P1+P2）

### T-P4.1 写作纪律门重跑 [ ]
- D1–D11 逐条过（受控仅自训/外部观察性/负结果配机制/引用核验/claim 措辞/系统化定位/REDIAL 分界/四点动机/三篇移植引用）。
- [id-verify] 全链关闭确认（14 条核验 12 处修正已在 10-06 版完成，重跑确认）。
- 数字逐位核对：主文每个数字 → evidence JSON 路径 → 账本行，程序化断言（redteam_numbers.py 模式）。

### T-P4.2 仓库与数据发布 [ ]
- GitHub `Cunyu-Liu/RNA-scaling` 整理（MIT + 权重/数据清单 + REPRODUCE.md 对齐备份根）；未知项与未收口臂显式列出。

### T-P4.3 arXiv 挂出 [ ]
- 前置：P0 全绿 + P1 全绿 + P2 中主张级项全绿 + P4.1 全绿。
- 【意义】完整核心实验预印本，非占位。

---

## 停止 / 转向规则（全局）

1. P0 口径裁决失败（原始文件不可复算）→ 该数字降为"交接记录引用，未复核"，不得作 headline。
2. Q3 基线口径统一后若 LM−最强基线全档 ≤0 → "真泛化贴地板"升为更强主张，但 Q1 的"真实信号"必须同步限定为"对照排除意义上的真实"。
3. Q5 任一对照（CTRL/randinit/匹配先验）被推翻 → 撤回"知识在"主张，回到"结构信号未定"，不得用 Oracle 单独撑。
4. Q6 析因任一臂复算不符 → 冻结该臂主张，重跑优先于写作。
5. 任何负结果不得用"故事需要"删除；改故事不改数据。
6. 新实验未过预注册与授权 → 不启动；远端只读，不改动其他课题进程。

## 里程碑硬验收

| 节点 | 硬验收 |
|---|---|
| P0 收口 | 主表重生成+口径裁决+矛盾清单+未完成登记 四件全落盘 |
| P1 收口 | 摘要/结果章/结构故事/Limitations/图表 五件按六问链重写，检索门全过 |
| P2 收口 | 主张级缺口清零或显式降级；非主张级缺口登记二期 |
| P4 收口 | D1–D11 + 数字断言 + id-verify 全绿 → arXiv |
### T-P2.15 配对求解器对照+提出求解器 [x]（2026-11-30，results/P2_15_solver/；S0线性0.020/S1贪心0.184/S2 DP0.417/S4提出0.417/Oracle1.0；fig4d+sec45+PPT11页；方法学贡献）
### T-P2.16 1T random/mommatch 对照 [x]（2026-11-30，1T不可行~2–4TB；fig1c随机梯度0.10→0.21<<预训练0.363；PPT6页；大尺度随机run受共享GPU限，用现有randinit梯度+外推回答）
### T-P2.17 结构/random 通道重复测 [x]（2026-12-04，8/8 完成；结构 +0.40±0.60/+2.60±1.41/+4.30±2.05/+3.08±3.13pp，random −4.03±0.28/−2.67±1.16/+3.85±1.11/+5.75±1.45pp；fig8+sec46+discussion 入稿）
### T-P2.18 300/650 补3训练种子 [~]（2026-12-07：300M s29/s43 与 650M s29 预训练 manifest 均已达标；650M s43 在 29375 运行，约 1.289B/1.900B nt。四 manifest 门+GPU/CPU fallback 校验已复核；finalize_3seed 新增三种子统计自洽、终点 checkpoint 与 PPT 备份/重开验证。**自动链断链登记：远端 probe 由 29874 watcher 自动触发，但本地 finalize 当前无 watcher**——"远端 JSON→本地 finalize_3seed→fig1d+slide19"需人工收口或重建本地 watcher，待用户确认（总表 §9 #1）；产物落共享路径 rna-sc-p2/results/P2_18_3seed/ 使 29375 可读）

### T-P2.19 求解器v2硬掩码消融 [x]（2026-12-03，test150=0.3776<S2 0.417，损召回→软先验关键；证据 solver_v2_test150.json 自 p2_19_fast.log 恢复；full_test 0.3257 为另一口径不可混用）
### T-P2.20 求解器v3提出SOTA [x]（2026-12-03，test150=0.5011；软互补+多层集成+距离先验+阈值DP；fig4d+sec45+PPT11页）
### T-P2.21 求解器v4诊断+COV级联 [x]（2026-12-03，60seq：AUC 0.9493/F1 0.5687/recall 0.5335；级联0.5689≈静态→候选召回是上限；sec45机制段）
### T-P2.22 求解器v5交叉对照 [x]（2026-12-03，150seq：允许交叉0.3671<非交叉DP 0.4951→非交叉先验有益；sec45机制段）
### T-P2.23 求解器v6联合交互打分 [x]（2026-12-04，60seq 诊断 F1 0.5458；欠训练诊断，不与 test150 混比；JointMLP on [h_i,h_j,dist,bases] 验证联合表征机制）
### T-P2.24 求解器v7收敛联合打分 [x]（2026-12-04，900train/100val、难负例、val 早停 ep12/best ep6、val 校准；test150 armA 0.5461/armB 0.5472 > v3 0.5011；fig4d/sec45/PPT11 已入稿）
### T-P2.25 候选召回与 candidate-set ceiling [x]（2026-12-06，K=10 recall 0.8929/Oracle 0.9303/实际 0.5483；all recall 0.9933/实际 0.5471→候选生成不是主要瓶颈；报告+JSON 已入 GitHub）
### T-Q6-LAYER-LOCK layer-lock 重分析 [x]（2026-12-06，八臂+sequence bootstrap CI 完成；30M 负效应稳健、100M 不确定、300M 层选择敏感、650M 正趋势探索；paired_summary+report 已入 GitHub）
### T-P2.26 求解器v8决策校准 SOTA [x]（2026-12-06，validation-only 温度+长度/距离阈值；val F1 0.3435→0.3563，test150 K10 0.5471→0.5668，all 0.5730；fig4d/sec45/discussion/PPT11 已更新）
### T-NARRATIVE 求解器机制回扣叙事 [x]（2026-12-03，sec45设计→证据段+discussion两道门仪器段+PPT11右栏+论文/SOLVER_MECHANISM_20261203.md映射表；查新NOVELTY_SURVEY无重复）
### T-BACKUP 备份迁移与本地删除 [x]（2026-12-03，服务器等价核验后删本地03目录释放94GB；csv溯源重锚backup_mirror；assert=2既有豁免/黑名单0；规则：新引用一律backup:/project:前缀）
### T-PIPELINE 3seed训练接力修复 [x]（2026-12-05，去重s29、650M双种子双机部署、断点续训驱动、p2_17 rmtree修复；删除旧 PID 绑定触发，改 `run_p218_when_ready.sh` 四 manifest 终值门+5次重试，29874 PID 1744356；本地 watcher 继续同步 finalize）
### T-EFG efg归档consolidation [~]（2026-12-07：Phase A 120/120；gapfill 147/165 完成，18 个真实缺源待备份盘重新挂载；服务器 63 个同大小候选跨文件名 SHA256 均不匹配。Phase C 未全绿，Phase D 与本地删除继续禁止）
### T-P2.27 求解器v9 listwise结构化决策 [x] v2已完成（2026-12-09，pass=FALSE）：**listwise 未胜 pointwise**（Δ_lp −0.0106 CI[−0.0266,+0.0040]，种子胜 1/3，十闸五败）；listwise 胜 v8（Δ_lv8 +0.0213 CI[+0.0053,+0.0375]）但**cross-fit pointwise 臂最强**（test150 均值 F1 0.5987±0.0275，3 种子，> v8 0.5668）→ 新 SOTA 候选，须独立预注册验证（P2.31）后方可主张，本轮不更新 SOTA/PPT。**[P2.31 修正，2026-12-09]** 机制读数"增益来自 cross-fitting 去偏"**已被 P2.31 2×2 析因否证**（Δ_pool=−0.008 CI 跨 0；in-sample 同配方重训同样 ~0.61）；真正稳健增益是 **v9 学生训练协议**（v7/v9 均收敛，"收敛"非差异点；核查 p2_24：v7 在真配对+3 挖掘硬负例上 pair-BCE，v9 在 full v7 老师 top-10 候选池上 pool-BCE＝按推理分布训练决策头，另表征/划分亦异；主因待 P2.32 训练目标归因），四臂均 ~0.60–0.61>v8，最佳 B insample_ext 0.6117±0.0105。回扣 P2.25"瓶颈在决策层"：决策头应按推理候选池分布训练。详见总表 §4.2、current_progress §3.30。五产物 sha256 本地==远端共享路径；分析报告 623 校验全过，已纠正"全池直出 F1 误标 Oracle"与 macro/micro 召回口径（macro eligible recall 0.8929/Oracle 0.9303 与 P2.25 逐位吻合）。结果 `results/P2_27_solver_v9_v2/`；总表 §2.2。（历史：2026-12-08 修订预注册 v2 已冻结、脚本在位、**本地 smoke 通过**，已在 29874 运行；远端暂无最终科学结果，不得写成完成或 SOTA。v2 要点：train900 top-10 池 **3-fold cross-fitting**（fold=idx%3，每折老师用其余 600 条按 v7 配方训 6 epochs、种子 2710+k、不触 val/test），val/test 池用冻结 full v7；两臂同跳过集合并落盘计数；**3 初始化种子 {2701,2702,2703}** 严格配对；v8 式 validation-only 校准，**温度网格扩展 {0.25,0.5,0.75,1.0,1.5,2.0,4.0,8.0}** 并报边界命中；**复用 P2.28 hidden_cache**（只读，encoder sha256 三方校验）；6 模型 freeze 后 test150 每模型恰评一次；pass 六条含 **Δ_lp/Δ_lv8 paired sequence-bootstrap CI 下界>0**、对 pointwise/v8 均≥+0.01、precision/recall≥对照−0.02、≥2/3 种子占优；v8 参照读 P2.28 冻结 predictions 不重评。预注册 `补证_P2_20261125/prereg/P2_27_solver_v9_listwise_v2.md`、脚本 `staging/p2_27_solver_v9_listwise_v2.py`；smoke 含四道 fail-closed 闸自检；**预期输出 `results/P2_27_solver_v9_v2/`**（solver_v9_listwise_v2.json/predictions.jsonl/teacher_fold{0,1,2}.pt/6 学生 ckpt/candidate_pools.json/freeze_manifest.json/provenance.json）。2026-12-07 九项审计问题见总表 §2.1（历史，已逐项修订）；旧 runner PID 2767227/watcher PID 2768690 已停止，v2 远端 runner 已部署（Python PID 3325402）。详见总表 §2）

### T-P2.28 统一solver benchmark与消融 [x]（**已完成并验证**：2026-12-08 29874 正式运行完成，S1 erratum 确定性纠正，独立校验全门 PASS；GitHub 已推送（115445b））
- 审计发现：既有阶梯口径不齐——S0/S1 在全测试集、S2/S4 在 te[:200]、v3/v7/v8 在 test150；S2 0.417 未在 test150 重跑；v3"距离先验"不是相对 S2 的差分组件（S2 已含学习距离嵌入）；v3 阈值扫描几乎无增益；缺 v3 去软互补/去集成等同 test150 消融；fig4d 把 ~0.64 paired-position F1 与 pair-F1 同轴、三种 Oracle 混用。
- 预注册/脚本：`补证_P2_20261125/prereg/P2_28_solver_benchmark.md`（已冻结，镜像 `backup_mirror/code_git_p228_sync/p2/20261208/` 逐字一致；含 2026-12-08 S1 erratum 节）；脚本 `补证_P2_20261125/staging/p2_28_solver_benchmark.py`，runner `backup_mirror/code_git_p228_sync/p2/20261208/run_p2_28.sh`；S1 纠正 `staging/p2_28_correct_s1.py`；校验报告 `staging/p2_28_report.py`。
- 冻结协议：**11 臂**（S0/S1/S2/v2/v3_full/v3−softcomp/v3−multilayer_L15/v3−distance/v3−threshold0/v7冻结/v8冻结，以预注册为准，不含 S4）；bpRNA seed17 **900 train/100 validation/test150**；新训练臂同种子 2801、3 epochs，**validation 选 best epoch 与阈值**；v7/v8 加载既有冻结参数不重训；**全臂冻结（freeze_manifest.json）后 test150 只评一次**，summary 已存在拒绝重跑，cache/freeze manifest 不匹配即失败；v7 复现偏差 >0.01 整体失败。pair-F1+precision/recall+sequence-bootstrap CI。
- smoke：**本地、29874、GitHub 干净克隆三处均通过**（含三道 fail-closed 闸自检）。
- 运行与产物：2026-12-08 29874 启动（PID 3171720）并完成；日志 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs/p2_28_solver_benchmark.log`；远端输出经 sha256 核验拉回本地 `补证_P2_20261125/results/P2_28_solver_benchmark/`（`p2_28_summary.csv`、`summary.json`、`provenance.json`、`predictions.jsonl`、`freeze_manifest.json`、`p2_28_report.md`）。
- **结果（test150 pair-F1，可部署排名）**：v8 **.566825** 第一 > v7 .547111 第二 > v3_full .535125 第三 ≈ S2 .534937（v3−threshold0 .535125、v3−softcomp .534937 并列其间）> v3−distance .521983 > v3−multilayer_L15 .465502 > S1 .376818（纠正后）> v2 .294571；S0 .031726 构造下界、Oracle=1 构造上界，均不入排名。**消融（vs v3_full）**：−multilayer Δ−.0696 CI[−.0938,−.0440]（唯一大而稳健成分）；−distance Δ−.0131 CI[−.0291,+.0032] 跨 0 未确立；−softcomp Δ−.0002≈0 且 S2≡v3−softcomp（逐序列一致）；−threshold0 Δ+0.0000≈0。组件归因修正：早期 v3−S2 +0.084 系异构协议差，不得归因软互补/阈值；校准兑现处在 v8 决策层（+0.0197 vs v7）。
- **S1 erratum**：原 greedy 缺 `j-i>=4` 合法距离 mask→98 非法对；用冻结 checkpoint/cache 确定性重解码纠正为 **.376818**（原 .373550），**未重训、阈值 1.0 不变**，其余 10 臂逐字节不变；`pre_s1_correction` 三件原始备份+全套 sha256/provenance 齐全（provenance.s1_correction）。
- **独立校验**：`p2_28_report.md` 只消费冻结产物，fail-closed 全门 PASS（协议旗标、11 臂×150 序列、逐行指标重算、v8 pred⊆K10、freeze/provenance 哈希一致、S2≡v3−softcomp、v7 复现 Δ−0.0001≤0.01）。
- **呈现与断言（另行完成的呈现轮）**：PPT `交接文档/规模的两道门_组会汇报_20261127.pptx` 第11页已更新（备份 `_before_p228_20261208_155228.pptx`）；论文 sec45_q5.md+numbers.csv、sec5_discussion.md、DRAFT_v2、SOLVER_MECHANISM_20261203.md 已更新；fig4d benchmark 图 `figs_v6/fig4d_solver_benchmark.{png,pdf}`+numbers.csv 已生成；assert 门重跑 708/710 pass、P2.28 相关 20/20 pass（2 fail 为既有遗留 R0430/R0572，与 P2.28 无关）。
- 【意义】求解器阶梯与机制归因已可审计。【验收】全阶梯同切分同口径+消融差分表+断言登记——**已兑现（2026-12-08）**。边界：冻结 650M s17 表征+test150 协议内比较，**不是通用 SOTA**；当前提出求解器仍是 v8。**GitHub 已推送（115445b）**。详见总表 §3/§3.1。

### T-P2.32 求解器训练目标归因（mined-neg vs pool-aware）[x]（**已完成，pass=TRUE，v10 成立**：2026-12-10 29874 运行 49min，独立校验 937 项全过；固定 avg4/seed17/in-sample 池/种子/校准只变目标，M mined-neg 0.5576±0.0245 vs P pool-aware **0.6117±0.0105**，Δ_obj=+0.0541 CI[+0.0396,+0.0699] 下界>0、种子胜 3/3、Δ_Pv8=+0.0449 CI[+0.0289,+0.0621]，六闸全过。**pool-aware 训练目标确认为 v8→0.61 增益因果机制**（决策头按推理候选池分布训练 vs 挖掘负例代理）；P2.31 已排除 cross-fit/网格/收敛。**提出 v10＝pool-aware pointwise JointMLP+avg4 多层集成+非交叉 DP+决策校准**，test150 0.6117（协议内 SOTA>v8 0.5668，非通用结构预测）。PPT 第11页+fig4d_solver_v10+机制文档 P2.32 节已更新（改前备份）；预注册 `prereg/P2_32_objective_attribution.md`、脚本 `staging/p2_32_objective_attribution.py`+`p2_32_report.py`、finalizer `组会PPT_build/finalize_solver_v10.py`；结果 `results/P2_32_objective_attribution/`；总表 §4.4、current_progress §3.31）

### T-P2.29 条件性DP-margin/forward-COV重打分 [ ]（计划未授权，条件触发；2026-12-07 登记）
- 触发条件：修订版 v9 通过，或 T-P2.28 确认剩余 gap 在匹配/评分层；在独立 validation 上预注册后执行，不得用 test150 反复试错。
- 输入：v9 hidden_cache（补编码器 hash 后）+P2.25 同口径候选池；对照=v8 与修订版 v9 胜者。详见总表 §4。

### T-Q2-RAND Q2 random multiseed（650M/1.2B/2.5B×{17,29,43}）[x]（2026-12-10 完成，三档 not_above_reference，Q2 升 E2；见 current_progress §3.36）
- 预注册 `prereg/Q2_random_multiseed.md`（2026-12-06）、脚本 `staging/q2_random_multiseed.py`（2026-12-10 IO 加固+断点续跑，协议不变）；29874 运行中（runner `run_q2_random3_v2.sh`，空闲显存≥12GB 门控）。完成后 sha256 拉回→判据裁决→sec42 入稿。
- 判据：每规模三种子均值 t(2) 95% CI vs 同 runner 重跑的 pretrained 650M s17 参考；CI 上界≤参考=未超过，跨参考=不确定，下界>参考=撤回"预训练不可替代"强表述。结果不得与原始 split 1M–100M 主曲线混合。详见总表 §5。

### T-RECIP Reciprocal zero-repro [ ]（已排队，仅零点复现；adapter 训练臂未授权；2026-12-07 登记）
- `Reciprocal_RNA_LM_20261207/PREREG.md` v1 + `remote_zero_repro.py`/`run_zero_when_ready.sh` 在位；零点=冻结 650M s17 在独立代码库复现 v7/v8/P2.25 口径（K10 池、哈希落盘）。
- 判据：零点在冻结容差内复现且哈希一致→通过，训练臂方可进入预注册确认；不一致→停止全线先修协议。详见总表 §6。

### T-P2.30 balanced/meanpool 2×2探针析因 [ ]（可选，计划未授权，需新预注册；2026-12-07 登记）
- 背景纠正：PPT 结果2图a 的两条线是**同一批 s17 模型的两种探针协议**（输入均为非 pad token 均值池化），Balanced=类别加权 logistic（截断逆频率 cap10、全批 Adam lr0.05 200 步），**不是重采样**；Mean-pool=自然频率无加权、小批 AdamW。Δ 差是捆绑协议效应，不可单归因类别加权。
- 设计草案：类别加权{无,cap10逆频率}×优化协议{全批Adam,小批AdamW}析因，同表征同切分≥3 probe 种子；不做则图a 仅保留文字口径修正（写作轮）。详见总表 §7。
