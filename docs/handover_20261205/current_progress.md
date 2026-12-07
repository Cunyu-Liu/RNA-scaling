# 当前研究进度与证据台账 — RNA-Sc 迁移学习测评

> 2026-11-25（北京时间）。**P0 证据对账已收口**：六路并行复算（对账_P0_20261125/，每表附脚本+sha256），三处口径差已裁决，新发现 rfamcap 跨预算混算等四项已复核落盘（p00_adjudication_summary.md）。远端只读核查：1×RTX5090 余 ~27GB 可供 P2。

## 1. 已核验的核心证据（按六问链）

### Q1 规模阶梯（E3 预注册斜率 / E1 单种子档）
- 六档 family F1：1M 0.1650 / 10M 0.1535 / 30M 0.2651 / 100M 0.3394 / 300M 0.3445 / 650M 0.3632；100M→650M 斜率 0.0293 < ε=0.03；触发斜率 0.142 CI[0.104,0.180]。
- 10M 谷：均值低于 1M（−0.0115），逐种子 s29 −0.040 / s43 −0.008 / s17 +0.013（2/3 负）——**均值级现象**。
- 来源：`evidence/s1_final_verdict.json`、`s1_slope_decision.json`。
- ✅ 口径差已裁决（2026-11-25 P0.2）：std 两版本=ddof1（seed_table）vs ddof0（final_verdict），逐种子值完全相同；**主文统一样本 SD 0.0131/0.0173/0.0162/0.0147**。

### Q2 对照排除（E2）
- trained−randinit +0.059/+0.043/+0.122/+0.169/+0.133/+0.151；trained−mommatch +0.029/+0.048/+0.123/+0.167/+0.146/+0.147（六档）。
- 来源：`evidence/s4_randinit_table.json`、`s5_mommatch_table.json`。

### Q3 泄漏三角（E2）
- Δ 六档 +0.055/+0.337/+0.438/+0.434/+0.416/+0.436；k-mer 自身 Δ+0.355；对照吃 11–18%、k-mer 105%。
- family：✅ P0.3 已裁决（p03_baseline_table）：主表=mean-pool LM−LightGBM s17（基线仅 s17 标注）六档 −0.0110/−0.0225/+0.0891/+0.1634/+0.1685/+0.1872；严格同种子列对 CNN 三种子 +0.0061/−0.0054/+0.1062/+0.1804；balanced s17 口径 100M 0.1696<0.1760（−0.0064）并列呈现。旧 +0.007（对 logistic）与 +0.089/+0.163（对 LightGBM 仅 s17）口径已登记不可混用。
- 来源：`evidence/eval_matrix_v1_delta.json`、`classical_baselines*.json`、`s4x9_leakage_attribution.json`。

### Q4 磨蚀/层迁移/P1 干预（E2/E1）
- 10M 峰 0.2549@0.5B→0.173；c1Mcs 复现（时长驱动）；结构任务无塌陷。
- S12 ρ：−0.478/−0.384/−0.339/−0.222（类级 n=10）。
- P1 去 rRNA：650M 回浅消失，最佳层 L27/rel 1.00，de-rRNA F1 0.4585 全档最高。P5b/P4 证伪。
- 来源：`evidence/s6_*.json`、`s12_linkage_*.json`、`p1_derna_discriminator.json`、`p4_loo_test.json`、`p5_shuffle_threshold.json`。

### Q5 结构读出链（E2）
- COV−CTRL：1M +0.0042 → 650M +0.0957（randinit ≤0.0001）；旧互补对称降 −0.102。
- 读出墙 ~0.64（线性/交互头/top-2 微调同位）；Partner-Oracle 0.998；配对 AUC 0.932/**0.940**/0.952 vs 无模型先验 0.922（净 +0.010/+0.018/+0.030；100M 勘误：pair_probe_v4.json=0.9397，旧写 0.938 作废）。
- 650M 超 trigram 净增量 +0.034~+0.046（TS0/val/ArchiveII 三集复现）。
- NB 电池组：MLI 650M +0.158 AUC 0.743 > NB +0.030；头层位 ALiBi 浅层 vs learned-PE 深层；saliency 负。
- 来源：`evidence/covariation_test*.json`、`readout_heads_*.json`、`pair_probe_v4.json`、`pair_probe_baseline.json`、`nb_full_eval.json`。
- ⚠️ 旧"结构零增益/未学到"表述作废（DRAFT 矛盾清单 P0.5）。

### Q6 供给端（E2，含未达到 E3 的预注册方向判决）
> 本节保留早期单种子裁决作为历史轨迹。正文和实验总表以 P2.12/P2.17 的近原池重复测量为当前口径，30M/100M/300M/650M family 预算差值分别为 −5.86±0.91、−1.65±1.42、−0.74±4.38、+3.06±2.68 pp。
- 预算析因（`factorial_verdict.json`，已核验）：family −5.24/−2.74/+3.76/+1.15pp；Claim-14 boundary_holds=false。
- 结构预算矩阵（`s7_structure_budget_matrix.json`，已核验）：+0.09/+0.85/+1.87pp **三尺度**单调；学习增量 −0.9/+1.1/+2.7pp vs ~1pp 噪声地板。**账本第四点 650M +0.84pp：四尺度全正但非单调**（P0.2c）。
- random 通道预算免疫：+0.65/−0.60/+4.10pp 三尺度终值（`b59_random_delta.json`）；**650M −1.85pp 为 5B midpoint 口径，终值待 P2.7**。
- 三通道裁决（`p5rns_b59_verdict.json`，已核验）：RNS 收紧、P5 non-rRNA +0.109/+0.291/+0.363——finite-channel 强形式证伪。
- 语料复刻臂（`corpus_arm_verdict.json`，已核验）：+7.93/+2.33/+0.63pp 衰减；S8 1.28×→1.40×。
- rw1 三尺度：+0.15（中性）/−0.58/−4.29pp（`h5_rw_multiscale.json`）。
- 时间轴背离：random 30M 0.572→0.614 涨、family 0.34→0.19 降（`eval/random_midpoints_results.jsonl`，12 行）。
- **rfamcap 正交臂（2026-11-25 iso-budget 终值裁决，p00 B1）**：family 30M 0.2880@L8（**+4.14pp**）/100M 0.3297@L13（**+0.34pp**），s17 对 s17 均 1.9B 终值；旧 +1.85pp@100M 系 rfamcap@0.2B 对 main@1.9B 跨预算混算，**撤回**，0.2B 中期点入附录。结构 100M 0.5924@L20（+0.34pp）**ckpt 口径未明**（账本无 ckpt_nt）→P2.1 两 ckpt 重跑。30M 结构探针缺失（P2.1）。
- ✅ 650M@5.9B 双口径已裁决（P0.2b）：析因主表用原始终值协议 +1.15pp；"650M>300M"用重测 0.4491±0.0147 vs 0.3826±0.0159（3/3 probe seeds，Δ+6.65pp）标探针读出稳定性；**重测 30 值账本无原始行（溯源缺口）→P2.5 重跑固化**；跨协议 +8.59pp 不得作 headline。

### 横切
- S13b NOT-BELL（v1 30 点 / v2 36 点，峰 x=1.745 在 NLL 范围外；`s13b_bell.json`）。
- S14 RNS：规模轴 0.172→0.062；跨模型 Spearman −0.60；分箱 +18%/+29% 反向（长度混杂排除）；家族轴 −0.19；RNS×NLL +0.14（`s14_rns*.json`、`s14_bin_*.json`、`s14_rns_cov.json`）。

## 2. 未完成 / 未收口（诚实登记）

| 项 | 状态 | 影响 |
|---|---|---|
| marscorpus 100M/300M 臂 | 账本无探针；100M 留 4 ckpt（最新 0.4B nt）/300M 留 2 ckpt（最新 0.2B nt）可复测中期点；30M 目录空 | 不得主张三语料谱 |
| rnacentral 三臂 | 目录全空（无 ckpt） | 同上；parquet 未备份可重建 |
| rfamcap 30M 结构探针 | 缺失 | 语料通道特异性仅单尺度（P2.1） |
| rfamcap 100M 结构探针 ckpt 口径 | 账本无 ckpt_nt，0.2B/1.9B 未明 | P2.1 两 ckpt 重跑固化 |
| 650M@5.9B 重测溯源 | 30 值无账本原始行 | P2.5 重跑补行前标"待固化" |
| 650M random 终值 | 仅 5B midpoint（−1.85pp） | P2.7 补终值；免疫主张暂限三尺度 |
| 外部模型 COV | 排队未跑 | 读出墙跨模型主张限自训（P2.3） |
| RNS×COV 相关 | 未跑（T3.5.7） | 横切闭环缺口（P2.2） |
| RNS 分箱控长度三臂 | 未跑 | 轴依赖机制未裁决（P2.4） |
| S8 接触涌现时间线 / 注意力直读 | 二期 | 不阻塞主线 |
| S13 fitness / S15 SAE | 二期/未触发 | 不阻塞主线 |
| split 口径勘误（T0.1.1） | 待导师拍板 | 不阻塞训练/写作，方法节按实测口径写 |

## 3. 2026-11-24 远端只读核查

- `/root/rna-sc/runs/`：仅 7 个主臂目录（1M/10M/30M/100M/300M/650M/100M_b59）；完整 38 run 权重在备份根 `runs_final2_ckpt/runs/`。
- `/root/rnaft_restore/`：03/04 项目备份恢复副本（含 04 姊妹篇 spec/tasks）。
- `/root/rnaft/`：姊妹篇微调评测活跃目录；GPU0 占用 ~17GB（其他课题）。未启动/停止/修改任何任务。
- 结论：后续复测以**备份权重**为权威来源；不假定远端旧 `/mnt/cunyuliu/rna-sc` 路径可用。

## 3.5 P2 补证进展（2026-11-26，补证_P2_20261125/p2_adjudication_summary.md）

- [x] P2.1 rfamcap 结构：105 层行+randinit；旧 0.5924@L20 两 ckpt 均不重现→**撤回**；新终预算结构效应 30M +1.77pp/100M +0.14pp（通道特异双尺度 E2）。
- [x] P2.3 外部 COV：micro +0.1134/mega +0.1998/giga +0.2477/NB +0.0108，randinit≈0（观察性锚点）；sanity300 协议等价逐位验证过，硬件残差 3.9e-5 容差 1e-4 放行；RNA-FM 权重缺失登记。
- [x] P2.2 RNS×COV：ρ=−0.2966 CI[−0.4732,−0.1128]（n=108）——弱-中等，RNS 不作强结构代理。
- [x] P2.6 de-rRNA：18/18 run 全过，符号模式全保留。
- [!]→**终裁不做** P2.5/P2.7/P2.4（2026-11-26，split_final_adjudication.md）：原 split 不可精确恢复——重建 dedup 29,012,227 行内容正确（oracle 566,077 全一致），但簇拓扑真实变化（并/拆簇），≥340/219 条旧 train 落入新 family 池=泄漏，不可探针旧 checkpoint。原 member→rep 映射/原聚类/原二进制/日志均缺失，搜索穷尽。降级：650M 重测移附录未复核、主文 +1.15pp 单种子 E1；random 免疫限三尺度；旧分箱 +18%/+29% 撤回、轴依赖未裁决。
- 服务器2（:29874）已就绪可作第二泳道。
- PPT 第 53–58 页已记录 P0/P1/P2 结果（ppt/RNA迁移学习测评_原生重存.pptx，修改前备份在位）；GitHub f61fda0 已推送 P2 预注册+脚本+汇总证据（137 文件）。

## 3.6 借鉴 Hallee&Gleghorn 补证（2026-11-27 批准，预注册已冻结）

辩证结论：受控家族+语料/预算归因（Q6）与家族级真泛化（Q3）是我们护城河（他们用外部 ESMC 零自训）；不搬神经元命名/SAE/22 任务/PPI。真缺三点已立预注册：
- P2.8 结构读出位置（Q/K/FFN vs 残差流）→ 检验 Q5 ~0.64 墙是否读出位置伪影（最高优先）。
- P2.9 线性擦除因果（INLP 擦除可读方向→MLM 损失 vs 随机方向）→ 补 Q4/Q5 因果维度。
- P2.10 探针收敛+随机旋转对照+非饱和度量审计 → 提升 Q5 可信度。
三者用已有权重+bpRNA，不依赖缺失 split。prereg/P2_8/9/10.md。
- [x] P2.8 读出位置（2026-11-27）：绝对可读性 attn_query>残差（650M 0.5835 vs 0.5562），但预训练特异净增量小（最大+0.021 在残差）、旋转对照不塌缩→**排除"墙是读出位置伪影"**，强化 Q5；per-token 度量判别力有限已注记。results/P2_8/p2_8_report.md。
- [x] P2.10 探针纪律审计（2026-11-27）：收敛后分数反低（旧 0.5973/0.6101 含拟合伪影，收敛 0.5562 为准）；旋转对照揭示 per-token 高地板；非饱和+先验扣除为 Q5 正确口径。results/P2_10/p2_10_report.md。
- [x] P2.9 线性擦除因果（2026-11-27）：擦除配对方向 MLM 仅升+0.003、INLP 擦除不完全（AUC 0.64）→降级 E1"擦除不完全、因果弱、判决受限"，弱佐证 Q5；未复现论文深层致损。results/P2_9/p2_9_report.md。

## 3.7 P2.11 家族预算效应多种子重测（2026-11-28，用户质疑触发）

数据恢复成功：重建 29M 序列表 join 原始 cluster_split → 恢复版 split（28.67M 行，98.8% 原始标签）。rna_type 家族任务 650M/300M×2B/5.9B×10 次配对：
- 家族 F1 子样敏感 SD~0.07 → 单种子预算量级在噪声内，不作精确 headline。
- 650M +3.06±2.68pp（9/10 正）符号稳健；300M −0.74±4.38（5/10）不确定，原 +3.76 未复现 → Claim-14 软化。
- 恢复池绝对分高 ~0.06（少量污染 caveat）→ 稳健性探针非精确复现。results/P2_11/p2_11_report.md。

## 3.8 呈现增强与补证整合（2026-11-28，执行提示词_呈现增强与补证整合_20261127.md）

**P2.12 四档家族预算效应多种子重测（任务 H+I2-30M，收口）**：权重经服务器1 /root/rnaft_restore 共享盘本地拷贝（sha256 与备份逐位一致，避开慢速上传）。四档 n=10 配对：30M −5.86±0.91（0/10 正）、100M −1.65±1.42（1/10 正）负稳健；650M +3.06±2.68（9/10 正）正稳健；300M −0.74±4.38（5/10）不确定。跨尺度符号倾向获 3/4 档多种子支持。results/P2_12/p2_12_report.md + budget_effect_paired_4scale.json。

**P2.13 Q5 COV 多种子（任务 I2，收口）**：5 条件种子{17,29,43,61,79}，650M 0.0937±0.0097、100M 0.0210±0.0036，5/5 正，randinit≤0.00014，锚点 seed17 复现（差<1e-4）。results/P2_13/cov_multiseed/。"知识在"获测量不确定度，E2 不变。

**P2.13 单次测量审计（任务 I1，收口）**：results/P2_13/audit_single_measurement.md。A 级已补（COV/factorial）；A 级在飞（P2.14）；B 级显式 E1 限定；C 级描述性标注。

**P2.14 外部 COV + rfamcap 结构多种子（任务 I2）**：外部 COV（RiNALMo micro/mega/giga+NB，5 种子）**完成**——micro 0.1329±0.0250/mega 0.2045±0.0145/giga 0.2561±0.0085/NB 0.0128±0.0018，全 5/5 正，锚点复现，入稿 sec45。rfamcap 结构 **30M 多种子完成**（+2.03±0.39pp，5/5 正，入稿 sec46）；**100M 多种子缓议**（效应+0.14pp 噪声内、共享 GPU 计算成本高，保留单种子 E1，脚本 p2_14_rfamcap_100M_only.py 落盘备未来）。prereg/P2_14.md（含缓议修订）。

**呈现整合（任务 A/B/C/D/F，收口）**：
- 三新图 figs_v6/：fig3b_depth_scale_heatmap（Q4 深度×规模）、fig4b_readout_positions（Q5 读出位置）、fig7_convergence_vs_transfer（收敛 vs 迁移），各 py+png+pdf+sha256，数字三遍核验。
- DRAFT 入稿：sec45 两问修辞+读出位置/探针纪律/擦除段+COV 多种子；sec46 四档新表 headline+收敛句；sec6 四条新 limitation；appendix A.8/A.9 归档；sec41/sec3 收敛与 iso-token 权衡；sec44 Fig.3b。数字登记 sections/*_numbers.csv。
- 质检：assert_numbers registry fail=2（仅既有豁免 5.9B/S13b，无新增）、黑名单 0、覆盖 99.25%、分节源与组装稿逐字节一致。
- 组会 PPT 重建 15 页（build_deck.py 重跑，修改前备份）：Q4 fig3b、Q5 两问+读出位置、fig4b 探针纪律页、Q6 四档新表、fig7 收敛页；文本溢出 audit 0、pptx 全雅黑、pdftotext 数字核验。

## 4. 下一证据门

1. ~~P0：主表重生成 + 口径裁决 + 矛盾清单 + 未完成登记~~ **已收口（2026-11-25，对账_P0_20261125/p00_adjudication_summary.md）**。
2. ~~P1：六问链重写~~ **已收口（2026-11-25）**：组装稿 论文重写_P1_20261125/DRAFT_v2_20261125.md（12170 词），摘要 150 词 6 数字；canonical 六图 figs_v6/（脚本+sha256+png/pdf）；黑名单检索门通过（仅 provenance 显式作废注记）。两处合同修正：meanpool Δ≈0 仅限 1M/10M（30M+ 仍 +0.19~+0.40）；S13b 以 evidence v2 峰 1.7201 为准（v1 1.745 为历史）。
3. P2：rfamcap 结构补档（两 ckpt）、650M 重测固化（补账本行）、650M random 终值、新臂 de-rRNA 分层、RNS×COV、外部 COV、分箱控长度。远端 RTX5090 余 ~27GB；代码 /home/cunyuliu、权重数据 /teams/HoulabData_1788502323/liucunyu/。
4. P3：预注册已冻结（prereg/P3_1_multiseed.md、P3_2_exposure.md）。**旧终裁曾将 P3.1 标为不触发**，原因是原 train split 不可恢复且 recovered split 不可作为等价替代。应用户后续要求，300M/650M s29/s43 高尺度 recovered-split extension 已重新启动。它只能作为 split-qualified cohort，不能与 1M–100M 原始 split 结果合并为统一六档曲线。饱和表述仍限单种子档观察和 1M–100M 三种子档趋势，待终点 probe 与 provenance 闭合后再更新。**P3.2 曝光臂不触发**（C 格估 29–116 天超一月期限，+0.10 保持"联合效应未隔离"诚实表述）。
5. P4：数字断言 513/515+2 豁免、黑名单 0；id-verify CLOSED；D1–D11 六项 fail 已修复待终验；repo_manifest+REPRODUCE+MIT 已推送（5cce907）。**P4 发布门总体 PASS**：D1–D11 终验 11/11、数字 513/515+2 豁免、黑名单 0、图链 6/6 修复、id-verify CLOSED、repo manifest+MIT。**arXiv 就绪包完整**（DRAFT_v2+六图+对账表+链式摘要+溯源），GitHub 24bb232；refs.bib 18/22 TODO 补齐+书目纠错（Rives/Li/GARNET/Papazoglou/Zablocki 等）、19/19 引用闭合重编译过；独立第三遍核验 6/6 PASS。**实际挂出需用户 arXiv 账号+作者信息+4 处 OpenReview 文献确认**。
## 3.9 用户二轮反馈落地（2026-11-30）
- 重复测：家族4尺度×2B/5.9B各10次（P2.11/12）✓；结构/random重复测P2.17排程；300/650补3训练种子P2.18训练中。
- P2.15求解器对照（DP0.417破墙，方法学贡献）✓入稿sec45+PPT11页；P2.16 1T回答✓PPT6页。
- 绘图误差带化（fig1/3c/5）、fig3b越大越深、fig3c折线组、fig2a协议说明、fig4c外部误差带；11图核对全过。
- PPT17页右栏按面板顺序、保留手改；自主管线（训练→p2_18→p2_17；本地sync+finalize）待异步回收。

## 3.10 求解器机制回扣 + 备份迁移收口（2026-12-03）
- **求解器方法学贡献深化**：v3=0.501（test150）是 v7 之前的可比基线；v4 诊断（60seq）pair-AUC 0.9493 vs matching F1 0.5687/recall 0.5335 → 瓶颈=判别→匹配转化（召回）；COV 级联 0.5689≈静态 0.5687（重排不能创造候选）；v5（150seq）允许交叉 0.3671 < 非交叉 DP 0.4951 → 非交叉先验有益。v6 联合交互打分器（JointMLP on [h_i,h_j,dist,bases]）在 29874 训练中，攻召回上限。
- **机制叙事入稿**：sec45 新增"机制驱动设计"段（软互补←COV 概率性前向知识；多层集成←层迁移/分布式擦除；距离先验←匹配先验 AUC 0.922；阈值校准←v4 诊断；非交叉 DP←v5 对照）；discussion 新增"求解器=分离供给/读出两道门的实验仪器"段；PPT 第11页右栏按 S0/S1→S2/S4→V3→诊断→Oracle 顺序重写（用户评论框保留）；报告 论文/SOLVER_MECHANISM_20261203.md 含设计→证据映射表。v4/v5 六数字+discussion 五数字已登记溯源。
- **v2 证据恢复**：solver_v2.json 曾被 full-test 重跑覆盖（0.3257 为 full_test 口径，不可与 test150 阶梯混用）；test150=0.3776 从 p2_19_fast.log 恢复为 solver_v2_test150.json（服务器+本地+GitHub），registry 改指。
- **备份迁移**：本地 /Volumes/orico-disc/…/03_RNA迁移学习_rna-sc（2700 文件 98.19GB）与服务器 /teams/…/sysdisk_moved/rnaft_restore/03_RNA迁移学习_rna-sc 逐条核验等价后**已删除本地副本**（释放约 94GB，盘上其他项目保留）。溯源重锚：sections csv 的 /Volumes 路径统一改 backup: 前缀→本地 backup_mirror（71 个被引用证据文件全在镜像）；assert registry fail=2（既有豁免）、黑名单 0、覆盖回基线。**注意：删盘后曾短暂 89 fail，系 csv 未重指所致，已修复；任何新增证据引用一律用 backup:/project: 前缀，不得再写 /Volumes。**
- **3seed 训练管线（异步）**：300M s29（29375）/s43（29874）收尾中；650M s29（29874，run_650_s29_29874.sh 断点续训重试）已上卡；650M s43（29375，run_continue_29375.sh 等 s29 完成+显存≥16GB 接力）；四 run manifest final_nt≥1900122218 齐后写 ALL_TRAIN_DONE→watcher 自动 p2_18+p2_17。重复 s29（29874 目录名 bug RNA-Sc-_s）已 kill 并改名 ABORTED_dup_300M_s29。p2_17 rmtree 网络盘 bug 已修（ignore_errors）。
- **查新**：论文/NOVELTY_SURVEY_20261203.md——求解器对照+机制驱动设计无重复预印本/已发表工作（Eco-RNA 2610.13106/SAE-RNA/RIBOSPAN 均不同目标）。
- GitHub HEAD 7ca2b56（机制叙事+证据恢复+驱动+修复）。

## 3.11 排障记录与管线状态（2026-12-03 晚）
- **s29 双跑真相**：train_300M_s29.log 曾被两机进程互写（O_APPEND 偏移冲突），29375 进程实际仅 ~250M 而被 kill 的 29874 重复份已 1779M。处置：核验两份 manifest config 完全一致后，拷重复份 1700M ckpt 至正确目录断点续训（RESUME_PROVENANCE.md 落盘），省 ~35h。教训：多机共写同一日志禁止；启动前查目录名变量展开。
- **上传 rc=11 根因**：Mac /usr/bin/rsync=openrsync（协议29）与服务器 rsync 3.1.3 互操作缺陷——不自动创建远端父目录、大文件递归/属性设置易断。修复：efg_upload_v2.py 采用 mac_upload_back 验证过的模式（ssh 预建 mkdir + 单文件 --append 续传、无 -a、复用 master socket、2 流）。验证：61/194 零失败。
- **v6 口径更正**：solver_v6.json 为 te[:60] 诊断子集（F1 0.5458/recall 0.5747/prec 0.5225），不可与 test150 阶梯（v3 0.501）混比；同 60seq 上低于 v4 静态 0.5687（欠训练 400seq×3ep）。已入稿 sec45 并登记。v7（p2_24：900train/100val、难负例、val 早停训到收敛、val 校准阈值、test150 双臂 A 纯联合/B +软互补）部署 29874 等卡。
- 管线：s43 98.6% 收尾→v7 自动上卡；650M s29 在跑（s43 完成后提速）；650M s43 排队 29375；p2_17 已出 30M 2B/5.9B 两档；归档 Phase A 完成（120/120 sha 全过、/root 已清）、Phase B 61/194、mac_upload_back 17/85；编排器待三路汇合→Phase C→人工确认后 Phase D 删本地。
- **s29 续训二次排障（22:5x）**：续训脚本漏 `export RNA_SC_SPLIT_8080=$REC` → sitecustomize.py 把验证流 SPLIT_8080 落到不存在的 /teams 默认路径，1800M 验证点 FileNotFoundError 崩溃。已补导出并重启驱动（重试循环等显存≥9.5GB）。教训：**任何 rna_sc.train 启动脚本必须导出 RNA_SC_SPLIT_8080 指向 recovered parquet**（train.py 的 --train-parquet 只覆盖训练流，验证流走 sitecustomize 补丁）。
- **v7 新 SOTA 落地**：test150 armB 0.5472（recall 0.5912/prec 0.5400）> v3 0.5011；val 早停 ep12/best ep6 收敛证据落盘；fig4d/sec45/PPT11 自动 finalize 全过，断言 2 豁免/黑名单 0；GitHub 1536827。
- **训练启动脚本检查清单（2026-12-04 固化）**：任何 rna_sc.train 驱动必须①`export RNA_SC_SPLIT_8080=<recovered parquet>`（sitecustomize 补丁验证流，缺失则 100M 验证点 FileNotFoundError）；②优先本地盘 parquet（/teams 网络读限速 ~26M/h vs 本地 ~45M/h）；③`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；④失败日志按 attempt 轮转留证；⑤kill 用 PID 不用 pkill -f（自匹配陷阱）。650M s29 已切本地 parquet（/home/cunyuliu/rna-sc-p2/data_local/，29874），三驱动（650s29/s29resume/continue650s43）均已按清单加固重启。
- **29375 SIGKILL 应对（2026-12-04 凌晨）**：s29 训练与 p2_17 在 29375 屡遭外部 SIGKILL（非代码异常；p2_17 迁走后 s29 仍被杀，排除自有叠加）。处置：p2_17 与 s29 训练全部迁 29874（该机 650M 已稳定 3h+），29375 仅留接力驱动等显存跑 650M s43；ssh 新建连接超时改走 master socket。三任务共卡 29874（30.2/32.6GB），稳定优先于速度。
- **650M s43 双机竞争落点（2026-12-04）**：29375 接力驱动（显存≥16GB 即上）与 29874 兜底驱动（650M s29 完成后上）共享 /teams/.650s43_launch_lock，mkdir 原子锁防双跑；任一机器先获显存即启动，另一侧 stand down。全图回归 13/14 通过（fig8 待 p2_17 终版）。
- **s29 训练完成（2026-12-04）**：final_nt=1900125063 DONE，best_val=0.7886，fallback=0；1800M/1900M 验证点均通过（env 修复实证）。300M 三种子齐（s17/s29/s43），650M s43 已由 29375 驱动赢锁启动（96M+），29874 兜底 stand by。
- **P2.17 结构/random 重复测完成（8/8）**：结构预算效应 30M/100M/300M/650M = +0.40±0.60 / +2.60±1.41 / +4.30±2.05 / +3.08±3.13 pp；random = −4.03±0.28 / −2.67±1.16 / +3.85±1.11 / +5.75±1.45 pp。**跨通道符号反转**（小尺度两通道均受损、100M 结构受益、300M/650M 双通道受益）已升华入 discussion。fig8+sec46+16 数字自动入稿，断言 2 豁免/黑名单 0。
- **/teams 容量治理（2026-12-04）**：余量一度仅 228GB（后续上传+650M ckpt 增长会撑爆）。处置：①停 mac_upload_back 重复恢复（docs_vol 已含 85 格，避免 artifacts 再复制）；②删 ABORTED_dup_300M_s29 的 17 个废弃 ckpt（~61GB，保留 manifest）；③恢复种子 run（650M s29/s43、300M s29）执行保留最新 2 ckpt 策略，6h 定期 pruner（本次清 ~37GB）；日志/manifest/validations 完整保留训练史，p2.18 取最新 ckpt，原 s17 权重不动。overflow 去重脚本已跑但当前无完全重复（docs/disk 未传齐），待上传完成后可重跑。
- **efg 归档真实缺口与链路限速（2026-12-05）**：Phase C 初审 231/396 pass、165 缺口；定向补传优先 artifacts 快拷+本地两卷，已完成 55+ 格。发现历次 kill 遗留 59 个孤儿 rsync/ssh（含同文件并发写），已全清并单实例重启。容量通过"已验收+consolidated sha 一致才删 artifacts 源"内嵌去重稳定 250GB+。当前 Mac→matpool 两链路均极慢（新 master 64MB/16MB 测速数分钟未完，活跃传输 ~13KB/s），属外部网络限速；**本地两卷继续保留，绝不提前删除**，补传后台慢速推进，待链路恢复/完成后最终 Phase C 全绿再 Phase D。
- **本地卷清点（2026-12-05）**：Docs 卷现 443 文件（初始 692），缺的恰为 inv85 的 85 个 full payload（既有缺失，非本次 consolidation 删除）；Disk 卷 926 文件完整。服务器 artifacts/consolidated 正在恢复这些缺口，补传日志/Phase C 跟踪。**Disk 卷为关键唯一本地源，必须保留至 Phase C 全绿**；Docs 卷元数据仍保留。


## 3.12 三种子自动收口修复与归档 consolidation 进展（2026-12-05）
- **训练实时状态**：650M s29（29874）和 s43（29375）仍在向 1.900B nt 运行；300M s29/s43 的预训练已完成（final_nt=1900125063 和 1900124285，fallback=0），但最终 family probes 尚未入账，因此 300M 三种子统计仍保持 pending。
- **p2.18 触发风险已修复**：旧 `run_p218_after_train.sh` 绑定已不存在的 PID 206005，可能在 s43 未完成时误触发或永不触发。已部署 `run_p218_when_ready.sh`：仅当四个 manifest 的 `final_nt>=1900122218` 全部满足才启动，带 5 次重试、日志轮转与输出 JSON 校验；新增 `flock` 文件锁，实测第二个实例立即退出，当前仅保留单实例 PID 1750837。共享 recovered parquet 与本地权威副本 sha256 均为 `bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658`。
- **efg 源分布核算**：Phase C 旧缺口 165 中 145 已验收；52 个可直接从服务器 artifacts 快拷并在 sha256 一致后去重，本地 Disk 唯一源约 43.1GiB（已验收）+5.5GiB（未验收）。共享盘约剩 201GB，采用“服务器快拷优先、本地只补唯一源”的策略，未盲目全量复制。
- **Phase C 新鲜复跑**：曾启动 396 格预复跑（PID 1743787），因与在写 checkpoint 争用共享盘 I/O 且结果会被半成品污染，已暂停并保留 `phaseC_rerun_20261205.paused_io_contention.log`；最终由编排器在 gapfill 完成后做一次完整 396 格 sha256 验收。旧结果保留为 `phaseC_verify_pre_gapfill_20261205.json`；验收全绿前不运行 Phase D、不删本地两卷。
- **root 溢出去重**：29874 `/root/efg_checkpoint_overflow_20261130` 残留 4 格与 consolidated 副本 sha256 全一致，已核验后删除；/teams 容量不变。
- **未验收缺口溯源**：20 个 not_accepted 缺口已全部在服务器 `rna-ft-eval/artifacts/<rid>` 找到源；不存在最终无源可补的阻断。按文件大小预检 43/165 格已完整（最终仍以 sha256 为准）。
- **finalize_3seed 失败关闭**：删除“P2.18 JSON 缺失时用预算效应冒充 F1”的危险回退；缺 JSON 或 schema 不符时退出 2/3，绝不改 PPT。语法与 fail-closed 实测通过，PPT 时间戳未变。
- **PPT 事实性修订（2026-12-05）**：第11页删除“v6 在训”过期文字，改为 v7 联合打分已收敛（test150 0.547）；第13页将 P2.17 从“单种子”改为“多种子 8/8”。重建源脚本同步修正；19 页 PDF 渲染、用户评论框保留与关键数字核验通过。
- **安全修正（2026-12-05）**：发现早期 efg 编排脚本含硬编码服务器密码且仓库为公开；已用 git-filter-repo 清洗全部历史、强制推送，并改为复用 SSH master（无 sshpass）。临时 pre-scrub bundle 与替换文件已删除；建议用户尽快轮换服务器密码。
- **仓库状态**：GitHub HEAD `0fe4f11`（历史已清洗；含修正后 PPT/PDF、重建脚本与 p2.18 单实例锁）；650M/p2.18 与 Phase C 收口后再做最终推送。

## 3.13 远程状态刷新（2026-12-06）
- SSH 只读连接已恢复。`/teams/HoulabData_1788502323/liucunyu/rna-sc-p2` 可读，远程目录未修改。
- 650M s29 日志最新约 1.492B/1.900B nt，最近已落盘验证点仍为 1,200,056,613 nt，运行中。
- 650M s43 日志最新约 623M/1.900B nt，最近已落盘验证点为 500,023,692 nt，运行中。
- 两条运行均未形成最终 `final_nt`、终点 probe 和完整 provenance，Q1 六档三训练种子统计继续保持 pending。
- 300M s29/s43 已有终点 manifest，但没有对应的 adjudicated family probe JSON，因此 300M 端点仍按单种子写入主稿。
- 新增审计文档 `论文/用户问题再审计与补实验方案_20261205.md`，新增迁移定义文档 `论文/迁移能力定义_20261205.md`，solver 候选召回预注册为 `补证_P2_20261125/prereg/P2_25_solver_candidate_recall.md`。

## 3.14 远程状态再核验与接续（2026-12-06）
- SSH 复核确认 650M s29 日志已推进到约 1.541B nt，最近验证点为 1,500,083,209 nt，随后进程停止，manifest 没有 `final_nt`，因此不能按完成运行计入三种子统计。
- 650M s43 仍在 29375 上运行，日志约 651M nt，最近验证点为 600,033,072 nt，val loss 0.8746。
- 已部署 `/home/cunyuliu/rna-sc-p2/run_resume_650m_s29.sh`。它等待 s43 达到 1.900B nt，再从 s29 最近 checkpoint 接续到相同预算。该接续不改变模型、数据、seed 或预算配置。
- 接续脚本已显式导出 `RNA_SC_SPLIT_8080` 指向本地 recovered parquet，并在发现初版缺失该变量后重启等待进程，避免后续验证点落到错误路径。
- 复核时发现初版等待函数对 manifest 缺失的 `final_nt` 返回空值，已在 s29 实际训练子进程启动前停止并修正为 `int(final_nt or 0)`。s29 manifest、checkpoint 和训练配置未被修改，当前脚本重新等待 s43 终点。
- 已部署 `/home/cunyuliu/rna-sc-p2/run_p218_watcher.sh` 和修正远程数据路径的 `staging/p2_18_3seed_probe.py`。watcher 仅在 300M/650M 四个 manifest 的 `final_nt` 均达到 1,900,122,218 后启动 probe。当前尚未产生新的 P2.18 JSON。
- 复核后将 watcher 的 `None` 处理统一为 0，并清理重复实例和旧锁，目前只保留一个等待中的 watcher。
- 这次远程操作写入了接续脚本、watcher 和日志入口，但没有修改已有权重、manifest 或训练配置。主文统计仍保持 pending。

## 3.15 远程状态再核验（2026-12-06）
- 共享盘复核确认 650M s29 实际由 29874 的 `run_650_s29_29874.sh` 接续运行，日志约 1.605B nt，最近验证点 `1,600,085,135`，val loss `0.7903`。
- 650M s43 由 29375 的 `run_continue_29375.sh` 运行，日志约 0.683B nt，最近验证点仍为 `600,033,072`，val loss `0.8746`。
- 两个 650M manifest 都没有最终 `final_nt`。300M 两个 manifest 已有终点，但 300M/650M 的 P2.18 family probe JSON 都尚未产生。
- 29874 上原有的单实例 `run_p218_when_ready.sh` 仍在等待四个终点 manifest。29375 上的备用 resume 和备用 watcher 已停止，避免共享盘重复训练或重复 probe。
- 这次复核修正了远程状态口径。此前把 s29 描述为“等待接续”已经过时，当前应写成“29874 接续运行中”。

## 3.16 远程轮询（2026-12-06）
- 29874 s29 日志已推进到约 1.639B nt，训练进程仍存活。最近 manifest 验证点仍为 1,600,085,135 nt，因为下一次 100M 验证尚未落盘。
- 29375 s43 日志已推进到约 0.698B nt，训练进程仍存活。两个 650M manifest 仍没有最终 `final_nt`，P2.18 仍处于等待状态。

## 3.17 远程轮询（2026-12-06）
- 29874 s29 日志已推进到约 1.685B nt，训练进程仍存活。manifest 最近验证点仍为 1,600,085,135 nt，`final_nt` 为空。
- 29375 s43 日志已推进到约 0.712B nt，训练进程仍存活。manifest 最近验证点为 700,037,346 nt，`final_nt` 为空。
- 29874 的单实例 P2.18 watcher 仍在等待四个终点 manifest，尚无新的 probe JSON。

## 3.18 远程轮询（2026-12-06）
- 650M s29 已完成 `1,700,086,133 nt` 验证，val loss `0.7850`，日志继续推进到约 1.702B nt，训练进程仍存活。
- 650M s43 日志推进到约 0.725B nt，训练进程仍存活。两个 manifest 都仍没有 `final_nt`，P2.18 继续等待。

## 3.19 远程轮询（2026-12-06）
- 650M s29 已落盘 `ckpt_nt1700086133_step180794.pt`，验证点 val loss `0.7850`，日志继续到约 1.708B nt。
- 650M s43 日志继续到约 0.727B nt。两条运行仍存活，manifest 都没有最终 `final_nt`，P2.18 尚未启动。

## 3.20 远程终点门控核验（2026-12-06）
- 只读 SSH 核验确认 `RNA-Sc-300M_s29` 与 `RNA-Sc-300M_s43` 的 `final_nt` 分别为 `1900125063` 和 `1900124285`。
- `RNA-Sc-650M_s29` 与 `RNA-Sc-650M_s43` 的 `final_nt` 仍为空，两个训练进程仍存活。
- `results/P2_18_3seed/` 仍没有新的 JSON。单实例 `run_p218_when_ready.sh` 继续等待四个终点 manifest，未触发 probe。
- 因此 300M/650M 的最终 family probes 和 Q1 六档三训练种子汇总仍保持 pending。

## 3.21 Q5/Q6 后处理准备（2026-12-06）
- Q5 新增 `补证_P2_20261125/staging/p2_25_solver_candidate_recall.py`，复用冻结 v7 JointMLP 和 650M s17 表征，按 K=1/5/10/20/50/all 报告候选召回、candidate-set Oracle、实际 v7 F1 及 sequence-bootstrap 区间。输入齐全，GPU 释放前不运行。
- Q6 新增 `补证_P2_20261125/staging/q6_layer_lock.py` 与 `q6_layer_lock_pair.py`。脚本固定 recovered family-test pool，按类别拆 selection/locked 两半，扫描所有层并输出 index SHA256。30M、100M、300M、650M 的 s17 2B/5.9B 权重均已在远程盘点到位，后续八臂 layer-lock 与 paired summary 已完成，结果见 3.19。
- 现有 full-test best-layer sensitivity 已显示层位迁移。2B→5.9B 的平均最佳层为 30M 9.1→10.0、100M 19.0→15.5、300M 19.0→21.0、650M 20.2→26.2，故不能把原 P2.11 的 best-layer budget effect 直接解释成纯供给效应。
- 远程已部署 `/home/cunyuliu/rna-sc-p2/run_post_training_q5_q6.sh`，单实例 PID `2258460`。它按门控等待训练与 GPU 空闲，后处理结果已由 Q5/Q6 资产核验完成。脚本只写新结果和日志，不修改 checkpoint、manifest 或训练配置。

## 3.22 远程后处理 watcher 轮询（2026-12-06）
- 300M 两个 manifest 仍为终点值 `1900125063` 和 `1900124285`，650M s29/s43 的 `final_nt` 仍为空。
- 650M s29（29874）和 s43（29375）训练进程仍存活，P2.18 watcher 和后处理 watcher 均按门控等待，尚无 Q5/Q6 输出。

## 3.21 Q6 layer-lock 资产核验与脚本（2026-12-06）
- 远程只读核验确认 recovered family split、30M/100M/300M/650M 的 s17 2B checkpoint 和 s17_b59 5.9B checkpoint 均存在。现有 P2.11 summary 只有在完整 `family_test` 上选最佳层的结果，没有 selection-half/locked-evaluation-half 结果。

## 3.23 Q1 split provenance audit and high-scale cohort boundary (2026-12-06)

- The old 1M–100M family results were evaluated with the original `release22_split_8080.parquet` protocol. The new 300M/650M s29/s43 continuation runs explicitly use `release22_split_8080_recovered.parquet` because the original split file and the low-scale s29/s43 checkpoints are unavailable on the authoritative remote path.
- The recovered split is not an exact substitute. Its cluster topology differs and it has an observable train-to-family-validation/test leakage lower bound. Therefore the new high-scale results must be reported as a split-qualified extension. They cannot be concatenated with the old lower-scale values into one same-split six-point causal curve.
- The 300M/650M runs remain worth completing because they answer the user's request for higher-scale three-seed coverage under a declared cohort boundary. Completion still requires final manifests, terminal validation, family probes, split-cohort labels, and provenance records. Until then, no new endpoint enters the Q1 headline.

## 3.24 P2.25 candidate-recall stress test completed (2026-12-06)

- P2.25 completed on the frozen P2.24 JointMLP, 650M s17 four-layer hidden average and bpRNA test150. The local report and raw JSON are in `补证_P2_20261125/results/P2_25_solver_candidate_recall/`.
- Eligible true-partner candidate recall for K=1/5/10/20/50/all is 0.621/0.826/0.893/0.944/0.983/0.993. Candidate-set oracle F1 is 0.711/0.880/0.930/0.964/0.987/0.993.
- Actual v7 armB pair-F1 is 0.519/0.544/0.548/0.548/0.547/0.547 across the same K values. At K=50 and all, the actual F1 is 0.5471 with sequence-bootstrap 95% CI [0.4965, 0.5964].
- K=20 后扩大候选池不再提升实际 F1，而 all-candidate oracle 仍约 0.990。候选生成只解释部分损失，剩余 gap 位于候选评分与选择、全局匹配、结构转换和 calibration。P2.25 不等同于完整结构预测 SOTA，也不改变 test150 pair-F1 与标准结构 DP 口径的区分。
- 两台服务器的唯一 RTX 5090 曾被 650M s29/s43 训练占用，后续 GPU 释放后已完成 layer-lock，避免了训练期间抢占设备。
- 已新增 `补证_P2_20261125/staging/q6_layer_lock.py`。脚本固定 class-stratified selection seed `61206`，使用相同的 6000 条 family-test pool 划分为 3000/3000，按 P2.11 的 20,000 validation 样本、10 个 data/probe pairs、逐层 8 epochs 训练 probe，并记录 selection-layer locked F1、best-full sensitivity 和索引 SHA256。
- 已新增 `补证_P2_20261125/staging/q6_layer_lock_pair.py`。它要求 2B/5.9B 输出的索引 hash 相同并配对 10 个 measurement records，分别汇总 locked-layer 与 best-full effects。
- 两个脚本已通过 `python3 -m py_compile`。远程训练释放 GPU 后已运行完成，当前报告同时保留 locked-layer 和 best-full 两种口径。

## 3.21 Q5 候选召回分析准备（2026-12-06，后续已完成）
- 远程输入已核验。P2.24 v7 脚本、`jointmlp_best.pt`、650M s17 权重和 `bpRNA_parsed.parquet` 均存在，P2.25 预注册见 `补证_P2_20261125/prereg/P2_25_solver_candidate_recall.md`。
- 新增 `补证_P2_20261125/staging/p2_25_solver_candidate_recall.py`，已复制到远程 `/home/cunyuliu/rna-sc-p2/p2_25_solver_candidate_recall.py`，本地和远程 `py_compile` 均通过。
- 脚本按每个位置的 top-K 候选无向 union 计算 K=1/5/10/20/50/all 的 true-partner recall、candidate-set oracle F1、v7 armB 实际 pair-F1 及 sequence-bootstrap CI，并报告距离小于 4 的不可候选真配对数量。
- 本条记录创建时两台服务器的 GPU 都由 650M 训练占用，因此当时未启动 P2.25。后续 P2.25 已完成，结果见 3.24 和 `补证_P2_20261125/results/P2_25_solver_candidate_recall/`。

## 3.25 P2.26 decision calibration completed (2026-12-06)

- P2.26 freezes the v7 JointMLP and fits temperature, length-stratified thresholds and distance-stratified offsets on validation only. The test150 set is not used for parameter selection.
- Validation pair-F1 increases from 0.3435 under the reproduced v7 rule to 0.3563 under v8. On test150, v8 K=10 reaches pair-F1 0.5668, precision 0.5481 and recall 0.6316, with F1 95% CI [0.5172, 0.6145]. The all-candidate sensitivity reaches 0.5730.
- The improvement is validation-consistent and raises both precision and recall. It supports a proposed calibration-based solver intervention under the frozen 650M/test150 protocol. It does not establish complete structure-prediction performance, cross-model robustness or a general SOTA claim.

## 3.26 Numeric provenance check after P2.25/P2.26 (2026-12-06)

- `发布_P4_20261126/assert_numbers.py` reports 659 registry rows, 0 blacklist hits and two pre-existing provenance exemptions. The two exemptions are the nominal 5.9B label stored as a JSON field name and the historical S13b v1 point count derived from a 36-point v2 source.
- No new numeric failure was introduced by P2.25, P2.26 or the recovered-split Q1 status update. The reassembled DRAFT remains byte-consistent with its section sources.

## 3.18 Day77 进度快照（2026-12-06）
- **650M 训练**：s29≈1813M/1.900B nt（900M val 0.8379，进入最后约 87M）；s43≈780M/1.900B nt（300M val 0.9327）。p2.18 单实例等待器 PID 1750837 在岗，`flock` 锁正常。
- **efg 归档**：大小预检 103/165；剩余 62 格 payload 约 36.2GiB；共享盘约余 116GB，容量足够。gapfill 继续，最终 Phase C 仍须全量 sha256 全绿。
- **监控**：旧 24h 监控超时后已重建 bash-m4m3az4u（24h），同时等待 s29 DONE 或 gapfill marker。
- **仓库**：GitHub HEAD b633773；Day77 训练日志已落盘。

## 3.19 P2.25/P2.26/Q6 收口与 v8 新 SOTA（2026-12-06）
- **650M s29 DONE**：final_nt=1900124285，best_val=0.7827，fallback=0；29874 GPU 已释放。s43 继续在 29375 训练。
- **P2.25**：K=10 eligible candidate recall=0.8929、candidate-set Oracle F1=0.9303、实际 v7 F1=0.5483；all recall=0.9933、实际 F1=0.5471。候选生成不是主要瓶颈，决策层是。
- **P2.26 v8**：只在 validation 拟合温度+长度/距离分层阈值；validation F1 0.3435→0.3563，test150 K=10 F1 0.5471→0.5668（precision 0.5481/recall 0.6316），all-candidate 0.5730。v8 成为当前提出 SOTA，fig4d/sec45/discussion/PPT11 已更新。
- **Q6 layer-lock**：八臂+sequence bootstrap CI 完成。30M 负效应稳健；100M 方向负但 CI 宽；300M 层选择敏感（locked +4.79pp vs best-full −0.74pp）；650M 正方向 9/10 但 CI 跨零。报告与 paired_summary 已落盘。
- **仓库**：GitHub HEAD 1ee9385；v8 已入稿、PPT/PDF 已更新，最终数字门 2 既有豁免/黑名单 0。

## 3.20 Day78 交付与归档容量快照（2026-12-07）
- v8 已完成最终入稿与 GitHub 推送（a7edef3）；数字门 690 rows / 2 既有豁免 / 8 既有未覆盖组 / 黑名单 0。
- 650M s29 DONE；s43≈1254M/1.900B nt，p2.18 单实例 watcher 继续等待。
- efg 共享盘约余 48GB，剩余 payload 约 26GB；手工恢复 1 个 hash 一致的 `NO_LOCAL_SOURCE` rid。gapfill 运行中，marker 后需幂等重跑确认 fail=0，再进入最终 Phase C。

## 3.21 efg SSH 链路切换（2026-12-07）
- 29874 SSH 连续 kex reset，旧 gapfill 的远端检查失败被误记为批量 `NO_LOCAL_SOURCE`。
- 已切到 29375 独立 master `/tmp/efg_gapfill_29375.sock`，远端命令 4 次重试+持续失败抛错；新实例正常 SKIP_VALID，未再出现假无源。
- 共享盘约 46GB；s43≈1263M。本地两卷仍保留，Phase C 全绿前不删。

## 3.22 efg 缺源终态与 650M 接续（2026-12-07）
- **efg gapfill 已结束**：`done=147 fail=18 total=165`。18 个真实缺源为 3 个 crisprofftarget full checkpoint 与 15 个 secondarystructure full/lora_slim；服务器同路径、同大小候选共 63 个文件按内容 SHA256 跨文件名匹配均为 0 命中，本地项目目录定向 rid 搜索也为 0 命中。
- **唯一缺源条件**：`/Volumes/orico-disc` 当前未挂载，`diskutil list` 仅见内置盘；Docs 卷只有元数据、没有 full/slim payload。因此 Phase C 不可能全绿，**禁止运行 Phase D、禁止删除 Docs/Disk 任何本地数据**。备份盘重新挂载后，只需按 `/tmp/efg_true_gaps_expected.json` 的 18 个权威 sha256 补齐，再跑最终 Phase C。
- **650M s29 已完成**：`final_nt=1900124285`、`best_val=0.7827`、`fallback=0`。s43 在 29375 继续训练，日志约 1.284B/1.900B nt，GPU 100%；受同机其他课题 GPU 任务共享影响推进较慢，但进程存活且日志持续前进。
- **p2.18 门控已复核**：29874 单实例 watcher PID 1750837 在岗；脚本强制 `cuda:0`、拒绝 CPU fallback，并要求四个 manifest 达到 `final_nt>=1900122218`、终态验证点 `>=1.9B` 后才能运行。当前 300M s29/s43 与 650M s29 已达标，仅等 650M s43。
- **求解器边界**：v8 当前 test150 K=10 pair-F1 0.5668、all-candidate 0.5730；P2.25 已证明候选生成不是主瓶颈。下一档机制化改进应是 structured/listwise 决策训练或前向条件重打分，需新 GPU 实验，当前不与 650M s43 抢资源。
- **编排器安全停止**：旧编排器停在 historical parallel-upload 门，未到达 gapfill 标记；已按 PID 手动停止并写入 `ORCHESTRATOR_STOPPED_MANUAL reason=gapfill_fail18_no_deletion`，防止后续误入 Phase C/Phase D。

## 3.23 P2.27 求解器 v9 预注册与排队（2026-12-07）
- **机制假设**：P2.25 已定位候选生成不是主瓶颈；v9 在同一 top-10 候选池、同一 JointMLP、同一 900/100 划分上，将点级 BCE 与 listwise soft-target cross-entropy 对照，直接检验“联合排序目标能否改善候选池内决策”。
- **纪律**：validation-only 早停与 v8 同流程校准；test150 仅在两臂冻结后评估一次；逐序列 true/pred/candidate 与候选原始分数落盘，补上 v7/v8 只有汇总指标、无法做结构化误差归因的缺口。
- **工程状态**：本地与 server2 `py_compile` 均通过；runner `bash -n` 通过；server2 单实例 PID 2767227 已启动，等 p2.18 provenance validated 且 GPU 显存低于 15GB 自动运行。当前未产生 v9 科学结果，不更新 SOTA/PPT。
- **只读干跑**：server2 导入与函数签名审计通过；数据划分为 900/100/150，train/val/test 各 1 条空真配对，train 平均长度 121.07 nt；所有运行输入存在，`/teams` 约余 145GB。
- **缓存稳健性测试**：合成数据测试捕获 `np.save` 对 `.npy.tmp` 自动补后缀导致原子替换失败的问题，已改为文件句柄写入；缓存复用、半成品缓存恢复、manifest 错配拒绝三项测试全部通过。训练 loss 新增 NaN/Inf 立即失败保护。
- **结果分析队列**：新增 `p2_27_analyze.py`，对冻结输出做配对 bootstrap、长度/距离/互补性分层、候选召回与真实/预测配对分数百分位诊断；合成数据测试通过。server2 分析 watcher PID 2768690 会在 v9 两个产物齐全后自动生成 JSON/Markdown 报告，不训练、不改参数。
- **收口失败关闭**：新增 `finalize_solver_v9.py` 与 fig4d 的 v9 可选绘制逻辑。只有预注册 pass、150 序列分析齐备、汇总/分析逐位一致、超 pointwise 与 v8 至少 +0.01 时才允许备份并更新 PPT11；缺产物时实测非零退出且 PPT SHA256 完全不变。
- **协议一致性审计**：新增 `p2_27_protocol_audit.py`，对预注册、训练脚本、分析脚本、收口脚本的 10 项关键协议字段做自动核对，当前全部 PASS。

## 3.24 p2.18 三种子收口门加固（2026-12-07）
- `finalize_3seed.py` 新增 per-seed F1 有限性与范围检查、mean/SD 从三种子重算一致性检查、终点 `checkpoint_nt>=1.9B` 校验。
- 改 PPT 前自动备份，保存后重新打开验证 slide 标题；缺产物时实测退出码 2 且 PPT SHA256 不变。
- 临时目录成功路径测试通过：合成合格结果可在 PPT 副本中更新/新增误差带页并自动备份；真实 PPT SHA256 不变。v9 finalizer 的临时成功路径测试也通过，真实 PPT 未变。
- **训练速度诊断**：29375 上 650M s43 主进程 per-process SM 为 59–69%，并非 I/O 或空转；29874 仅余约 15GB，低于安全启动第二个 650M run 的需求，迁移/重复训练预计无收益，继续主 run。
- server2 GPU 显存已升至 17.5GB，剩余不足以安全启动第二个 650M run，因此不做同 seed 重复训练；继续等待主 run。

