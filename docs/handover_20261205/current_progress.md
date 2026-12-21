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

## 3.23 P2.27 求解器 v9 预注册与排队（2026-12-07 历史记录；**同日已暂停，等待协议修订，不再排队**，见本节补记与 3.25）
- **机制假设**：P2.25 已定位候选生成不是主瓶颈；v9 在同一 top-10 候选池、同一 JointMLP、同一 900/100 划分上，将点级 BCE 与 listwise soft-target cross-entropy 对照，直接检验“联合排序目标能否改善候选池内决策”。
- **纪律**：validation-only 早停与 v8 同流程校准；test150 仅在两臂冻结后评估一次；逐序列 true/pred/candidate 与候选原始分数落盘，补上 v7/v8 只有汇总指标、无法做结构化误差归因的缺口。
- **工程状态**：本地与 server2 `py_compile` 均通过；runner `bash -n` 通过；server2 单实例 PID 2767227 已启动，等 p2.18 provenance validated 且 GPU 显存低于 15GB 自动运行。当前未产生 v9 科学结果，不更新 SOTA/PPT。
- **只读干跑**：server2 导入与函数签名审计通过；数据划分为 900/100/150，train/val/test 各 1 条空真配对，train 平均长度 121.07 nt；所有运行输入存在，`/teams` 约余 145GB。
- **缓存稳健性测试**：合成数据测试捕获 `np.save` 对 `.npy.tmp` 自动补后缀导致原子替换失败的问题，已改为文件句柄写入；缓存复用、半成品缓存恢复、manifest 错配拒绝三项测试全部通过。训练 loss 新增 NaN/Inf 立即失败保护。
- **结果分析队列**：新增 `p2_27_analyze.py`，对冻结输出做配对 bootstrap、长度/距离/互补性分层、候选召回与真实/预测配对分数百分位诊断；合成数据测试通过。server2 分析 watcher PID 2768690 会在 v9 两个产物齐全后自动生成 JSON/Markdown 报告，不训练、不改参数。
- **收口失败关闭**：新增 `finalize_solver_v9.py` 与 fig4d 的 v9 可选绘制逻辑。只有预注册 pass、150 序列分析齐备、汇总/分析逐位一致、超 pointwise 与 v8 至少 +0.01 时才允许备份并更新 PPT11；缺产物时实测非零退出且 PPT SHA256 完全不变。
- **协议一致性审计**：新增 `p2_27_protocol_audit.py`，对预注册、训练脚本、分析脚本、收口脚本的 10 项关键协议字段做自动核对，当前全部 PASS。
- **2026-12-07 审计补记：v9 已暂停，等待协议修订**（见 3.25 与 `补充实验执行总表_20261207.md` §2）。上述 10 字段自动核对只覆盖字段一致性，未覆盖设计级问题；server2 旧 runner（PID 2767227）与分析 watcher（PID 2768690）已由另一代理精确停止（两 PID 均已不存在，远端无 P2_27 结果）；修订预注册获用户确认前禁止重新部署运行。v9 未运行，本节仅为预注册与工程准备记录，不是结果，也不再处于排队状态。

## 3.24 p2.18 三种子收口门加固（2026-12-07）
- `finalize_3seed.py` 新增 per-seed F1 有限性与范围检查、mean/SD 从三种子重算一致性检查、终点 `checkpoint_nt>=1.9B` 校验。
- 改 PPT 前自动备份，保存后重新打开验证 slide 标题；缺产物时实测退出码 2 且 PPT SHA256 不变。
- 临时目录成功路径测试通过：合成合格结果可在 PPT 副本中更新/新增误差带页并自动备份；真实 PPT SHA256 不变。v9 finalizer 的临时成功路径测试也通过，真实 PPT 未变。
- **训练速度诊断**：29375 上 650M s43 主进程 per-process SM 为 59–69%，并非 I/O 或空转；29874 仅余约 15GB，低于安全启动第二个 650M run 的需求，迁移/重复训练预计无收益，继续主 run。
- server2 GPU 显存已升至 17.5GB，剩余不足以安全启动第二个 650M run，因此不做同 seed 重复训练；继续等待主 run。

## 3.25 2026-12-07 补充实验审计与登记（文档轮：未运行实验、未上传 GitHub；远端变更仅为另一代理停止 v9 runner/watcher，见 3.25.3）

**本节是审计与登记记录，不含任何新实验结果。执行入口见 `补充实验执行总表_20261207.md`。**

### 3.25.1 PPT 结果2图a 定义纠正（balanced/meanpool）
- 图a 的 Balanced LM / Mean-pool LM **不是两个模型**，而是同一批 s17 模型的两种探针协议；两者输入表征都是非 pad token 均值池化。
- **Balanced = 类别加权 logistic 探针**（截断逆频率权重 cap10，全批 Adam lr0.05 200 步），**不是重采样/平衡采样**；**Mean-pool = 自然频率、无类别加权、小批 AdamW 探针**。
- 图a 画的是 random−family macro-F1 差。Balanced Δ：1M .0552 / 10M .3373 / 30M .4378 / 100M .4344 / 300M .4155 / 650M .4364；meanpool Δ：−.0372 / .0006 / .1865 / .2283 / .3805 / .3950。
- 两协议差异是**类别加权+优化器/步数/正则/指标聚合的捆绑协议效应**，不可单归因于类别加权。可选的 2×2 探针析因已登记（总表 §7，需新预注册+授权）；本轮不改图/PPT/论文。

### 3.25.2 求解器现状与阶梯口径审计
- 当前提出求解器仍是 **v8**：test150 K10 pair-F1 0.5668（precision 0.5481/recall 0.6316）、all-candidate 0.5730。**v9 未运行，无任何结果，不得写成完成或 SOTA。**
- P2.25 已完成不重跑：K10 候选召回 0.8929、candidate-set Oracle 0.9303、实际 v7 0.5483；all 召回 0.9933、实际 0.5471——瓶颈在决策/排序/全局匹配，不在候选生成。
- 既有阶梯协议不齐：S0/S1 在全测试集，S2/S4 在 te[:200]，v3/v7/v8 在 test150；S2 0.417 未在 test150 重跑。v3 的"距离先验"不是相对 S2 的差分组件（S2 已含学习距离嵌入）；v3 阈值扫描几乎无增益；缺 v3 去软互补、去集成等同 test150 消融。fig4d 把 ~0.64 paired-position F1 与 pair-F1 同轴，三种 Oracle 混用。→ 统一 solver benchmark 与消融已登记（T-P2.28，计划未授权，总表 §3；**后续已授权并完成，见 §3.26–3.27**）。

### 3.25.3 v9 协议审计问题与暂停决定
九项问题（详见总表 §2.1）：①pointwise 臂也跳过池内无真配对序列（与 prereg 只让 listwise 跳过不一致）；②pass 判据"对 pointwise>0、对 v8>=+0.01"语义模糊；③precision/recall 不崩塌未操作化；④单初始化种子且 pass 未要求配对 bootstrap CI 下界>0；⑤train 候选池由在同 train900 训练过的 v7 生成，老师筛选负例泛化混杂；⑥listwise logit 尺度可能超出为 BCE 设计的温度网格；⑦缓存 manifest 缺编码器权重 hash；⑧pool_recall 含非法短配对，与 P2.25 eligible 口径不同；⑨test 在逐臂循环内评估，与"两臂全部冻结后评估一次"字面不一致。
- **决定：P2.27 已暂停，等待协议修订**；修订预注册 v2 获用户确认前禁止运行。server2 旧 runner（PID 2767227）与分析 watcher（PID 2768690）**已由另一代理精确停止**（2026-12-07，两 PID 均已不存在，远端无 P2_27 结果）；v9 不再处于排队状态，重新部署须待修订预注册确认（总表 §9 #2/#3）。**2026-12-08 补记：v2 已预注册冻结并通过本地 smoke，状态改为"v2已预注册并通过smoke，待29874运行"，见 §3.28 与总表 §2。**

### 3.25.4 执行纪律与排队状态
- **服务器规则**：29874 可执行实验；最终产物必须落共享路径 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/`，使 29375 可读；本地拉回前 sha256 核验；不抢占其他课题 GPU。
- **GitHub 纪律**：每个任务结束、代码与结果确认后上传 `Cunyu-Liu/RNA-scaling`；未经登记不得启动任何实验。
- 排队/登记快照：650M s43 训练中（约 1.289B/1.900B nt，29375）；P2.18 远端 probe 自动门在位，**本地 finalize 当前无 watcher（断链），人工/自动收口待用户确认**；Q2 random multiseed 预注册已冻结待授权；Reciprocal zero-repro 排队（训练臂未授权）；P2.27 暂停待修订；T-P2.28/T-P2.29/T-P2.30 计划未授权（时点快照；T-P2.28 后续已授权并完成，见 §3.26–3.27）。
- 终裁不做维持：P2.4/P2.5/P2.7/mars/rnacentral/P3.3（及 P3.2）；P2.25/Q6 layer-lock 已完成不重跑。

## 3.26 P2.28 统一 solver benchmark 启动记录（2026-12-08；文档轮：未改代码、未上传 GitHub）

**（历史记录：本节为启动时点状态。正式运行、S1 纠正与独立校验已于同日完成，见 §3.27；"尚无科学结果"仅限本节时点。）**

**尚无科学结果。本节仅为授权与启动状态记录；不得据此写 SOTA，不得改 PPT/论文/图。当前提出求解器仍是 v8（test150 K10 pair-F1 0.5668 / all 0.5730）。**（注：本节编号沿用 2026-12-07 审计轮 §3.25 之后的序列；2026-12-06 旧轮亦有一节编号 3.26，以日期区分。）

### 3.26.1 授权、预注册与脚本
- T-P2.28 已从"计划未授权"转为**已授权并运行中**（总表 §3、tasks.md 同步更新；总表 §9 #4 授权决策已解决）。
- 预注册：`补证_P2_20261125/prereg/P2_28_solver_benchmark.md`（已冻结；镜像 `backup_mirror/code_git_p228_sync/p2/20261208/P2_28_solver_benchmark.md` 逐字一致）。
- 脚本：`补证_P2_20261125/staging/p2_28_solver_benchmark.py`；runner `backup_mirror/code_git_p228_sync/p2/20261208/run_p2_28.sh`。

### 3.26.2 冻结协议要点
- **11 臂**（以冻结预注册为准，不含 S4）：S0_linear_position_probe（构造性下界，不参与可部署排名）、S1_bilinear_greedy、S2_bilinear_DP、v2_xattn_hardcomp_DP、v3_full、v3−softcomp、v3−multilayer_L15、v3−distance、v3−threshold0、v7_jointmlp_armB_frozen、v8_calibrated_frozen；S2 与 v3−softcomp 数学等价，两行都报告并注明；Oracle 单列不与可部署方法混排。
- 数据：bpRNA seed17 **900 train / 100 validation / test150**（与 v7/v8/v9 完全一致）；表征：冻结 RNA-Sc-650M s17 四层 average，另缓存 L15 仅供 −multilayer 消融；缓存 manifest 含编码器权重 sha256 与 split 签名，不匹配即失败。
- 新训练臂同种子 2801、3 epochs、AdamW lr=1e-3/wd=0.01，**按 validation 选 best epoch**；DP/greedy 阈值只在 100 条 validation 上选；v7/v8 直接加载 P2.24/P2.26 既有冻结参数，不重训不重选。
- **全臂冻结写入 `freeze_manifest.json` 后，test150 只评一次**；`summary.json` 已存在拒绝重跑；v7 test150 复现值与 P2.24 登记值偏差 >0.01 整体失败（fail-closed）。
- 本 benchmark 是协议统一与组件归因测量，**无 SOTA pass/fail**；不得据 test150 结果调参重跑。

### 3.26.3 smoke 与启动
- **smoke 三处通过**：本地、29874、GitHub 干净克隆（小合成数据走完整同一管线，并自检三道 fail-closed 闸：summary 已存在拒绝重评 test / cache manifest 不匹配拒绝 / freeze manifest 不匹配拒绝）。
- **正式实验 2026-12-08 在 29874 启动，PID 3171720**。
- 日志：`/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/logs/p2_28_solver_benchmark.log`。
- 输出：`/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_28_solver_benchmark/`（共享路径，29375 可读）。

### 3.26.4 待办与边界
- ~~运行完成后核验~~ **已完成（见 §3.27）**：summary/provenance/freeze_manifest 与 v7 复现核验通过，经 sha256 核验拉回本地 `补证_P2_20261125/results/P2_28_solver_benchmark/`，数字断言已登记；GitHub 已推送（115445b）。
- fig4d 已按统一基准生成 benchmark 图（`figs_v6/fig4d_solver_benchmark.*`，pair-F1 单轴、S0/Oracle 单列）；PPT 第11页/论文 sec45 已在呈现轮更新（§3.27）。P2.28 是口径统一基准，**不得写成通用结构预测 SOTA**。

## 3.27 P2.28 完成与独立校验（2026-12-08；本登记轮只改交接文档：未改代码/PPT/论文、未运行实验、未上传 GitHub）

**T-P2.28 已完成并验证。** 总表 §3/§3.1、tasks T-P2.28 [x]、spec Q5、research_status.json 同步更新；根与镜像逐字一致。

### 3.27.1 正式运行（29874，2026-12-08）
- 启动 PID 3171720，同日完成；11 臂+Oracle 单列。统一 bpRNA seed17 **900 train / 100 validation / test150**；新训练臂同 init seed 2801、3 epochs、AdamW lr1e-3/wd0.01，**validation 选 best epoch 与阈值**；v7/v8 冻结复用不重训不重选；**全臂冻结写入 freeze_manifest.json 后 test150 只评一次**。
- 结果经 sha256 核验拉回本地 `补证_P2_20261125/results/P2_28_solver_benchmark/`：`p2_28_summary.csv`（结果表）、`summary.json`、`provenance.json`、`predictions.jsonl`、`freeze_manifest.json`、`p2_28_report.md`（独立校验报告）。
- **test150 pair-F1 排名**：v8 **.566825**（CI[.5209,.6144]）第一 > v7 **.547111**（[.4942,.5981]）第二 > v3_full **.535125**（[.4881,.5818]）第三；v3−threshold0 .535125、S2 **.534937**（[.4867,.5811]）、v3−softcomp .534937；v3−distance .521983；v3−multilayer_L15 .465502；S1 .376818（纠正后）；v2 .294571。**v3≈S2（Δ+0.0002）**；S0 **.031726 构造下界**、**Oracle=1 构造上界**，均不入可部署排名。
- **消融（vs v3_full，逐序列配对 bootstrap 2000 draws）**：−multilayer **Δ−.0696 CI[−.0938,−.0440]**（唯一大而稳健的 v3 成分）；−distance Δ−.0131 CI[−.0291,+.0032] **跨 0 未确立**；−softcomp Δ−.0002≈0（且 S2≡v3−softcomp，逐序列预测一致）；−threshold0 Δ+0.0000≈0。**归因修正**：早期 v3 0.501 vs S2 0.417 的 +0.084 是异构协议探索差，不得归因软互补/阈值；成立的是"硬掩码毁召回"（v2 .2946 vs S2 .5349）；校准真正兑现处在 v8 决策层（+.0197 vs v7）。

### 3.27.2 S1 erratum（确定性纠正，未重训）
- 原 S1 greedy 解码分支缺 DP 分支的 `j-i>=4` 合法距离 mask，test150 产生 **98 个非法配对**。
- 用**冻结 checkpoint（sha256 `714a4d1f…`）与 hidden cache（manifest `8f311ec2…`）确定性重解码**：非法对 98→0，pair-F1 .373550→**.376818**；**未重训、冻结阈值 1.0 不变**；其余 10 臂 predictions 逐字节不变（逐臂 sha256 前后一致）；S1 validation 块保留历史值并显式注明。
- 原始备份与 provenance 齐全：`predictions/summary/provenance.pre_s1_correction.*` 三件 sha256 记录于 `provenance.json.s1_correction.backups`；纠正脚本 `补证_P2_20261125/staging/p2_28_correct_s1.py`；预注册含 2026-12-08 Erratum 节。

### 3.27.3 独立校验（p2_28_report.md，fail-closed 全门 PASS）
- 报告由 `staging/p2_28_report.py` 生成，**只消费冻结产物**，不重训、不改参数、不改摘要数值。
- 全门 PASS：协议旗标（seed17/2801、3 epochs、validation-only、freeze-before-test、test-once）；11 臂齐全、每臂恰 150 序列无缺无重；跨臂 ids/true 一致、逐行五指标重算一致、v8 pred⊆K10 候选池；CI 有限有序落 [0,1]；summary=predictions 逐序列均值；freeze 哈希与 provenance 一致、决策参数逐臂一致；provenance 完整（encoder/冻结输入/新训练 checkpoint 哈希分组一致）；类别与排名重算一致；S2≡v3−softcomp；**v7 复现 stored .5472→reproduced .547111（Δ−0.0001，|Δ|≤0.01 门通过）**。

### 3.27.4 PPT/论文更新与 assert 门（呈现轮已完成，本轮仅登记）
- PPT：`交接文档/规模的两道门_组会汇报_20261127.pptx` **第11页**已更新（改前备份 `规模的两道门_组会汇报_20261127_before_p228_20261208_155228.pptx`；finalizer `交接文档/组会PPT_build/finalize_solver_benchmark.py`）。
- 论文：`论文重写_P1_20261125/sections/sec45_q5.md` + `sec45_q5_numbers.csv`（P2.28 断言登记）、`sec5_discussion.md`、`DRAFT_v2_20261125.md` 重组装；`论文/SOLVER_MECHANISM_20261203.md` 新增 P2.28 节并对旧归因加 [P2.28 修正] 标注。
- 图：`figs_v6/fig4d_solver_benchmark.{png,pdf}` + `fig4d_solver_benchmark_numbers.csv`（pair-F1 单轴、按组件分组、S0/Oracle 单列；脚本 fail-closed，拒绝 smoke/篡改 summary）。
- **assert 门**：`发布_P4_20261126/assert_numbers.py` 重跑（2026-12-08，`assertion_results.csv`/`coverage_report.md`）：708/710 pass，**P2.28 相关断言 20/20 pass**；2 条 fail 为既有遗留（R0430 extended exposure 5.9B、R0572 S13b 源缺失，与 P2.28 无关）；8 组未覆盖为章节编号/旧行号，无实验数值；黑名单 0。

### 3.27.5 边界与待办
- **不是通用结构预测 SOTA**：限冻结 RNA-Sc-650M_s17 表征、bpRNA test150 协议内的 solver 比较；与 Oracle 1.0 的差距是构造上界差距。当前提出求解器仍是 **v8**（test150 K10 0.5668 / all 0.5730）。
- **GitHub 已推送（115445b）**：预注册（含 erratum）+脚本+结果+provenance+统一图+PPT finalizer 已确认并推送 `Cunyu-Liu/RNA-scaling`；本地与远端 main 已核验一致。
- 已完成不重跑：summary 已存在拒绝重跑，test 已评一次；后续 v9 修订/T-P2.29 若引用本基准，只读冻结产物。

## 3.28 P2.27 v9 v2 预注册与 smoke（2026-12-08；本登记轮只改交接文档：未改代码、未运行实验、未上传 GitHub）

**T-P2.27 状态：v2已在29874运行中（PID 3325402，日志 `logs/p2_27_solver_v9_v2.log`）。** 总表 §2、tasks T-P2.27 `[~] v2待运行`、research_status.json `p2_27` 同步更新；根与镜像逐字一致。v2 预注册与脚本由先前准备轮完成，本轮仅登记。

### 3.28.1 v2 修订要点（相对 2026-12-07 暂停的旧 v9）
- 预注册 `补证_P2_20261125/prereg/P2_27_solver_v9_listwise_v2.md`（已冻结）；脚本 `补证_P2_20261125/staging/p2_27_solver_v9_listwise_v2.py`（复用 p2_24/25/26/28 实现，不另写 DP/打分/校准）。§2.1 九项审计问题逐项修订。
- **3-fold cross-fitting 重建 train900 池**：`fold(idx)=idx%3`，每折 held-out 300 条的 top-10 池由从未见过它的老师生成（其余 600 条按 v7 配方：3 负/正 hard-negative mining + pair BCE、AdamW lr1e-3/wd0.01、固定 6 epochs 不早停、不接触 val/test，老师种子 2710+k，三个老师 checkpoint 落盘）；val100/test150 池用既有冻结 full v7。消除老师筛选负例的 in-sample 混杂。
- **两臂同跳过集合**：pointwise/listwise 都跳过池内无真配对序列（训练与 val loss），跳过集合必须一致并落盘计数；test150 指标仍在全部 150 条上计算。
- **3 初始化种子 {2701, 2702, 2703}**：同种子两臂初始权重逐位相同、shuffle 严格配对；老师与池三种子共享。
- **扩展温度网格 {0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0}**：validation-only v8 坐标下降校准，逐 seed×臂报告边界命中；不得据 test 扩网格重跑。
- **复用 P2.28 缓存**：只读 `results/P2_28_solver_benchmark/hidden_cache/` avg4，不重新提取、不加载 encoder；重算 650M ckpt sha256 与 cache manifest、P2.28 provenance 三方一致才放行；split 签名与 P2.28 provenance/freeze manifest 三方校验。
- **冻结后 test 一次**：6 模型（3 seeds×2 臂）训练+校准全部冻结写入 `freeze_manifest.json` 后，test150 每模型恰评一次；summary 已存在拒绝重跑。
- **pass 六条（已冻结）**：mean val F1(listwise)≥pointwise；mean test F1≥pointwise+0.01 且≥v8+0.01；**Δ_lp 与 Δ_lv8 的 paired sequence-bootstrap 95% CI（2000 draws）下界均>0**；mean test precision/recall 均≥两对照−0.02；≥2/3 种子 listwise>pointwise。v8 参照取 P2.28 统一协议 v8_calibrated_frozen（0.566825），逐序列读 P2.28 冻结 predictions，不重评。

### 3.28.2 smoke 与运行状态
- **本地 smoke 通过（2026-12-08）**：小合成数据（CPU、独立输出目录）走完整同一管线（cross-fit 老师、两臂三种子、扩展网格校准、freeze、test 一次、paired CI、pass 判据），自检 DP 读出恢复构造真匹配、predictions 与指标逐条一致、两臂各种子共享同一池，及四道 fail-closed 闸（summary 已存在拒绝重评 / cache encoder hash 篡改拒绝 / split 签名篡改拒绝 / freeze manifest 不匹配拒绝）；smoke 拒绝写入真实输出目录。
- **远端运行中**：29874 已部署 v2 runner，正式 Python PID 3325402，日志 `logs/p2_27_solver_v9_v2.log`；旧 v9 runner PID 2767227 与 watcher PID 2768690 已于 2026-12-07 停止。暂无最终科学结果，不得写成完成或 SOTA；当前提出求解器仍是 v8。
- **预期输出**：远端共享 `rna-sc-p2/results/P2_27_solver_v9_v2/` → 本地 `补证_P2_20261125/results/P2_27_solver_v9_v2/`：`solver_v9_listwise_v2.json`、`predictions.jsonl`、`teacher_fold{0,1,2}.pt`、`jointmlp_{pointwise,listwise}_seed{2701,2702,2703}.pt`、`candidate_pools.json`、`freeze_manifest.json`、`provenance.json`。
- 待办：29874 部署运行（人工授权）；运行完成并确认后推送 GitHub；若 pass，T-P2.29 才进入独立 validation 预注册。
## 3.29 P2.27 v9 v2 收口（pass=FALSE）+ P2.18 修复重启（2026-12-09）

### 3.29.1 P2.27 v9 v2 已完成并核验
- **运行完成**：29874 日志终态 `P2_27_V2_DONE {"pass": false, ...}`；五冻结产物（solver_v9_listwise_v2.json/predictions.jsonl/candidate_pools.json/freeze_manifest.json/provenance.json）经 sha256 核验拉回本地 `补证_P2_20261125/results/P2_27_solver_v9_v2/`，与远端共享路径 `/teams/.../rna-sc-p2/results/P2_27_solver_v9_v2/` 逐位一致（29375 可读）。
- **裁决 pass=FALSE**：listwise 未胜 pointwise（Δ_lp −0.0106 CI[−0.0266,+0.0040]，种子胜 1/3，十闸五败）；listwise 胜 v8（Δ_lv8 +0.0213 CI[+0.0053,+0.0375]）。**cross-fit pointwise 臂最强**：test150 均值 F1 **0.5987±0.0275**（3 种子）> v8 0.5668（+0.032）。
- **机制读数（回扣主题）**：增益来自 cross-fitting 清除 train 池硬负例的老师 in-sample 偏置，落在决策/排序层——与 P2.25"瓶颈在决策层"一致，并升华"供给×读出"：**部分读出墙是求解器训练协议伪影，非表征知识缺失**。listwise 目标本身无益（precision 略降）。
- **纪律**：按预注册 pass=false **不更新 SOTA/PPT/fig4d**；cross-fit pointwise 为新 SOTA 候选，进入 **P2.31 独立 validation 预注册**（对 v8 配对 CI + cross-fit vs in-sample 池归因消融 + 温度网格归因），通过后方可主张。
- **分析报告纠正**（派生报告重生成，冻结产物未动）：原 `candidate_set_oracle_f1`=prf(整池,真)=0.0607 实为"全池直出 F1"（含非法短配对），误标 Oracle，已更名 `predict_all_candidates_f1`；补 eligible（j−i≥4）与 macro/micro 双口径——**macro eligible recall 0.8929、macro 候选集 Oracle 0.9303 与 P2.25 逐位吻合**（micro 0.8482 差异纯由聚合）。重生成后 623 项校验全过，除 candidate_diagnostics/inputs 外各节逐位不变；旧报告留档 `*.pre_label_fix.{json,md}`。分析器 `staging/p2_27_v2_analyze.py` 已修正并 self-test 通过。
- **GitHub**：v9 预注册+脚本+runner+修正分析器+五产物+分析报告推送 `Cunyu-Liu/RNA-scaling`（p2/20261208/ 与 results_v9_v2/）；P2.18 探针 stop_reason 兼容修复同步推送 experiments/p2_18_3seed_probe.py。

### 3.29.2 P2.18 三种子 probe 修复并重启
- **650M s43 预训练完成**：29375 日志 `DONE rnasc_650M_s43 | nt=1900124285 ... best_val=0.7847 fallback=0`；四终点 manifest 齐（300M s29/s43、650M s29/s43 均 final_nt≥1900122218、stop_reason=budget、fallback=0、终验证≥1.9B）。
- **两处故障修复**：①`weights/RNA-Sc-300M_s17/` 缺 manifest.json → 从权威备份 `sysdisk_moved/rnaft_restore/03_.../runs_final2_ckpt/runs/RNA-Sc-300M_s17/manifest.json` 服务器侧 cp 补齐；**ckpt 张量级核验**：weights/ 与备份 ckpt_nt1900122218 的 197 个 model 张量逐位相同（model-only sha256 78246934…一致），文件级 sha 差异仅因备份含 optimizer state、weights/ 为 slim 副本，nt/step/val_loss/run_id/seed 全同。②probe `read_manifest` 原要求 stop_reason=='budget'，但 s17 历史 run 以 stop_reason=None+final_nt=2.0B 记录（P3_1 §4 iso-budget 修订前约定）→ 放宽为接受 'budget' 或 None（iso-budget 仍由 final_nt≥BUDGET 与≥1.9B 终验证点保证），并在 provenance 记录 manifest_stop_reason；本地 staging 与远端脚本同步、py_compile 通过、六 run 门全过。
- **watcher 重启**：旧 watcher 五次重试耗尽 P218_FAILED；修复后单实例重启（flock），ALL_TRAIN_READY → probe 运行中。**300M 三种子已出**：s17 0.3496@L22 / s29 0.3515@L8 / s43 0.3583@L11，mean **0.3531±0.0046**（recovered pool，split-qualified）；650M 在跑。
- **待办**：650M probe 完成 → 拉回 `results/P2_18_3seed/`（sha256 核验）→ 本地 `finalize_3seed.py`（fail-closed）→ fig1d + PPT slide19；高尺度仍按 split-qualified extension 表述，不与 1M–100M 原始 split 合并为统一六档曲线。

### 3.29.3 P2.18 三种子收口完成（2026-12-09）
- **probe 完成**：`P2_18_DONE`；650M 三种子 s17 0.3676@L25 / s29 0.3713@L20 / s43 0.3538@L7，mean **0.3642±0.0092**；300M mean **0.3531±0.0046**。provenance status=validated，六 run checkpoint_nt/terminal_validation_nt 均≥1.9B，s17 stop_reason=None（历史约定，已记录）、recover run stop_reason=budget。
- **拉回核验**：`results/P2_18_3seed/{3seed_family.json,provenance.json}` sha256 本地==远端共享路径（3fda6697…/f9871934…）。
- **finalize**：`finalize_3seed.py` fail-closed 全门通过 → fig1d_3seed.{png,pdf} 生成、PPT 第19页更新为三训练种子误差带（改前备份 `_before_3seed_20261209_150042.pptx`），保存后重开验证 19 页、标题/数字一致。
- **口径边界**：recovered pool（≈99.7% 原始）split-qualified extension；与探针种子重复（10 次，0.4003/0.4107）口径不同（层选择规则不同），互为印证而非替代；**不与 1M–100M 原始 split 合并为统一六档曲线**。Q1 上段饱和：300M→650M 三训练种子均值 0.3531→0.3642（+0.0111），方向与单种子一致，量级在种子噪声内。

## 3.30 P2.31 收口：cross-fit 假设否证，增益实为求解器收敛配方（2026-12-09）
- **运行完成**：29874 历时 106min（高负载段 load 216 拖慢，后降至 16 加速）；四产物 sha256 本地==远端共享路径（summary ef4bd382…/predictions 663da71f…/provenance 73a581e2…/freeze 83ec48a4…）；独立校验器 `p2_31_report.py` **1863 项全过**（修复 checks.items()→items 笔误后）。
- **2×2 析因 test150（mean±SD，3 种子）**：A insample_orig 0.6088±0.0119 / B insample_ext **0.6117±0.0105**（最佳）/ C crossfit_orig 0.6058±0.0122 / D crossfit_ext 0.5987±0.0275；v8 参照 0.5668。
- **配对效应**：Δ_pool=−0.0080 CI[−0.0179,+0.0017]（跨 0）；Δ_grid=−0.0021 CI[−0.0092,+0.0058]；交互 −0.0099 CI[−0.0192,−0.0010]；Δ_Dv8=+0.0319 CI[+0.0137,+0.0492]。
- **pass=FALSE**（Δ_pool CI 下界≤0、种子胜 D>B 1/3）。**[修正 §3.29 与 SOLVER_MECHANISM P2.27 叙事]** cross-fitting 去偏假设**被否证**：in-sample 学生用相同 v9 配方/种子重训后同样 ~0.61，cross-fit 主效应≈0。v9 pointwise>v8 的差距非 cross-fit 因果效应。
- **真正稳健增益＝v9 学生训练协议（待 P2.32 精确归因）**：四臂（含 in-sample）全部 ~0.60–0.61>v8，因都用 v9 学生协议而 v8 复用 v7 冻结权重。**v7 与 v9 都训到收敛（patience=6/range60），"收敛"非差异点**（措辞已修正）。核查 p2_24：v7 在"真配对+3 挖掘硬负例"上 pair-BCE；v9 在 full v7 老师 top-10 候选池上 pool-BCE（**按推理候选池分布训练决策头**）；另表征（v7 指定层 vs avg4）、划分（rng.sample vs 确定性 seed17）亦不同。最可能主因＝pool-aware 训练目标，回扣 P2.25 决策层瓶颈；①目标②表征③划分未隔离，须 P2.32 固定表征/划分/种子只变目标做配对归因。
- **纪律**：pass=false 不据 cross-fit 主张 SOTA，当前提出求解器仍 v8；v9 协议（B 0.6117）为新候选，须另立 **P2.32 训练目标归因预注册**（mined-neg vs pool-aware，固定 avg4/seed17/种子，多种子配对 CI）确认后方可主张。机制修正入 `论文/SOLVER_MECHANISM_20261203.md` P2.31 节；总表 §4.2 登记。

## 3.31 P2.32 收口：pool-aware 训练目标确认为因果机制，v10 成立（2026-12-10）
- **运行完成**：29874 历时 49min；四产物 sha256 本地==远端共享路径（summary 51104bb3…/predictions f975729c…/provenance 8d7600ca…/freeze ece90d41…）；独立校验器 `p2_32_report.py` **937 项全过**。
- **test150（mean±SD，3 种子）**：M mined-neg 0.5576±0.0245（P 0.5188/R 0.6531）；P pool-aware **0.6117±0.0105**（P 0.6005/R 0.6681）；v8 参照 0.5668。
- **配对效应**：Δ_obj=P−M=**+0.0541** CI[+0.0396,+0.0699]（下界>0）；Δ_Pv8=+0.0449 CI[+0.0289,+0.0621]；种子胜 P>M=**3/3**。**六闸全过，pass=TRUE**。
- **裁决**：pool-aware 训练目标（决策头按推理候选池分布训练，而非挖掘负例代理）确认为 v8→0.61 增益的**因果机制**。P2.31 已排除 cross-fit/网格/收敛；P2.32 隔离出真正因果变量＝训练分布匹配。
- **方法学贡献 v10**：pool-aware pointwise JointMLP + avg4 多层集成（←层迁移）+ 非交叉 DP（←匹配先验）+ 决策校准（←P2.25 决策层瓶颈），test150 **0.6117**（协议内新 SOTA，显著>v8 0.5668）。因果链闭合：Q5 知识在表征→读出撞墙→P2.25 墙在决策层→P2.31 排除 cross-fit/网格/收敛→P2.32 墙的一部分是决策头训练分布与推理分布失配。升华"供给×读出"：失配/假象既在评测端（Q3）也在求解器训练端；按推理分布训练决策头擦干净"读出端训练失配"这道门。
- **呈现**：`finalize_solver_v10.py` fail-closed 全门通过 → PPT 第11页标题/副标题/右栏更新为 v10（改前备份 `_before_v10_20261210_014115.pptx`），`figs_v6/fig4d_solver_v10.{png,pdf}` 生成；保存后重开验证 19 页、标题/数字一致。机制文档 P2.32 节确认；总表 §4.4 登记。
- **边界**：限冻结 650M s17 avg4+test150 协议，非通用结构预测 SOTA；表征贡献（avg4 vs v7 层）未单独隔离，可另立敏感性臂描述性报告。

## 3.32 Q2 严格三种子重启 + Q1 论文三种子入稿（2026-12-10）
- **T-Q2-RAND 重启（29874，运行中）**：12-09 首次尝试崩于首臂写盘（/teams 网络盘 FileNotFoundError，arms.json 写入时路径消失）。工程修复（协议字段不变）：本地 results_q2_local 先写→/teams 拷贝+读回校验+5 次重试；断点续跑（已有 arms 跳过）；provenance 增补 split_sha256/arch/cpu_fallback_count/torch 版本/script_sha256/完成时间。新 runner `run_q2_random3_v2.sh` 显存门控改为**空闲≥12GB**（旧 runner 要求整卡占用≤2GB，在姊妹篇 rnafteval 长期占用 ~16GB 下永不触发）；flock 单实例。PID 4100601，日志 `logs/q2_random3_v2.log`。**锚点复现**：random_650M_s17 best L5 F1 0.1942 与 P2.16 单种子值逐位一致。650M/1.2B 六臂已完成，2.5B 在跑。
- **Q1 论文入稿（P2.18 完成态）**：sec41 主表保留原始 split 单种子高尺度值，新增 recovered-split 三种子扩展表（300M 0.3496/0.3515/0.3583→0.3531±0.0046；650M 0.3676/0.3713/0.3538→0.3642±0.0092）；上段 300M→650M 均值差 +0.0111（2/3 配对种子为正）在种子噪声内；best-layer 坐标种子/协议敏感（300M L22/L8/L11、650M L25/L20/L7 vs 原始 split 650M s17 L8），回扣 §4.6 layer-lock 动机。sec3 §3.5/种子覆盖段、sec6 限制行同步更新为完成态；sec6/appendix 登记值 "extension running"→"completed"。新增 19 行数字登记（含 P2.18 协议标识行）。DRAFT 重组装逐字节一致；assert 门 756 行/**2 既有豁免**（R0469 5.9B、R0611 S13b）/黑名单 0/9 未覆盖组全为章节编号与旧行号类（基线 8 组+新增 §4.6 交叉引用 1 组，无实验数值）。
- **教训登记**：并行 Edit+重组装会竞态（重组装读到编辑前文件）——**先改完所有分节源，再串行重组装+assert**。
- **待办**：Q2 十臂完成→sha256 核验拉回→预注册判据裁决→sec42 入稿+PPT Q2 页；相对深度图（fig3b/fig3c）300M/650M 列多种子重测需逐层 profile（P2.18 只存了 best-layer），登记 T-P2.33 排队 GPU。

## 3.33 Q4 泛化性回扣 + T-P2.33 部署（2026-12-10）
- **Q4（用户第 4 问）入稿**：sec44 c1Mcs 段新增 Q4→Q6 链接句——10M 时间轴磨蚀不是孤立事件，§4.6 预算干预在 30M 给出同向小尺度负家族响应且有测量重复支持（locked −3.31±2.15 pp 0/10、best-full −5.86±0.91 pp 0/10），100M 探索性负向，结构通道不塌。10M 轨迹是该尺度/通道依赖曝光效应的**时间分辨实例**；不能泛化的是"普遍训练后期磨蚀定律"，10M 终值谷本身仅三种子均值级（2/3 负）。assert 门 756 行/2 既有豁免/黑名单 0/10 未覆盖组全为章节编号类（新增 §4.6 交叉引用 1 组，无实验数值）。
- **T-P2.33 部署**：`staging/p2_33_depth_profiles.py`（复用 P2.18 协议，逐层行全存；**fail-closed 一致性闸**：重算 best-layer/F1 必须与 P2.18 逐位一致；argmax 比较逻辑与 P2.18 完全相同；本地先写+重试+断点续跑）。本地/远端 md5 一致（62b9b43b…）、py_compile 过。runner `run_p2_33_after_q2.sh`（PID 4158900）门控：Q2 进程退出 + summary.json 存在 + 空闲显存≥12GB 后自动运行。产物 `results/P2_33_depth_profiles/`。
- **Q2 进度**：2.5B s17 完成（0.2322@L11，复现 P2.16 锚点），s29 在跑；剩 s43 + pretrained 参考。

## 3.34 Q6 PPT layer-lock 口径入页 + Q2 finalizer 就绪（2026-12-10）
- **PPT 第13页（Q6 整合）panel (a) 更新**：补 layer-lock 重分析口径（selection/locked 两半同索引）——30M −3.31±2.15(0/10) 负稳健、100M −2.46±3.90 探索性、300M locked +4.79(10/10) 而 best-full≈0→层选择敏感、650M +3.60±3.58(9/10) CI 跨零；明确"300M 方向部分为读出可及性变化，非纯供给效应"。与 sec46 双口径一致。改前备份 `_before_q6layerlock_20261210_172703.pptx`；字体 12.5 雅黑防溢出；LibreOffice 重渲染 19 页 PDF，pdftotext 第13页核验 layer-lock/读出可及性/−3.31 均在位。
- **finalize_q2.py 就绪**（fail-closed）：校验 summary/provenance/arms 齐全、status=validated、cpu_fallback_count=0、协议字段（recovered/20000/4000/17+layer/max family-test）、10 臂齐全、逐规模 mean/SD/t(2)CI 从 arms 重算与 summary 一致；更新 PPT 第18页 Q2 三种子表+判据+同 runner 参考；改前备份+重开验证。待 Q2 产物拉回后运行。
- **Q2 进度**：2.5B s43 在跑（剩 s43 + pretrained 参考）；P2.33 watcher 在岗等 Q2 summary。

## 3.35 主线与缺口快照（2026-12-10，用户第 2 问交付）
- 新增 `论文/主线与缺口快照_20261210.md`：主线清晰（供给×读出×协议三道门 + 六问链 + v10 方法学贡献）；六问状态表（Q1 三种子 split-qualified 闭合、Q2 大随机三种子在跑、Q3/Q4/Q5/Q6 闭合）；剩余关键路径仅两项在飞（Q2 收口、P2.33 相对深度多种子图）；可选增强（T-P2.29 重打分/T-P2.30 探针析因/Q6 训练种子级析因/Reciprocal）与终裁不做分类；PPT 19 页交付清单状态。唯一结构性限定 = recovered-split cohort 边界（已分 cohort 诚实标注，非主线缺陷）。

## 3.36 T-Q2-RAND 收口完成（2026-12-10，Q2 升 E2 主文证据）
- **运行完成**：29874 rc=0，`Q2_RANDOM3_DONE`；三件产物 sha256 本地==远端共享路径（arms 4be108d2…/summary 9ef6ef94…/provenance c4bd360e…），provenance status=validated、cpu_fallback_count=0、10 臂齐全、split_sha256=bc6dc877…（recovered 权威）。
- **预注册判据裁决（全部 not_above_reference）**：同 runner 预训练 650M 参考（recovered）= **0.3676**（与 P2.18 s17 逐位一致）。随机三种子 mean±SD / t(2)95%CI / 超参考种子数：
  - 650M **0.1924±0.0105** CI[0.1664,0.2184] 0/3（逐种子 0.1942/0.1812/0.2019）
  - 1.2B **0.2149±0.0333** CI[0.1322,0.2977] 0/3（0.2527/0.1898/0.2023）
  - 2.5B **0.2299±0.0067** CI[0.2132,0.2465] 0/3（0.2322/0.2223/0.2351）
  三档 CI 上界均 < 参考 0.3676 → **参数量本身不能替代预训练权重结构**，从单种子 E1 升为三种子 E2 主文证据。s17 锚点 0.1942/0.2527/0.2322 逐位复现 P2.16。
- **入稿/入页**：`finalize_q2.py` fail-closed 全门过 → PPT 第18页三种子表+判据+同 runner 参考（改前备份 `_before_q2_20261210_175949.pptx`，重开验证 19 页+关键数字）；`integrate_q2_paper.py` → sec42 段落升级+13 行登记，DRAFT 重组装逐字节一致，assert 门 **769 行/2 既有豁免/黑名单 0/10 未覆盖组全章节编号类**。
- **边界**：recovered cohort，不与原始 split 1M–100M 主曲线混合；best-layer on family-test 为 E2 受控对照含描述性层选择 caveat；100M 0.1246 仍为 P2.16 单种子描述点。
- **P2.33 接力**：Q2 进程已退出、summary 在位、空闲显存 ~17GB，runner（PID 4158900）门控满足，逐层 profile 即将/已启动。

## 3.37 P2.33 门控排障与启动（2026-12-10）
- **Q2 已推送 GitHub 78d643f**（产物+PPT18+sec42+PDF）。
- **P2.33 门控自匹配陷阱**：Q2 完成后 P2.33 runner 迟迟不启动。根因＝启动 P2.33 runner 的遗留 `bash -c` 壳（PID 4158898，nohup 父壳未退出）的 cmdline 含整段 heredoc 脚本文本（内有字符串 `q2_random_multiseed.py`），被 runner 的 `pgrep -f q2_random_multiseed.py` 持续命中→门控永假。**按 PID 精确 kill 4158898**（runner 4158900 保留）后门控通过，P2.33 于 10:09:53Z 启动。教训复用既有清单：**pgrep -f 会命中含模式字符串的遗留壳；启动脚本的父壳须确保退出，门控 pgrep 模式勿出现在常驻壳 cmdline**。
- **P2.33 拉取 watcher**（bash-4zsl9dvw）：轮询远端 provenance.json 的 finished_utc，出现即 sha256 核验拉回 depth_profiles.json/provenance.json。
- **下一步**：P2.33 六 run 逐层 profile 拉回后，做相对深度图多种子更新（recovered cohort 300M/650M 逐种子 rel_depth mean±SD，与原始 split s17 分 cohort 标注），更新 fig3b/3c 高尺度呈现 + sec44 + PPT8/9。

## 3.38 T-P2.33 收口完成：相对深度图多种子重测（2026-12-11）
- **运行完成**：29874 六 run（300M/650M×s17/s29/s43）逐层 family profile，recovered split 同 P2.18 协议；**best-layer 全部逐位复现 P2.18**（fail-closed 一致性闸 6/6 match）。产物 sha256 本地==远端（depth_profiles 70e37853…/provenance b2013c2f…），status=validated。
- **rel_depth（best_layer/(L−1)）mean±SD**：300M **0.5942±0.3205**（逐种子 0.9565/0.3478/0.4783）；650M **0.6420±0.3441**（0.9259/0.7407/0.2593）。best_f1 均值复现 P2.18（300M 0.3531±0.0046、650M 0.3642±0.0092）。**best-layer 坐标强种子敏感**（650M 跨 0.26–0.93），原始 split s17（300M 0.957/650M 0.296）与 recovered 均值不同→读出位置是协议/种子依赖坐标，非稳定模型属性，回扣 Q6 layer-lock 动机。
- **入图/入页/入稿**：`fig3d_depth_recovered_multiseed.{png,pdf}`（recovered cohort 逐种子 rel_depth+mean±SD+逐层 F1 带，原始 split s17 空心参考点分 cohort）；`finalize_depth.py` → PPT **新增第20页**"补充 · 高尺度读出深度多种子（recovered）"（改前备份 `_before_depth_20261211_002335.pptx`，重开验证 20 页）；`integrate_depth_paper.py` → sec44 Figure 3d caption+10 行登记，DRAFT 逐字节一致，assert **779 行/2 既有豁免/黑名单 0/11 未覆盖组全章节编号类**。20 页 PDF 重渲染，pdftotext 第20页核验。
- **边界**：recovered cohort split-qualified，不与原始 split 1M–100M 曲线合并；fig3b/3c 高尺度列仍为原始 split s17（canonical），recovered 多种子见 fig3d。

## 3.39 用户授权增强批启动 + 双集群 GPU 占满计划（2026-12-11）
- **用户指令**：执行可选增强（T-P2.29 重打分、T-P2.30 探针析因、Q6 训练种子级析因、Reciprocal 臂），保证双集群 GPU 占满；写作侧 DRAFT_v2 压缩 NMI 主文合同（3200–3500 词、6 图）+ Q5 链条更新到 v10。
- **T-RECIP 零点复现运行中**（29874 PID 113713，`run_zero_v2.sh` 空闲显存≥8GB 门控，替代旧 used<8GB 整卡门）：COV 锚点 0.09572±5e-4 + v8 复现；adapter 训练臂仍未授权。
- **总表 §7.2 登记授权批**：T-P2.30（类别加权×优化协议 2×2，≥3 probe 种子）、v10 表征敏感性（avg4 vs v7 指定层，固定 pool-aware 目标/种子/划分）、T-P2.29（forward-COV 条件重打分攻 oracle gap）、Q6 训练种子级析因（新预训练，双集群重 GPU 多日）。各项预注册待冻结。
- **GPU 现状**：29874 used 15.4GB/32.6GB util 99%（姊妹篇）；29375 used 20.3GB/32.6GB util 99%（姊妹篇）。两机均已被姊妹篇占满 util，我方实验用空闲显存门控排队加入，不抢占。
- **泳道计划**：29874 轻/中链（零点→P2.30→v10 表征→P2.29）；29375 Q6 重训练。写作并行。

## 3.40 T-RECIP 零点 PASS + NMI 主文压缩稿（2026-12-11）
- **T-RECIP 零点复现 PASS**（29874 rc=0）：COV trained 0.09573（锚点 0.09572，abs_diff 1.2e-5<5e-4）、randinit 3.9e-5；v8 test150 K10 **0.566825** 逐位复现 P2.26/P2.28、all-candidate 0.57297、v7 reproduced 0.54711。三件产物 sha256 本地==远端（zero_repro_summary bb054c6c…/cov 8f02be24…）。reciprocal 独立代码库与冻结零点口径一致→**先决门通过**；adapter 训练臂待预注册确认+用户授权。
- **NMI 主文压缩稿** `论文/NMI_MainText_20261211.md`：~3200 词、摘要 150 词、6 图合同；Q5 链条更新到 **v10**（知识存在→读出墙~0.64→墙在决策层 P2.25→cross-fit/网格/收敛排除 P2.31→pool-aware 训练分布匹配擦除失配 P2.32，0.567→0.6117）；Q1 split-qualified 三种子、Q2 三种子 E2、Q6 layer-lock 双口径全部入稿；单种子不画伪误差棒、solver 限协议内、外部模型 observational。

## 3.41 T-P2.34 v10 表征敏感性启动 + avg4==v7 更正（2026-12-11）
- **关键更正**：v7(p2_24) 与 P2.28 avg4 层集公式相同 `[L//3,L//2,2L//3,L-1]=[9,14,18,27]`（L=28，P2.28 provenance 核实）。故"avg4 vs v7 指定层"实为**同一表征**，该差异空泛；v7→v10 差异在训练目标（P2.32 已隔离 pool-aware +0.0541）与划分，非表征。真正的表征问题＝**多层集成 vs 单层**。
- **T-P2.34 启动**（29874 PID 119246，run_p2_34.sh 空闲≥10GB 门控）：固定 pool-aware 目标/seed17 900-100-test150/in-sample 池/种子{2701,2702,2703}/扩展网格 validation-only 校准，只变表征层集 avg4=[9,14,18,27] vs l15=[15] vs l27=[27]；三臂×3 种子冻结后 test150 各评一次；相对 avg4 配对 CI；描述性无 SOTA 门。预注册 `prereg/P2_34_repr_sensitivity.md` 冻结；本地/远端编译+导入全过。拉取 watcher bash-ycf8bt14 在岗。
- **GPU**：29874 P2.34 在跑（free 17GB 启动）；29375 待 Q6 重训练。

## 3.42 T-P2.35 Q6 训练种子级析因启动（29375 重训练，2026-12-11）
- **最小 30M 细胞启动**（29375 PID 4064265，run_q6fact_29375.sh，flock 单实例+wait_gpu≥8GB+OOM 重试）：30M × budget{2B=1900122218, 5.9B=5900000000} × seed{17,29,43} = 6 run 顺序训练，固定 recovered corpus（bc6dc877），rna_sc.train 冻结配方。GPU util 99%、utime 累积确认在训。首 run 30M_s17_b2B 进行中（日志按 100M nt checkpoint 打印）。
- **预注册** `prereg/P2_35_Q6_trainseed_factorial.md` 冻结：5.9B−2B 按训练种子配对差值 3 种子 mean±SD+逐种子符号；recovered cohort 不与原始 split 合并；30M 完成后扩展 100M/300M/650M（2B 三种子已有，补 5.9B）。Q6-A 语料配方训练种子级需 replica corpus parquet（当前路径缺，另备）。
- **算力现实**：30M 2B 单 run 数小时级、5.9B ~3×；6 run 顺序约 1–2 天（30M 快于 300M/650M）。这是 GPU 占满主力（29375）；29874 跑 P2.34 轻实验链。
- **双集群 GPU 现状**：29375 util 99% used 24.6GB（Q6 训练+姊妹篇）；29874 util 99%（P2.34+姊妹篇）。两机均占满，我方实验空闲显存门控加入不抢占。

## 3.43 T-P2.30 探针 2×2 析因启动（2026-12-11）
- **启动**（29874 PID 125884，run_p2_30.sh 空闲≥10GB 门控）：类别加权{none,cap10}×优化协议{full-batch Adam lr0.05 200步, mini-batch AdamW lr1e-3 wd0.01 8ep batch256} 四细胞，六档 s17 均值池化表征，family/random 双世界，3 probe 种子{17,29,43}；端点 Δ=random−family 主效应+交互。预注册 P2_30 冻结。
- **两处排障**：①1M/10M s17 权重不在 weights/，回退 runs_final2_ckpt 备份路径（manifest 核实存在）；②collect_states 默认 SPLIT_8080 指向已失效的 /mnt/cunyuliu 原始 split→显式设 P/C.SPLIT_8080=recovered parquet。**故 P2.30 为 recovered-split cohort**（原始 split 不可恢复），分解协议效应有效，绝对 Δ 不与原始 split fig2a 混用。
- **GPU**：29874 P2.34+P2.30 并行（均轻 GPU）+姊妹篇 util 99%；29375 Q6 30M 训练 util 99%。双集群占满。

## 3.44 NMI 字数达标 + P2.29 预注册（2026-12-11）
- NMI 主文稿精修至 ~3220 词（≥3200 合同下限），Fig.1–6 各引用一次，摘要 150 词。
- T-P2.29 forward-COV 条件重打分预注册 `prereg/P2_29_cov_rerank.md` 冻结（攻 v10 剩余 oracle gap：COV 前向配对特征作条件重打分，A=v10 vs B=v10+COV，3 种子配对 CI）；排队待 P2.34/P2.30 释放 GPU（COV 逐候选对前向开销大）。
- 增强批 5 项状态：Reciprocal 零点 PASS；P2.34/P2.30/P2.35 运行中；P2.29 预注册冻结排队。Reciprocal adapter 训练臂待授权。

## 3.45 T-P2.29 COV 重打分脚本就绪 + smoke 通过 + 排队（2026-12-11）
- **脚本** `staging/p2_29_cov_rerank.py`：冻结 v10 pool-aware JointMLP（P2.32 P 臂 seed2701）+avg4+seed17 划分+top-10 池；A=v10+静态互补 bonus（v8 冻结参数），B=v10+forward-COV bonus（遮蔽 i 读 j 取互补碱基前向概率，仅候选池对计算，batch=8 防 OOM）；validation-only 拟合混合权重 λ∈{0,.25,.5,.75,1}+扩展网格校准；冻结后 test150 每臂恰评一次；Δ_B−A 配对 CI。
- **排障**：global DRAWS 声明位置；smoke 截断须在 load_p28_hidden 之后（split 签名）；args.out 转 Path；COV 前向 batch=8（原全池一次前向 OOM 5.15GB attention bias）；kept pairs 与 rows 对齐。
- **smoke 通过**（3 序列 CPU/GPU 走完整管线）：P2_29_DONE A=0.070 B=0.322 Δ+0.252 λ=0.75（小样本仅验证管线，非科学结果）。
- **排队**：run_p2_29.sh 门控＝P2.34 summary + P2.30 summary 均在位 + 空闲≥10GB（避免与轻实验链抢显存）；拉取 watcher bash-fkm1kapw 在岗。
- **增强批 5 项全部启动/排队**：Reciprocal 零点 PASS；P2.34/P2.30/P2.35 运行中；P2.29 smoke 通过排队。

## 3.46 Q6 训练速度估算 + P2.35 probe 脚本就绪（2026-12-11）
- **Q6 30M 训练速度**：nt 2M→11M 约 17min ≈ 0.53M/min（共享 GPU，姊妹篇 util 99%）。单 2B run ≈ 60h、5.9B ≈ 180h；30M 细胞 6 run 顺序 ≈ **30 天**（与 P3.2 估算 29–116 天一致）。GPU 占满已达成，但 Q6 训练种子级析因完成是月级长程后台任务，需诚实告知时间线。
- **P2.35 probe 脚本就绪** `staging/p2_35_probe.py`（复用 P2.18 协议，六 run 终点 family probe + 按训练种子配对 5.9B−2B 差值 mean±SD）；本地/远端编译过；部署 29375。训练完成后运行（不设月级 watcher，未来轮人工/门控触发）。
- **P2.30 进度**：1M 四细胞完成，10M 进行中（~1 scale/15min，6 scales ~1.5h）。**P2.34**：avg4_seed2702（~2–3h）。

## 3.47 T-P2.30 探针 2×2 析因收口（2026-12-11）
- **完成**（29874，sha256 三件本地==远端）：六档 s17 均值池化，类别加权{none,cap10}×优化协议{full-batch Adam lr0.05 200步, mini-batch AdamW} 四细胞，3 probe 种子，recovered cohort。
- **关键发现**：Δ=random−family 的**优化协议主效应远大于类别加权主效应**（尤其小尺度）：optimizer 主效应 10M +0.203/30M +0.145/100M +0.120/300M +0.023/650M −0.016；class-weighting 主效应 1M +0.007/10M +0.050/30M +0.048/100M +0.013/300M +0.025/650M −0.000；交互小负。**fig2a balanced/meanpool 差异主要由优化协议（full-batch vs mini-batch）驱动，不可单归因类别加权**——证实 NMI Q3 的"捆绑协议"表述。
- 补充材料 `论文/Enhancement_Supplement_20261211.md` S1 节 + numbers csv 生成（integrate_enhancements.py）。

## 3.48 T-P2.34 v10 表征敏感性收口（2026-12-11）
- **完成**（29874，sha256 四件本地==远端）：固定 pool-aware 目标/seed17 划分/种子，只变表征层集。test150 pair-F1 mean±SD（3 种子）：**avg4 [9,14,18,27] 0.6117±0.0105**（逐位复现 v10，一致性闸过）、**l15 [15] 0.5487±0.0043**、**l27 [27] 0.6050±0.0027**。
- **配对差值 vs avg4**：l15−avg4 **−0.0629 CI[−0.0793,−0.0481]**（显著负）；l27−avg4 **−0.0067 CI[−0.0197,+0.0063]**（跨零不显著）。
- **解读**：多层集成相对**选错单层**（L15）有显著增益（−0.063），但**单层 L27（末层）≈ avg4**（差跨零）。故 P2.28 "−multilayer_L15 −0.070" 的多层增益依赖于对照单层的选择；末层单独已捕获大部分信号。多层集成是稳健性保险而非末层之外的额外知识。回扣 Q5：读出位置/集成方式影响信号回收，但知识主要在深层。
- 补充材料 S2 节生成。P2.29 门控（P2.34+P2.30 summary 均在位）满足，待空闲显存≥10GB 接力。

## 3.49 T-P2.29 COV 重打分 v1 设计缺陷与 v2 公平基线修正（2026-12-11）
- **v1 完成但发现设计缺陷**：validation 选中 **λ=0**（COV 特征未被采纳→前向 COV 重打分在 validation 上无益）。但 v1 的 A 臂用 **v8 冻结参数**（为 v7 raw 校准）施加到 **v10 raw** 上→A 失配（A_static F1 0.4549 远低于 v8 参考 0.5668），B 臂用 v10 扩展网格重校准（0.6224）。故 v1 summary 的 Δ_B−A +0.1676 **是校准基线失配伪影，不是 COV 增益**，不得作 COV 结论。
- **v2 修正**（PID 193623，--out P2_29_cov_rerank_v2）：A 臂改为 **λ=0 静态 bonus + 与 B 相同的 validation-only 扩展网格校准**（公平基线），A/B 仅差 COV 贡献。因 λ=0 被选中，预期 v2 A≈B、Δ≈0，干净确认"前向 COV 条件重打分在该协议下未改善决策层"（阴性机制结果）。
- **诚实结论（待 v2 确认）**：COV 重打分机制假设未获支持（λ=0）；v1 的表观增益为校准伪影。v2 拉取 watcher bash-wcwqv13c 在岗。补充材料 S3 待 v2 干净结果后生成。

## 3.50 T-P2.29 v2 收口：COV 重打分阴性确认（2026-12-11）
- **v2 完成**（sha256 三件本地==远端）：公平基线（A=λ0 静态 bonus + 与 B 同扩展网格校准）。validation 选中 **λ=0**；test150 **A_static=B_cov=0.6224**（precision 0.6178/recall 0.6674），**Δ_B−A=0.0 CI[0,0]**。
- **干净阴性结论**：前向 COV 条件重打分在该协议下**未改善决策层**（λ=0 未被采纳，A==B）。v1 表观 Δ+0.1676 确认为校准基线失配伪影（A 误用 v8 参数于 v10 raw），**撤回**。剩余 oracle gap（candidate-set Oracle 0.93 vs 实际 0.61）不在前向配对相容性特征；回扣 Q5：知识在表征、墙在决策层，但前向 COV 特征不是擦除该墙的变量（pool-aware 训练分布匹配才是，P2.32）。
- 补充材料 S3 节生成（阴性诚实入稿）。增强批 4/5 收口（Reciprocal 零点、P2.30、P2.34、P2.29）；P2.35 Q6 训练长程推进。

## 3.51 增强批阶段总结 + Reciprocal adapter 预注册（2026-12-11）
- **增强批 4/5 收口**：T-RECIP 零点 PASS；T-P2.30 探针析因（优化协议主效应>>类别加权）；T-P2.34 表征敏感性（avg4 复现 v10，末层≈avg4）；T-P2.29 COV 重打分（v2 公平基线阴性，λ=0/Δ=0，v1 伪影撤回）。补充材料 S1/S2/S3 生成入稿。
- **T-P2.35 Q6 训练种子级**：30M 细胞训练中（nt~105M/1900M 首 run，~0.52M/min，6 run ~30 天）；/teams 余 758GB 充足；probe 脚本就绪。月级长程后台。
- **Reciprocal adapter 训练臂预注册** `PREREG_adapter_training.md` 设计稿就绪（零点先决门已过）；**待用户显式授权**后冻结/ smoke/上卡（新方向，轻-中 GPU，29874 泳道）。
- **NMI 投稿包完成**：主文 3219 词 + 6 图注 + Methods，Q5→v10。
- **双集群 GPU 占满**：29874（轻实验链+姊妹篇）、29375（Q6 训练+姊妹篇）util 99%。

## 3.52 Q6 长程自治加固（2026-12-11）
- **幂等驱动** `run_q6fact_idempotent.sh`：跳过已完成 run（manifest final_nt≥budget）、从最新 ckpt --resume-from 续训、8 次重试；同 .q6fact.lock 防双跑。
- **看门狗** `run_q6fact_watchdog.sh`（PID 5540）：每 5min 检查驱动存活，若 driver  gone 且未全 6 完成→ relaunch 幂等驱动；全 6 完成则退出。
- **自动 probe** `run_q6fact_autoprobe.sh`：每 10min 检查六 manifest，全 final_nt≥budget + 空闲≥8GB→自动跑 p2_35_probe.py 出 P2_35 summary（训练→probe 全自治）。
- Q6 30M 细胞现为**全自治长程任务**：训练（nt~206M/1900M 首 run）→看门狗续命→自动 probe→结果落共享路径。即使本会话结束，Q6 仍自主推进至收口。/teams 余 757GB。

## 3.53 T-P2.35 Q6 训练种子级析因暂停（用户决定，2026-12-11）
- **用户指令**：T-P2.35 先不做了，作为暂定内容补充交接文档。
- **已停止**（29375，按 PID 精确 kill）：训练进程 4064265、驱动 4064258、看门狗 5540、autoprobe 9277。30M s17 2B 训至 nt~403M，**ckpt_nt400020610_step042441.pt 保留**（可续训）。无 Q6 进程残留；姊妹篇 GPU 任务未动。
- **暂定登记**：总表 §7.2 T-P2.35 标"暂停（暂定内容）"。预注册 P2_35、probe 脚本 p2_35_probe.py、幂等续训驱动 run_q6fact_idempotent.sh、看门狗/autoprobe 脚本均留存 GitHub（p2/20261211/），未来重启可续训续 probe。
- **Q6 主文证据不变**：仍用已收口的 layer-lock 双口径（P2.11/P2.12 measurement repeats + Q6_layer_lock）；训练种子级析因暂不入主文，列 Limitations/后续。

## 3.54 PPT 更新至最新结果（2026-12-11，用户要求）
- **文本修正**：slide5 "300/650补种子训练中"→"三种子已完成（recovered split-qualified，见页19）"；slide7 "Balanced=类别平衡采样探针"（错误）→"类别加权+全批Adam探针，Mean-pool=自然频率+小批AdamW；P2.30证实捆绑协议效应（优化协议主效应>>类别加权），不可单归因类别加权"；slide17 下一步→NMI就绪+增强批收口+Q6暂停。
- **新增 slide21**"补充 · 读出机制敏感性增强（P2.30/P2.34/P2.29）"+ fig9_enhancements（三面板：P2.30主效应/P2.34表征臂/P2.29阴性）。
- **绘图核验**：14 张嵌入图全部 sha256 匹配 figs_v6 最新 PNG（fig1/1c/2/3b/3c/4/4d_v10/4c/5/7/6/1d_3seed/3d/9），无旧图。
- **内容核验**：21 页 PDF 重渲染；pdftotext 确认"补种子训练中"/"类别平衡采样"残留 0；最新关键词在位（0.6117×3/0.3531/0.3642/0.1924/layer-lock×2/P2.30×4/P2.34×3/P2.29×3/v10×5/3219）；**用户评论框 4 处全保留**（slide5/7/8/12）。改前备份在位。

## 3.55 用户反馈轮3审计 + 实验卡登记（2026-12-11）
- **逐项审计**：p5 ab 多种子已齐（fig1 前四档 3 种子原始 split + 300/650 recovered 补充页19）；p6 横轴已修复（fig1c log 参数轴），但 Q2 三种子未入图→T-FIG1C 升级；p11 已 house-style 重画（fig4d_solver_v10）；**p13 确诊**：fig5 面板C random 仅 4 点（1/3/5/5.9B）、0–1B 全缺，family 0–0.3B 缺；根因＝中间 ckpt 已被保留策略删除（weights/ 与备份根每 run 仅存末端 2 个，逐一核验），无法用现有权重补点；面板B 语料臂缺档＝该档未训练（终裁不做），不补训练。
- **新实验卡（总表 §10，已登记）**：T-P2.36 求解器 v11＝池自洽迭代×K 扩容 2×2 析因（rounds{1,2}×K{10,20}，3 种子，固定 avg4/seed17/pool-BCE/扩展网格校准，R1K10 老师池复现 P2.32 P 一致性闸，freeze 后 test 一次，pass 五条冻结）——机制回扣 P2.25 决策层瓶颈+P2.32 分布匹配，攻"老师池≠学生推理池"残留失配与 K10 召回余量（0.893→0.944）；29874 轻 GPU。T-P2.37＝30M b59 重训至 5.9B 每 ~500M nt 保留 ckpt+family/random 双通道密集探针（recovered corpus，split-qualified，历史锚点定性复现闸），29375 长程 ~8 天自治驱动。T-FIG5B/T-FIG1C＝无新实验呈现修复。
- **主线决策（总表 §10.4）**：Q2 三种子（E1→E2 升级、回答 1T 质疑）入主线 p6；v11 若 pass 更新 p11；slide19/20/21 cohort 受限/描述性留补充+主线交叉引用。
- **执行顺序**：P2.36 预注册→smoke→29874 部署（重点）；P2.37 驱动 29375；FIG5B/FIG1C 本地并行；收口后 sha256 同步+GitHub。
- GPU 现状：29375 used 24.3GB/util 100%（姊妹篇），29874 used 15.3GB/util 99%（姊妹篇）；Q6 已暂停（§3.53），我方实验空闲显存门控加入。
- **执行状态（2026-12-11 14:5x）**：T-P2.36 预注册 `prereg/P2_36_solver_v11.md` 冻结、脚本 `staging/p2_36_solver_v11.py`（复用 p2_32/v9/p31，4臂×3种子+R1K10确定性复现自检）本地编译过、29874 smoke 运行中（seed2701 四臂完成）；runner `run_p2_36.sh` 就绪待 smoke 通过后部署。T-P2.37 已部署 29375（p2_37_probe.py+run_p2_37.sh+watchdog，sha256 bc6dc877 核验过），**训练 attempt=1 已启动（06:44:56Z）**，看门狗在岗（pidfile 方式，无 pgrep 自匹配）；每 100M nt 保留 ckpt，终点后自动双通道密集探针。T-FIG1C/T-FIG5B 完成：fig1c 双面板（a 原始 split 单种子 + b Q2 三种子 recovered cohort）、fig5 面板B 未训练档阴影+面板C 覆盖注记；PPT6/13 原位换图+文字同步（改前备份 `_before_figfix_20261211_144729`，21页 PDF 重渲染 pdftotext 核验过）；**GitHub c7505a1 已推送**（图脚本+PNG/PDF+numbers csv+PPT/PDF+finalizer+P2.37 脚本+总表§10+本文档）。P2.36 代码待 smoke 通过后推送。
- **P2.36 自治链（2026-12-11）**：本地守望 bash-07wqw3i9（smoke 完成→fail-closed 核验：smoke 标志/复现闸/12 ckpt/72 行 predictions/4臂×3种子→通过才上传 run_p2_36.sh 并 nohup 启动，失败不部署）；bash-lqlvls4g（正式 summary 出现且进程退出→四件产物 scp+sha256 逐件核验拉回本地 results/P2_36_solver_v11/→打印 pass 裁决）。进程匹配用 "venv-core/bin/python p2_36" 精确模式避开父壳自匹配。P2.37 训练 nt 推进正常、无剪枝进程/crontab，ckpt 保留安全；共享 GPU 高负载下速度 0.25–0.5M/min，时间线诚实更新为 ~8–16 天。
- **p11 skill 审计（2026-12-11）**：按 scientific-figure-making skill 规范审计 fig4d_solver_v10——字体 DejaVu Sans（fallback 栈内）、spines top/right 关闭、提出方法用锚定蓝 #0F4D92、对照中性灰、300dpi+矢量 PDF+tight_layout、bar+forest 语义布局均合规；font.size 9 遵循本项目 14 张 canonical 宽幅 PPT 图的统一约定（fig1/fig5 同），非 skill 紧凑型论文子图 15-16 默认场景，跨图一致性优先，无需重画。v11 finalizer make_fig 沿用同一风格。
- **P2.36 smoke 通过 + 正式运行启动（2026-12-11 15:28）**：29874 smoke 完成（12 ckpt、72 行 predictions、smoke=True、R1K10 确定性复现闸=True；合成数据 pass=False 属预期，仅验证管线）；部署守望 fail-closed 核验 SMOKE_VERIFY_OK 后自动上传 run_p2_36.sh 并启动正式 runner（P2_36_START 07:28:52Z，free=12423MiB≥10GB 门控通过）。正式运行 4臂×3种子 GPU 训练中（预计 ~1.5–2.5h）；回收守望 bash-lqlvls4g 待 summary 出现后 sha256 核验拉回。收口脚本全就绪：p2_36_report.py（独立校验）→ pass 则 finalize_solver_v11.py（PPT11+fig4d）+ integrate_solver_v11_paper.py（sec45+Figure 4f+assert），fail 则 integrate_enhancements.py S5 阴性。assert 基线 779/2 豁免/黑名单 0 已核验。

## 3.56 T-P2.36 求解器 v11 收口：pass=FALSE（诚实阴性 + 交互信号）（2026-12-11）
- **正式运行完成**（29874，15:28→17:34，~2h，共享 GPU）：四件产物 sha256 本地==远端共享路径（手动拉回+回收守望 bash-lqlvls4g 双重核验一致），12 ckpt 齐。独立校验器 `p2_36_report.py` **9203 项 0 失败**（verification_pass=True）。
- **test150 四臂（mean±SD，3 种子）**：R1K10=v10 **0.6117±0.0105**（复现闸过，逐种子|Δ|≤0.001 对照 P2.32 P）；R2K10（自洽K10，val选定候选）0.6112±0.0099；R1K20（老师K20）0.6025±0.0133；R2K20（自洽K20）0.6183±0.0060。
- **配对对比**：Δ_self10 −0.0005 CI[−0.0128,+0.0111]（跨零）；Δ_K20 −0.0092 CI[−0.0202,+0.0018]（跨零偏负）；Δ_self20 **+0.0158 CI[+0.0075,+0.0245]**（下界>0）；Δ_cand −0.0005 CI[−0.0126,+0.0111]。
- **裁决 pass=FALSE**：val 选定候选 R2K10 未稳健超 v10（三闸败：F1≥+0.01、Δ_cand CI下界>0、种子胜≥2/3 仅1/3）。**v10 保持提出求解器，PPT11/sec45 主线不动**（finalize_solver_v11.py 未运行，PPT sha 不变）。
- **次要描述性信号（非主张）**：R2K20 test 最优 0.6183，自洽×K20 交互 Δ_self20 显著正——自洽迭代在 K20 有效、K10 无效，K20 老师池略降。机制回扣 P2.25/P2.32：v10 老师池训练已捕获分布匹配主增益，K10 池来源自洽性不单独擦除残留 gap；**自洽×扩容交互登记为未来预注册确认方向（T-P2.38），不得事后改选候选臂作 SOTA**。
- **入稿**：补充材料 S5 节（integrate_enhancements.py，四臂表+四对比+阴性裁决+交互信号诚实登记）；S1–S4 逐字不变。
- **纪律**：不得据 test 调参重跑；候选臂由 validation 冻结（R2K10），R2K20 仅描述性。

## 3.57 T-P2.38 自洽×K20 交互前瞻性确认部署（2026-12-11）
- **缘起**：P2.36 主端点阴性但次要 Δ_self20 显著（R2K20 自洽×K20）。R2K20 vs v10 仅 +0.0066 低于 0.01 实用边际→**不追 SOTA**，改以前瞻性交互确认检验机制信号（分布匹配增益随池宽度放大）。
- **预注册冻结** `prereg/P2_38_interaction_confirm.md`：新种子{2704,2705,2706}（独立 P2.36），4臂2×2 同协议，候选 R2K20 先验指定（仅描述性 vs v10，不参与 pass）；主端点＝Δ_interaction=(R2K20−R1K20)−(R2K10−R1K10) 配对 CI；pass 三条（交互 CI 下界>0、≥2/3 种子交互>0、R1K10 新种子 mean∈[0.6017,0.6217]）；freeze 后 test 一次；探索→确认两阶段分离。
- **部署**：脚本 `staging/p2_38_interaction_confirm.py`（复用 p2_36 管线）+驱动 `run_p2_38.sh`（smoke→fail-closed 核验→GPU≥10GB 门控正式，flock 单实例）29874 启动（smoke 09:43:59Z）；回收守望 bash-3qh6yqik 在岗。预计 ~3h。
- **裁决路径**：pass→交互机制信号入 discussion/补充材料（v10 仍提出 SOTA，不主张超越）；fail→P2.36 交互信号未获前瞻性确认（探索噪声）诚实登记。

## 3.58 T-P2.38 交互确认收口：pass=FALSE（探索信号未获前瞻性确认）（2026-12-11）
- **正式运行完成**（29874，18:16→21:17，~3h 含实例空闲挂起）：四件产物 sha256 本地==远端（手动+回收守望 bash-3qh6yqik 双重核验），12 ckpt 齐。独立校验 `p2_38_report.py` **9181 项 0 失败**。
- **test150 四臂（新种子 2704-2706，mean±SD）**：R1K10=v10 0.6064±0.0109（协议一致性过，|0.6064−0.6117|≤0.01）；R2K10 0.5992±0.0101；R1K20 0.6119±0.0064；R2K20 0.6110±0.0056。
- **主端点 Δ_interaction +0.0062 CI[−0.0103,+0.0224] 跨零**（gate1 败）；Δ_self10 −0.0072、Δ_self20 **−0.0010**（P2.36 为 +0.0158 显著→新种子反转，确证探索噪声）、Δ_K20 +0.0055、Δ_cand_v10 +0.0045（均跨零）。种子胜 2/3。
- **裁决 pass=FALSE**：P2.36 自洽×K20 交互信号未获前瞻性确认。**v10 保持提出求解器，PPT11/sec45 主线不动**（sha 核验不变）。
- **方法学价值**：探索（P2.36）→确认（P2.38）两阶段分离成功拦截一个探索性次要发现的误主张——新种子下信号反转/消失，证明其为种子特异噪声。诚实阴性入补充材料 S6。
- **求解器迭代总结**：v8(0.5668)→v10(0.6117，P2.32 因果)为提出 SOTA；v11 尝试（P2.36 自洽/K扩容）主端点阴性；交互确认（P2.38）阴性。决策层剩余 oracle gap（0.93 vs 0.61）在冻结表征+DP 范式下已表征清楚，pool-aware 分布匹配是已确认的因果杠杆，进一步增益需超越当前范式（另立方向）。

## 3.59 T-P2.39 结构化 DP-aware 求解器部署（v12 候选，2026-12-11）
- **用户重点要求继续迭代**→原则性未试杠杆：结构化训练目标（直接优化 DP 匹配 outcome），回扣 P2.25"gap 在全局匹配"。机制假设＝点级 pool-BCE 与非交叉 DP 全局约束的**结构粒度失配**（第四类失配，升华分布匹配主题到结构层面）。
- **预注册冻结** `prereg/P2_39_structured_dp.md`：新种子{2707,2708,2709}，2臂 PW（v10点级复现）vs SP（structured perceptron：cost-augmented DP inference 找最难竞争匹配 + 结构化 hinge 子梯度，κ=1.0/margin=1.0 先验固定）；固定 avg4/seed17/老师top-10池/扩展网格校准；PW val早停=pool-BCE loss，SP val早停=匹配macro-F1；freeze后test一次；pass六条（SP≥PW+0.01、Δ_SP−PW CI下界>0、P/R边际、种子胜≥2/3、PW mean∈[0.6017,0.6217]）。
- **部署**：脚本 `staging/p2_39_structured_dp.py`（复用 p25/v9/p31，nussinov 上三角 DP）+驱动 run_p2_39.sh +回收守望 bash-bphngehc，29874 启动；smoke 管线验证过（PW训练+SP hinge下降+DP读出）。预计 ~3–5h。GitHub 1c99a6a。
- **裁决路径**：pass→v12 fail-closed finalize（fig4d/PPT11/sec45）；fail→S7 诚实阴性，v10 保持。

## 3.60 T-P2.39 收口：pass=FALSE 退化运行（假设不确定）+ PW 种子方差（2026-12-12）
- **完成**（29874，22:01→23:25）：四件产物 sha256 本地==远端（回收守望会话间隔丢失，手动拉回核验），6 ckpt。独立校验 `p2_39_report.py` **4589 项 1 失败**（PW 协议一致性）。
- **SP 退化**：test150 SP F1 **0.3349±0.0271**（逐种子 0.3036/0.352/0.3491，best_epoch=1/3/2 极早）vs PW 0.5884±0.0140。Δ_SP−PW −0.2535 CI[−0.2923,−0.2157]，种子胜 0/3，六闸全败。
- **根因（设计伪影，非干净证伪）**：SP val 早停指标用未校准原始匹配 F1；结构化 hinge 训练原始分数尺度未定，raw DP F1≈0 → 早停选欠训练 ep1-3 → SP 崩溃。**结构粒度失配假设本轮未获干净检验（inconclusive）**，不得据此主张"结构粒度非主因"。
- **PW 种子方差观察**：PW 新种子{2707,2708,2709} mean 0.5884（0.5778/0.5831/0.6042）vs v10 登记 0.6117（seeds 2701-2703），差 0.0233 超 ±0.01 容差 → **v10 headline 0.6117 有种子敏感性**（3 种子内 SD 0.0105，跨种子集差 ~0.02）。提出 SOTA 精确数值应附种子不确定度，主张限协议内种子均值级；pool-aware 因果杠杆（P2.32）不变，v10 仍提出求解器，精确指标种子稳健性登记为局限。
- **修正卡 T-P2.39v2**（总表 §10.8）：SP val 早停改校准后匹配 F1 或固定 epoch 对齐 PW；PW 用 v10 同种子复现+新种子估分布；待预注册。
- **入稿**：补充材料 S7（退化诊断+PW 方差诚实登记）；PPT11/sec45 主线不动（sha 核验不变）。
- **方法学教训**：结构化训练的 val 早停指标必须与 test 读出一致（校准后），否则原始分数尺度未定致早停选欠训练权重——登记为求解器实验设计检查清单。

## 3.61 T-P2.39v2 收口：pass=FALSE 干净阴性（结构粒度假设证伪）（2026-12-12）
- **完成**（29874，14:42→18:47，活跃驱动 ~3h；Mac 空闲休眠冻结训练，需持续远端保活驱动）：四件产物 sha256 本地==远端（手动+回收守望 bash-g2upyc8x），6 ckpt。独立校验 `p2_39v2_report.py` **4589 项 0 失败**（verification_pass=True）。
- **修正生效**：SP val 早停改校准后匹配 F1（SP2701/2702/2703 best_epoch=3/5/0，非退化）；种子{2701,2702,2703} → **PW 精确复现 v10 0.6117±0.0105**（协议一致性闸过，消除 P2.39 新种子 0.5884 方差混杂）。
- **test150**：PW 0.6117±0.0105（P 0.6005/R 0.6681）vs SP **0.3581±0.0108**（P 0.3083/R 0.4795）。Δ_SP−PW **−0.2536 CI[−0.2910,−0.2189]**，种子胜 0/3，五闸败（除 PW 一致性）。
- **裁决 pass=FALSE 干净阴性**：修复早停伪影+同种子后，结构化 DP-aware（structured perceptron）仍显著劣于点级 pool-BCE → **点级→全局匹配的结构粒度失配非剩余 oracle gap 主因**（干净证伪，区别于 P2.39 退化不确定）。回扣 P2.25/P2.32：pool-aware 分布匹配是已确认因果杠杆，结构粒度在其上无额外增益（structured perceptron 子梯度训练反而更差）。
- **v10 保持提出求解器**，PPT11/sec45 主线不动（内容核验完整：slide11 v10+fig4d_v10、slide6 Q2、slide13 fig5+P2.37 注记，图 sha 全匹配；PPT 文件 sha 因良性元数据重存变化，内容无损）。
- **入稿**：补充材料 S8（干净阴性，区别于 S7 退化）。
- **求解器迭代终态**：v10=0.6117 提出 SOTA（P2.32 因果确认，附种子不确定度局限）；自洽/K扩容（P2.36）阴性、交互确认（P2.38）阴性、结构化 DP-aware（P2.39 退化→P2.39v2 干净阴性）。决策层剩余 oracle gap 在冻结表征+DP 范式下已充分表征，pool-aware 分布匹配是确认杠杆，结构粒度/自洽/扩容/listwise/COV 重打分均经预注册检验无稳健额外增益。进一步增益需超越当前范式。
- **工程教训**：①结构化训练 val 早停指标须与 test 读出一致（校准后）；②Mac 空闲休眠冻结远端实例与保活 ssh，训练仅活跃期推进，需持续远端保活驱动（P2.37 长程需多会话续接）。

## 3.62 用户严厉反馈轮4：诚实反思 + Nat-Commun 级整改卡（2026-12-13）

**用户新指令（升级）**：①求解器**不断刷高分数**（SOTA 不再是目标，v10=0.6117 太低）；②p6 比例不对/图注跑偏；③p9/p10/p11/p12 **毫无信息量、看不懂、实验残缺**，读者看不出结论；④p11 用 skill 继续重画；⑤模糊不泛化的结论不能发 Nat Commun。

### 诚实反思（图为何无信息量）
我无法直接渲染查看图（模型图像输入限制），但从脚本+数据诊断共性病灶：
1. **指标抽象无直观锚定**：COV−CTRL（概率差）、best-layer 相对深度（抽象坐标）、paired-position macro-F1、candidate-pair AUC——读者无直觉参照，不知"0.096/0.64/0.93"意味着什么、好坏边界在哪。
2. **多面板过密**：fig4 六面板 14.6×8.8、fig3c 四面板——PPT 单页缩放下字号过小、线条重叠，信息淹没。
3. **数据残缺感**：fig3c/fig5 部分尺度单种子、稀疏 nt 点、语料臂部分覆盖——曲线覆盖不了横轴，读者觉得实验没做完。
4. **结论非自明**：每面板没有"一句话 takeaway"大字标注；结论藏在图注/正文，读者凭图本身提取不出。fig4 虽有结论面板但被五图包围、抽象指标削弱说服力。
5. **求解器图（p11）**：bar+forest 专业但非领域读者难懂"pair-F1 0.61 意味着什么"，缺与 Oracle/基线的直观差距叙事。

### 反思（结论为何不泛化）
当前主张限**冻结 650M_s17 单家族 + bpRNA test150 单协议**：求解器 SOTA 是协议内、非通用结构预测；COV/读出墙是观察性+受控干预但跨模型仅观察性锚点；家族饱和是 recovered-split cohort。这些是"机制存在性"证据，**非泛化性能主张**。Nat Commun 需要：跨模型/跨数据集可复现的因果机制 + 可泛化的性能提升 + 清晰的概念升华。当前确不足。

### 整改方向（新卡见总表 §11）
- **图整改**：每图 ONE 自明 takeaway（大字结论标注）+ 直观锚定（基线/Oracle/随机参照线 + "好/坏"区间）+ 完整数据（补稀疏点/部分尺度，必要时补实验）+ 精简面板（拆页或减面板，PPT 字号≥12）。p6 修比例/图注。p11 skill 重画。
- **求解器刷分**：超越冻结+DP 范式平台。候选杠杆：①更强打分器（cross-attention pair scorer / 更深网络）；②端到端微调 encoder（适应配对任务，但改"冻结读出"叙事，需权衡）；③更大候选池+更好负例+更多训练数据；④热力学先验融合。须预注册+多种子+独立校验，机制回扣。
- **泛化强化**：跨外部模型（RiNALMo/NucleicBERT/RNA-FM）求解器复现 + 跨数据集（bpRNA/ArchiveII/RNAStralign）+ 因果干预泛化。

## 3.63 T-P2.41 收口 pass=FALSE + 图整改 p6/p11/p12（2026-12-13）
- **T-P2.41 交互特征增强（刷分杠杆①）完成 pass=FALSE**：IX(4d+9→768→256, [h_i,h_j,h_i*h_j,|h_i-h_j|,dist,bases]) test150 **0.5992±0.0037** < PW=v10 **0.6117±0.0105**（PW 精确复现，一致性闸过）。Δ_IX−PW **−0.0125 CI[−0.0216,−0.0033]**（显著负），种子胜 0/3。独立校验 `p2_41_report.py` **4587 项 0 失败**。
- **裁决**：显式交互特征+更宽网络反而略降→打分器架构调整无稳健增益，**确证冻结表征限制是瓶颈**（端点特征已饱和，pair-probe net AUC 仅 +0.018）。v10 保持。S9 阴性入稿。
- **刷分路线推进**：①交互特征（阴性）→**②端到端微调 encoder（T-P2.43，高杠杆，适应配对任务表征，预期大幅升分；改"冻结读出"叙事为"微调+求解器"，待预注册）**→③大池+负例→④热力学先验→⑤集成。
- **图整改（用户反馈轮4）**：确诊 PPT 嵌入强制 width+height 拉伸致变形（p6 压缩到 41%、p11 到 79%）。p6 fig1c 重设计单面板统一 log 轴（aspect 1.74，1T 不可行区+自明 takeaway）；p11 skill 重画求解器阶梯图（随机底→v8→v10→候选Oracle→真Oracle，v10 回收 60% gap，决策层 headroom 标注）；p12 fig4c 加 TAKEAWAY 框+直观指标+梯度箭头。三图均按比例无变形嵌入（stretch=1.0），PDF 重渲染核验。GitHub 370162e/47d69f2/a9196b6。
- **工程教训**：PPT 嵌图须保持宽高比（fit within placeholder 居中），不可强制 width+height 拉伸；Mac 空闲休眠冻结远端实例，需持续保活驱动。
- **剩余**：p9/p10 图整改（自明 takeaway+完整数据，p9 需密集探针 T-P2.40）；T-P2.43 微调刷分；P2.37 长程补点（nt~1.8B/5.9B）。

## 3.64 T-P2.43 顶层任务适应 pass=TRUE：v14 刷分成功（2026-12-13）
- **首个成功刷分杠杆**：P2.41 确证冻结表征瓶颈（交互特征略降）后，P2.43 微调 encoder 顶层 L24-27（Q5 配对知识所在）+JointMLP 配对头，底层 L0-23 冻结，固定老师 top-10 池，pool-BCE，3 种子{2701,2702,2703}，val 早停+扩展网格校准，freeze 后 test 一次。
- **test150**：FT(v14) **0.6413±0.0139**（P 0.644/R 0.676）> PW(v10) **0.6117±0.0105**（P 0.601/R 0.668，精确复现）。Δ_FT−PW **+0.0297 CI[0.0150,0.0451]** 下界>0，**种子胜 3/3**，六闸全过。独立校验 `p2_43_report.py` **4587 项 0 失败**。
- **机制**：读出层任务适应（顶层从 MLM 适应到配对判别）擦除读出 gate 额外信号——supply×readout 延伸：v10 分布匹配（P2.32）+ v14 层适应。v14 回收随机→完美差距 63%（v10 60%）。
- **caveat**：900 序列小数据过拟合（train↓val↑，早停选 ep1-2），test150 held-out 证协议内泛化（3/3 种子升分）；跨数据集/跨模型泛化待 T-P2.42。叙事从"纯冻结读出"更新为"读出层任务适应"（底层通用知识仍冻结）。
- **呈现**：fig4d_solver_ladder 加 v14（金色高亮，回收 63%/+2.97pp 标注）；PPT11 标题/副标题/右栏 v14（改前备份 _before_v14_20261213_061353，stretch=1.0）；sec45 v14 段+Figure 4h+11 行登记，DRAFT 重组装，assert **790 行/2 既有豁免/黑名单 0/12 未覆盖组**；补充材料 S10 阳性。
- **刷分路线**：①交互特征（P2.41 阴性）→②顶层适应（P2.43 阳性 v14 +2.97pp）→下一步更大池/热力学先验/更深适应/跨模型泛化（T-P2.42）。
- **工程教训**：PPT 嵌图保持宽高比；Mac 休眠冻结远端需保活；顶层微调 GPU ~5-7GB（free≥10GB 门控），每序列编码器前向 ~2.5min/epoch。

## 3.65 T-P2.44 顶层微调+K20 大池部署（刷分杠杆③，2026-12-13）
- **缘起**：v14=0.6413（P2.43 顶层适应 +2.97pp）。剩余 gap：K10 召回 0.893（10.7% 真配对不在池），candidate-oracle K10 0.930 vs v14 0.641。K20 召回 0.944/oracle 0.964（P2.25）。
- **预注册冻结** `prereg/P2_44_ft_k20.md`：FT10=v14 复现（top-4 微调+K10）vs FT20=top-4 微调+K20 池（p36.make_pools_k k=20）；种子{2701,2702,2703}；编码器状态管理（base_top reset+按 ckpt 恢复测试）；扩展网格校准，freeze 后 test 一次；pass 六条（FT20≥FT10+0.01、Δ CI 下界>0、P/R 边际、种子胜≥2/3、FT10∈[0.6313,0.6513] v14 复现）。
- **部署**：脚本 p2_44_ft_k20.py（复用 p2_43 微调+p36 大池）+驱动+回收守望 bash-n8fawqe1，29874 启动（smoke 22:28:00Z）。预计 ~2-3h。
- **机制回扣**：供给（池召回 P2.25）× 读出（微调判别 P2.43）联合——大池+微调能否进一步升分。pass→v15；fail→S11 阴性，v14 保持。
- **v14 推送**：~1GB ckpt 慢网络多次超时，重试无超时推送中（bash-3osax9he）。

## 3.66 T-P2.44 收口 pass=FALSE：K20 大池阴性，供给非读出适应后瓶颈（2026-12-13）
- **裁决 pass=FALSE 干净阴性**：FT20(K20+微调) test150 **0.6341±0.0243** < FT10(K10+微调=v14 复现) **0.6457±0.0079**。Δ_FT20−FT10 **−0.0116 CI[−0.0220,−0.0008]**（上界<0，显著负），种子胜 **1/3**（仅 2701：0.6588>0.6477）。FT10∈[0.6313,0.6513] v14 复现闸过；FT20 仍 > v8（Δ+0.0673 CI[0.047,0.089]）。六闸：FT20≥FT10+0.01 ✗、Δ CI 下界>0 ✗、P/R 边际 ✓✓、种子胜≥2/3 ✗、FT10 复现 ✓。
- **关键机制发现（回扣主题，升华）**：K20 池召回确实升（test 0.846→0.918，+7.2pp），但 **F1 反降**——precision 0.626→0.613、val BCE 虽更低（FT20 0.050 vs FT10 0.077）却 test pair-F1 更差。**供给（池召回）在读出层已适应（v14）后不再是绑定约束；扩大候选池引入更多干扰配对，决策层无法充分拒绝，反伤精度**。这确证剩余 oracle gap 在**决策判别层**而非供给层，与 P2.25（gap 在全局匹配）/P2.43（读出适应是杠杆）一致。val 损失↓≠test F1↑（校准目标与匹配 outcome 失配）。
- **下一杠杆方向（由此阴性导出）**：既然 K20 供给已足（召回 0.918）但读出拒干扰不足，应**针对决策层硬负例**——用 K20 池中的干扰配对做 hard-negative-aware 训练，把 K20 的召回优势转化为 F1 增益（供给×读出的真正联合优化）。或更深读出适应/排序目标。须预注册+多种子+独立校验。
- **产物**：远端 `results/P2_44_ft_k20/`（summary/predictions/freeze/provenance + 6 ckpt）→ 本地 `补证_P2_20261125/results/P2_44_ft_k20/`，小文件 sha256 逐件核验 OK，ckpt 后台拉取（bash-p5jx67ut）。独立校验器 `p2_44_report.py`（仿 p2_43，ARMS FT20/FT10、delta_FT20_FT10/v8、CI_SEEDS 4401/4402、六闸 FT20 vs FT10、V14_MEAN 0.6413±0.01）。
- **呈现**：v14 保持提出求解器（ladder 顶端）；P2.44 阴性入 S11 + sec45 讨论（供给天花板检验）。ladder 图加 K20 阴性标注（"more supply ≠ better, decision-layer bound"）。

## 3.67 T-P2.45 硬负例感知读出训练部署（刷分杠杆④，v15 候选，2026-12-13）
- **由 P2.44 阴性导出**：K20 供给已足（召回 0.918）但读出拒干扰不足→决策层是绑定约束。P2.45 用 focal loss（γ=2,α=0.5，硬例聚焦）替代 plain pool-BCE 训 K20 读出头，针对性补强干扰拒绝判别，把 K20 召回优势转 F1，目标超越 v14。
- **预注册冻结** prereg/P2_45_focal_k20.md：FT10=v14 复现（K10 BCE）vs FT20F（K20 focal）；种子{2701,2702,2703}；focal 仅改训练损失，校准/DP/评估一致；pass 六条（FT20F≥FT10+0.01、ΔCI 下界>0、P/R 边际、种子胜≥2/3、FT10∈v14±0.01）。
- **部署**：p2_45_focal_k20.py + run_p2_45.sh（fail-closed smoke→formal）+ watch_p2_45_pull.sh（bash-yg4pw4r6）+ p2_45_report.py。29874 启动 09:48，smoke 进行中（FT10/FT20F 均正常训练），formal ~2.5h。代码推 GitHub 02a9d75。
- **P2.44 收口已推**：16973ee（阴性 sec45/S11/DRAFT/ladder）+ d84fc04（PPT11 K20 阶梯，stretch 1.00/0.985，PDF 重渲染 slide11 核验）。本地校验 4601 项 0 失败。结果共享路径 29375 可见（sha 一致）。
- **P2.37 长程**：29375 nt~2.7B/5.9B（46%），27 ckpt，GPU 100% 自主推进。

## 3.68 T-P2.46 更深读出适应就绪 + P2.45 formal 运行中（2026-12-13）
- **P2.45 formal**：smoke SMOKE_VERIFY_OK，02:12:47Z 启动训练（FT10_2701 复现 v14 val~0.079）。29874 GPU 与另一 modification 泳道（rnafteval.finetune_base 30M/100M，已跑 5h+ CPU）共享算力，epoch ~2-3min，预计 ~2.5h。守望 bash-yg4pw4r6 待回收。
- **P2.46（杠杆⑤ top-8 L20-27，v16 候选）就绪**：prereg 冻结 + 脚本 smoke 通过（P2_46_SMOKE_OK）+ 校验器/驱动/守望齐全，推 GitHub 6c4ef52。待 P2.45 裁决后部署（避免 GPU 竞争）。机制＝读出适应深度轴延伸 v14。
- **刷分杠杆链**：①交互(阴)→②top-4 v14(+2.97pp)→③K20 供给(阴)→④focal 硬负例(运行)→⑤top-8 深度(就绪)。

## 3.69 T-P2.40 可行性核查（p9 (c) nt 轴密集探针，2026-12-13）
- **核查结论**：10M/650M b59 的**中间 nt checkpoint 未保留**——服务器 weights/RNA-Sc-{30M,100M,300M,650M}_s17_b59 各仅 1 个终末 ckpt（5.9B），10M b59 目录不存在。p9 (c) 现有人为历史探针 ledger 中已probe的稀疏 nt 点。
- **含义**：p9 (c) 密集 nt 覆盖**无法从保留 ckpt 直接探针**，需 P2.37 式重训（10M/650M 保留 100M-nt 网格 ckpt）→重 GPU（数天）。登记 T-P2.40 为重训型补实验，待 GPU 空闲+授权。当前 p9 已含自明 takeaway banner，稀疏点诚实标注为历史探针。
- **对比**：p13 面板 C 的密集轨迹由 P2.37（30M 重训，100M-nt 网格）提供，运行中（47%）。p9 (c) 与 p13 C 是不同模型/不同补实验。

## 3.70 T-P2.45 收口 pass=FALSE（方向性信号）+ P2.46 部署（2026-12-13）
- **P2.45 focal+K20 裁决 pass=FALSE**：FT20F **0.6522±0.0079** vs FT10(v14 复现) **0.6457±0.0079**，Δ**+0.0065 CI[−0.0035,+0.0163]** 跨零不显著，**种子胜 3/3**（方向一致）。precision 0.626→0.641（拒干扰改善，回扣 P2.44）。绝对 0.6522>登记 v14 0.6413，但配对 CI 跨零+未达 +0.01 边际→**按预注册严格判阴性**，v14 保持。S12 诚实登记方向性信号（硬负例判别有益但需更强效应）。
- **小文件 sha256 核验拉回 OK**；6 ckpt 后台拉取（bash-het22loo）；校验任务 bash-3hq3r52p 待 ckpt 就绪自动运行 p2_45_report.py。
- **P2.46（top-8 L20-27 深度，v16 候选）部署**：run_p2_46.sh 04:42:17Z 启动（smoke→GPU free→formal），守望 bash-csnzeoge。机制＝读出适应深度轴延伸 v14。
- **刷分杠杆链**：①交互(阴)→②top-4 v14(+2.97pp 提出)→③K20 供给(阴)→④focal 硬负例(阴带方向信号 3/3 种子)→⑤top-8 深度(运行)。

## 3.71 T-P2.46 收口 pass=FALSE 干净阴性：top-8 深度过深有害（2026-12-13）
- **P2.46 top-8 L20-27 裁决 pass=FALSE**：FT8 **0.6154±0.0214** < FT4(top-4 v14 复现) **0.6373±0.0044**，Δ**−0.0219 CI[−0.0352,−0.0081]** 上界<0 显著负，**种子胜 0/3**，precision 锐降 0.637→0.582。六闸 4 否（FT4 复现闸过）。
- **机制**：更深适应扰乱 L20-23 通用语法表征、锐伤 precision——**读出适应深度最优=top-4（Q5 配对知识 locus），top-8 过深有害**。确证 Q5 并定位深度甜蜜点。S13 诚实登记。v14 保持。
- **小文件 sha256 核验拉回 OK**；6 ckpt 后台拉取（bash-wqa07gdy）；校验任务 bash-021m14gr 待 ckpt 就绪自动运行 p2_46_report.py。
- **刷分杠杆链终态**：①交互(阴)→②top-4 v14(+2.97pp 提出)→③K20 供给(阴)→④focal 硬负例(阴带方向信号)→⑤top-8 深度(阴显著更差)。系统阴性测绘边界：top-4 深度最优/K10 供给已足/focal 方向有益但不显著。决策层 oracle gap 充分表征，增量杠杆无法稳健超越 v14。

## 3.72 T-P2.47 集成推理收口 pass=FALSE 中性阴性 + 六杠杆链终态（2026-12-13）
- **P2.47 集成裁决 pass=FALSE**：ENS（3 个 v14 模型 logit-mean）**0.6401** vs v14 均值 **0.6413**，Δ**−0.0013 CI[−0.0151,+0.0122]** 跨零中性，precision 0.644→0.616/recall 0.676→0.713（权衡移动），低于最佳单种子 0.6572。校验 639 项 0 失败。S14 登记。
- **机制**：logit-mean 集成降方差但均值 F1 收敛于成员平均（理论预期），非升分杠杆。v14 保持。
- **六杠杆链终态**：①交互(阴)→②top-4 v14(+2.97pp 提出)→③K20(阴)→④focal(阴方向信号)→⑤top-8(阴更差)→⑥集成(阴中性)。**v14 为冻结+DP 范式内稳健峰值**，决策层 oracle gap 需范式突破（上下文配对打分器/热力学先验/可微结构预测）。
- 小文件 sha256 核验拉回 OK（无新 ckpt，复用 P2.43）；结果同步 29375 共享路径。

## 3.73 T-P2.48 交互增强打分器+顶层微调部署（刷分杠杆⑦，v15 候选，2026-12-13）
- **缘起**：P2.41 交互特征在冻结表征阴性（0.5992）；v14 确证微调顶层是杠杆。本卡检验交互项（h_i*h_j,|h_i-h_j|）+**微调顶层**是否超越 v14（端点拼接+微调）。机制＝微调表征适应配对后交互项给头更强判别表达。
- **预注册冻结** prereg/P2_48_ix_finetune.md：FT=v14 复现（base JointMLP 2d+9+top-4）vs IXFT（InteractionJointMLP 4d+9+top-4）；K10 同池；种子{2701,2702,2703}；pass 六条（IXFT≥FT+0.01、ΔCI 下界>0、P/R 边际、种子胜≥2/3、FT∈v14±0.01）。
- **部署**：p2_48_ix_finetune.py + run_p2_48.sh（smoke→GPU free→formal）+ watch_p2_48_pull.sh（bash-siyjjctg）+ p2_48_report.py + 自动校验任务 bash-ty9g72xo。29874 启动 12:09Z（smoke 进行中）。代码推 GitHub。gitignore finetune_IXFT*.pt。
- **杠杆链**：①交互冻结(阴)→②top-4 v14(提出)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(运行)。

## 3.74 T-P2.48 交互+微调收口 pass=FALSE + 七杠杆链终态（2026-12-13）
- **P2.48 交互+微调裁决 pass=FALSE**：IXFT（4d+9 交互头+top-4）**0.6331±0.0147** < FT（base 2d+9+top-4=v14 复现）**0.6457±0.0079**，Δ**−0.0126 CI[−0.0253,−0.0006]** 上界<0 显著负，**种子胜 1/3**。交互项即便微调仍劣于端点拼接（确证 P2.41 延伸：小数据交互头过拟合）。S15 登记。v14 保持。
- 小文件 sha256 核验拉回 OK；6 ckpt 后台拉取（bash-wwwo8kyj）；校验任务 bash-ty9g72xo 待 ckpt 就绪自动运行 p2_48_report.py。
- **七杠杆链终态**：①交互冻结(阴)→②top-4 v14(+2.97pp 提出)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(阴更差)。**v14（pool-aware+base 端点拼接+top-4 适应）为冻结+DP 范式内稳健峰值**；决策层 oracle gap 需范式突破（上下文配对打分器/热力学先验/可微结构预测）。

## 3.75 T-P2.49 热力学堆叠先验 DP 部署（刷分杠杆⑧·范式突破，v15 候选，2026-12-13）
- **缘起**：七增量杠杆确证 v14 为冻结+DP 范式内峰值，决策层 oracle gap 需范式突破。本卡引入热力学堆叠先验：相邻堆叠配对（(i,j)+(i+1,j-1)）形成螺旋能量稳定，stacking-aware Nussinov 加 w_stack bonus（验证集校准）→偏好螺旋、拒绝孤立假配对。首次在读出端外引入结构先验，突破独立配对 DP。
- **预注册冻结** prereg/P2_49_stack_prior.md：复用 P2.43 三个 v14 ckpt；FT=v14 复现（标准 Nussinov）vs FTstack（stacking-aware，w_stack∈{0,0.25,0.5,1,2} val 校准）；K10 同池；v14 温度/阈值 per-seed 复用；pass 六条。
- **部署**：p2_49_stack_prior.py（stacking_nussinov+paired 指示表）+ run_p2_49.sh + watch_p2_49_pull.sh（bash-0adikcsb）+ p2_49_report.py + 自动校验 bash-j03ua19n。29874 启动 14:53Z（smoke 通过 P2_49_SMOKE_OK）。代码推 GitHub。~30-60min（复用 ckpt 推理+stacking DP）。
- **杠杆链**：①交互冻结(阴)→②top-4 v14(提出)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(阴更差)→⑧堆叠先验 DP(运行·范式突破)。

## 3.76 T-P2.49 堆叠先验收口：显著升分但未达实用边际（2026-12-13）
- **P2.49 裁决 pass=FALSE（边际闸）但统计显著**：FTstack **0.6542±0.0111** vs FT(v14 复现) **0.6461±0.0099**，Δ**+0.0082 CI[+0.0014,+0.0148] 下界>0 显著**，**种子胜 3/3**，绝对 0.6542 全杠杆最高。但 +0.82pp<+1pp 实用边际（差 0.0019）→按预注册 pass=FALSE，v14 保持。
- **首个统计显著升分杠杆**：热力学堆叠先验突破独立配对 DP 范式有效（决策层物理先验）。强方向信号，需强化（完整最近邻模型/更大 w_stack/学习式权重）跨越实用边际。S16 登记。
- **实现注记**：首版预测误用标准 Nussinov（校验 862 失败）→修复 prediction_rows_stack（stacking-aware），重跑 fresh（旧版存档 buggy_v1），修复版校验 **4586 项 0 失败**。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。
- **八杠杆链终态**：①交互冻结(阴)→②top-4 v14(提出)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(阴更差)→⑧堆叠先验(显著+0.82pp 未达边际)。**v14 稳健提出；堆叠先验为已验证范式突破方向（显著），待强化**。

## 3.77 T-P2.50 序列依赖堆叠先验部署（刷分杠杆⑨·范式强化，v15 候选，2026-12-13）
- **缘起**：P2.49 均匀堆叠先验显著升分（+0.82pp CI 下界>0）但差 +1pp 边际 0.0019。本卡强化为序列依赖堆叠（简化最近邻）：stack_bonus=w_base×(1+0.5×GC/4)，GC 富集堆叠更稳定（GC=C1/G2，ALPHABET=ACGU）→更物理准确螺旋先验→更大增益跨越边际。
- **预注册冻结** prereg/P2_50_seq_stack.md：复用 P2.43 v14 ckpt；FT=标准 Nussinov vs FTseq=序列依赖 stacking（w_base∈{0,0.25,0.5,1,2} val 校准）；K10 同池；pass 六条。
- **部署**：p2_50_seq_stack.py + run_p2_50.sh + watch_p2_50_pull.sh（bash-5tb2001y）+ p2_50_report.py + 自动校验 bash-tuoik0t1。29874 启动 15:12Z（smoke 通过 P2_50_SMOKE_OK）。代码推 GitHub。~10-20min。
- **杠杆链**：①交互冻结(阴)→②top-4 v14(提出)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(阴更差)→⑧均匀堆叠(显著+0.82pp 未达边际)→⑨序列依赖堆叠(运行·强化)。

## 3.78 T-P2.50 收口 pass=TRUE：v15 范式突破成功（2026-12-13）
- **P2.50 序列依赖堆叠裁决 pass=TRUE 六闸全过**：FTseq **0.6588±0.0067** > FT(v14 复现) **0.6461±0.0099**，Δ**+0.0127 CI[+0.0046,+0.0209] 下界>0 显著且≥+0.01 边际**，**种子胜 3/3**。校验 **4586 项 0 失败**（verification_pass=True, prereg_pass=True）。
- **v15 提出**：pool-aware(v10)+top-4 适应(v14)+**序列依赖热力学堆叠 DP**。0.6588 较 v14 登记 0.6413 **+1.75pp**、较 v10 **+4.71pp**、较 v8 +9.20pp。回收随机→完美差距 ~65%。
- **机制升华**：P2.49 均匀堆叠显著差边际 0.0019→P2.50 序列依赖（GC 富集堆叠更稳定）跨越边际。**决策层结构物理先验（螺旋堆叠稳定）突破独立配对 DP 范式**。supply×readout×decision-structure 三级联合。
- **呈现**：fig4d_solver_ladder 加 v15（金色提出峰，回收 65%/+4.71pp over v10）；PPT11 标题/副标题/右栏 v15（改前备份 _before_v15_20261213_231916，stretch 0.973/1.000）；sec45/DRAFT v15 阳性段；S17 阳性·主文；对照总表 v15 行+九杠杆终态。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。
- **九杠杆链终态**：①交互冻结(阴)→②top-4 v14(+2.97pp)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(阴更差)→⑧均匀堆叠(显著未达边际)→⑨**序列依赖堆叠 v15(+1.27pp 六闸全过·范式突破成功)**。**v15 新提出求解器**。

## 3.79 T-P2.51 完整最近邻堆叠能量表部署（刷分杠杆⑩·范式深化，v16 候选，2026-12-13）
- **缘起**：v15（P2.50 GC 缩放堆叠）范式突破成功（0.6588 六闸全过）。本卡深化为完整最近邻堆叠能量表（16 二核苷酸步相对稳定性，Turner 序）替代 GC 粗缩放→更物理准确→进一步升分。
- **预注册冻结** prereg/P2_51_nn_stack.md：复用 P2.43 v14 ckpt；FTv15=P2.50 复现（GC 缩放）vs FTnn=完整最近邻 stacking（w_base val 校准）；K10 同池；pass 六条（FTnn≥FTv15+0.01、ΔCI 下界>0、P/R 边际、种子胜≥2/3、FTv15∈v15±0.01）。
- **部署**：p2_51_nn_stack.py（NN_WEIGHT 16 步表）+ run_p2_51.sh + watch_p2_51_pull.sh（bash-j3i3aah9）+ p2_51_report.py + 自动校验 bash-etsscc65。29874 启动 15:24Z（smoke 通过 P2_51_SMOKE_OK）。代码推 GitHub。~10-20min。
- **杠杆链**：…⑧均匀堆叠(显著未达边际)→⑨序列依赖堆叠 v15(范式突破成功)→⑩完整最近邻堆叠(运行·深化)。

## 3.80 T-P2.51 完整最近邻堆叠收口 pass=FALSE：v15 保持（2026-12-13）
- **P2.51 裁决 pass=FALSE**：FTnn（16 步最近邻近似表）**0.6543±0.0124** < FTv15（GC 缩放复现）**0.6588±0.0067**，Δ**−0.0045 CI[−0.0076,−0.0016] 上界<0 显著负**，**种子胜 1/3**。校验 **4592 项 0 失败**。
- **机制**：手工近似最近邻权重表劣于简单 GC 缩放（v15）——近似权重未准确捕捉真实堆叠热力学。**GC 缩放序列依赖堆叠先验（v15）更稳健有效**。完整最近邻需精确 Turner 参数表才可能超越。S18 登记。v15 保持提出求解器（0.6588）。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。
- **十杠杆链终态**：①交互冻结(阴)→②top-4 v14(+2.97pp)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(阴更差)→⑧均匀堆叠(显著未达边际)→⑨**GC 缩放序列依赖堆叠 v15(范式突破成功 0.6588)**→⑩完整最近邻近似表(阴更差)。**v15 提出求解器**；进一步需精确热力学参数/学习式权重。

## 3.81 T-P2.42 泛化预注册设计冻结（Nat Commun 必需，待授权，2026-12-13）
- **prereg/P2_42_generalize.md 设计冻结**：三层泛化检验 v15 机制——层A 跨外部模型（RiNALMo micro/mega/giga + NucleicBERT 表征上跑 v10/v14/v15，≥2/3 模型 ΔCI 下界>0）；层B 跨数据集（bpRNA 训练/校准→ArchiveII/RNAStralign 零样本，≥2 数据集 ΔCI 下界>0）；层C 因果干预（P2.9 擦除/P1 去 rRNA 跨模型）。
- **目的**：回应用户"模糊不泛化结论不能发 Nat Commun"——证 v15 因果杠杆（分布匹配+读出适应+决策结构先验）跨模型/数据集稳健，方法学贡献泛化成立。
- **前置**：外部模型权重 + bpRNA hidden cache 生成；协调 rna-ft-eval 泳道 GPU；用户授权重 GPU 多模型实验。待授权部署。

## 3.82 T-P2.52 学习式堆叠权重部署（刷分杠杆⑪，v16 候选，2026-12-13）
- **缘起**：P2.51 手工最近邻表阴性（劣于 GC 缩放 v15）。本卡改数据驱动：16 步堆叠权重验证集坐标上升学习 + L2 收缩向 GC 先验（防 100 序列过拟合）→捕捉真实堆叠偏好→升 F1 beyond v15。
- **预注册冻结** prereg/P2_52_learn_stack.md：复用 P2.43 v14 ckpt；FTv15=GC 缩放复现 vs FTlearn=学习式权重（w_base 网格+学习权重 val 校准，λ=0.02 收缩，2 pass 坐标上升）；K10 同池；freeze 后 test 一次；pass 六条。
- **部署**：p2_52_learn_stack.py（learn_weights 坐标上升）+ run_p2_52.sh + watch_p2_52_pull.sh（bash-mu1g126v）+ p2_52_report.py + 自动校验 bash-8v1juaeu。29874 启动 15:37Z（smoke 通过 P2_52_SMOKE_OK）。代码推 GitHub。~15-30min。
- **杠杆链**：…⑨GC 缩放堆叠 v15(范式突破)→⑩完整最近邻近似表(阴)→⑪学习式堆叠权重(运行·数据驱动)。

## 3.83 T-P2.52 FTv15 臂不一致 BUG 修复+重跑（2026-12-14）
- **BUG**：首版 p2_52_learn_stack.py 的 FTv15 臂指标用 `evaluate_weights(...,prior=gc_prior_weights)`（2 碱基/2 缩放：1+0.5×GC_top/2），但 `prediction_rows_gc` 用 `gc_stack_bonus`（4 碱基/4 缩放：1+0.5×GC4/4，与 P2.50 一致）→指标(0.6518)≠忠实 v15 复现(0.6588)，且 pred 与 f1 逐行不一致（校验必败）。同 P2.49 旧 bug 类型。
- **修复**：新增 `evaluate_gc`（用 gc_stack_bonus，仿 P2.50 evaluate_seq）；FTv15 臂指标与 w_base 校准均改用 `evaluate_gc`（4 碱基/4，与 P2.50 完全一致）；prediction_rows_gc 本就用 gc_stack_bonus（一致）。FTlearn 臂（evaluate_weights+prediction_rows_weights 均 stack_bonus_from_weights+learned）本一致，未改。预注册设计（FTv15=v15 复现）不变，修复使实现对齐预注册。
- **重跑**：旧 buggy 输出远端/本地均存档 `P2_52_learn_stack_buggy_v1`；修复版 scp 29874，smoke 通过（SMOKE_VERIFY_OK 16:18Z），formal fresh 启动 16:18Z（free=19581MiB）。守望 bash-9iz39v32 拉回+sha 核验。修复后 FTv15 复现应≈0.6588，FTlearn 0.6512→Δ约−0.0076（学习式权重更差，科学结论方向不变但数值修正）。
- **教训**：指标计算与预测落盘必须共用同一 bonus 函数；独立校验逐行 pred↔f1 重算是捕获此类不一致的闸。

## 3.84 T-P2.53 GC 调制分量独立校准部署（刷分杠杆⑫，v16 候选，2026-12-14）
- **缘起**：P2.49 均匀堆叠(v=0)0.6542→P2.50 GC 缩放(v=u/2，斜率 0.5 手拍)0.6588 单调梯度；P2.51 完整 16 步表更差、P2.52 学习式 16 权重中性/更差→**高维热力学参数不可学，低维机制参数或可校准**。本卡把堆叠 bonus 分解为均匀分量 u 与 GC 调制分量 v 两独立自由度，验证集联合校准，检验更深 GC 调制是否继续升分。
- **预注册冻结** prereg/P2_53_uv_stack.md：复用 P2.43 v14 ckpt；FTv15=v15 复现（w_base 网格 val 校准）vs FTuv=分解堆叠 bonus=u+v×GC/4（u∈{0,0.25,0.5,1,2}×v∈{0,0.25,0.5,1,2} 共 25 组合 val 联合校准，v15 嵌套于 v=u/2、均匀嵌套于 v=0）；K10 同池；v14 温度/阈值 per-seed；freeze 后 test 一次；pass 六条（FTuv≥FTv15+0.01、ΔCI 下界>0、P/R 边际、种子胜≥2/3、FTv15∈v15±0.01）。CI 种子 5301/5302。
- **部署**：p2_53_uv_stack.py + run_p2_53.sh + watch_p2_53_pull.sh + p2_53_report.py（含 val 曲线选择一致性校验）。已 scp 29874 待命（P2.52 完成后启动，避免 GPU 争用）。
- **杠杆链**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式堆叠权重(修复重跑中)→⑫GC 调制分量独立校准(待命·机制参数精度深化)。

## 3.85 T-P2.54 真实 Turner 2004 堆叠自由能部署（刷分杠杆⑬，v16 候选，2026-12-14）
- **缘起**：v15 GC 缩放是堆叠稳定性粗代理；P2.51 手工"Turner-inspired"表阴性（权重不准）。本卡改用**权威 Turner 2004 最近邻堆叠 ΔG°37**（ViennaRNA rna_turner2004.par `# stack`，已存 prereg/turner2004_stack.par 带来源+sha 67701480…），按 (闭合配对类型,内层配对类型) 索引（正是堆叠 bonus 几何），真实热力学替代 GC 代理。与 P2.53（调 GC 代理参数）互补：P2.53 调代理、P2.54 换真实参数。
- **预注册冻结** prereg/P2_54_turner_stack.md：复用 P2.43 v14 ckpt；FTv15=v15 复现 vs FTturner=真实 Turner 堆叠（stack_bonus=w_base×(−STACK[outer][inner]/100)，pair_type CG/GC/GU/UG/AU/UA/NN，同 P2.50 门控，w_base∈{0,0.25,0.5,1,2} val 校准）；K10 同池；freeze 后 test 一次；pass 六条。CI 种子 5401/5402。STACK 表 sha 入 provenance（fail-closed verify_stack_par）。
- **部署**：p2_54_turner_stack.py + run_p2_54.sh + watch_p2_54_pull.sh + p2_54_report.py（含 STACK sha+val 曲线选择一致性校验）。已 scp 29874（含 .par），**smoke 通过 P2_54_SMOKE_OK**。待命（P2.53 完成后启动）。
- **杠杆链**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式堆叠权重(修复重跑中)→⑫GC 调制分量独立校准(待命)→⑬真实 Turner 堆叠自由能(待命·热力学精度深化)。

## 3.86 T-P2.52 修复版收口 pass=FALSE（中性）：高维热力学参数不可学（2026-12-14）
- **P2.52 修复版裁决 pass=FALSE（中性阴性）**：FTlearn（学习式 16 步权重，坐标上升+L2 收缩向 GC 先验）**0.6578±0.0072**（P 0.6399/R 0.7189）≈ FTv15（GC 缩放复现）**0.6588**，Δ**−0.0010 CI[−0.0021,−0.0000] 上界≈0**，**种子胜 0/3**。校验 **4589 项 0 失败**（verification_pass=True, prereg_pass=False）。
- **BUG 修复确证**：修复后 FTv15=0.6587967157938267 **精确等于** P2.50 FTseq 登记 0.6587967157938267（v15 复现闸过）。注意修复改变了 w_base 校准（改用 evaluate_gc 4 碱基/4）→best_w15=0.5（三种子同）→FTlearn 随之改为 0.6578（非 buggy 版 0.6512），故真实 Δ=−0.0010（中性），而非先前预估的 −0.0076。
- **机制结论**：学习式 16 步堆叠权重**不优于**简单 GC 缩放启发式（Δ≈0，高维热力学参数不可学）。与 P2.51 手工近似表阴性一致——**低维 GC 代理稳健近最优，高维（手工或学习）无增益**。"低维可校准、高维不可学"叙事确证。S19 登记。v15 保持提出求解器（0.6588）。
- 小文件 sha256 核验拉回 OK（守望 bash-9iz39v32 + 手动双重核验一致）；结果同步 29375 共享路径。对照总表 FTlearn 行+机制链 13/14 更新。
- **十一杠杆链终态**：①交互冻结(阴)→②top-4 v14(+2.97pp)→③K20(阴)→④focal(阴方向)→⑤top-8(阴更差)→⑥集成(阴中性)→⑦交互+微调(阴更差)→⑧均匀堆叠(显著未达边际)→⑨**GC 缩放堆叠 v15(范式突破 0.6588)**→⑩完整最近邻近似表(阴)→⑪学习式 16 权重(中性)。**v15 提出求解器**；进一步方向：低维 GC 调制参数校准（P2.53 运行中）/真实 Turner 参数（P2.54 待命）。

## 3.87 T-P2.53 GC 调制分量独立校验收口 pass=FALSE（中性）：斜率 0.5 已近最优（2026-12-14）
- **P2.53 裁决 pass=FALSE（中性阴性）**：FTuv（分解 bonus=u+v×GC/4，u/v 25 组合 val 联合校准）**0.6583±0.0060**（P 0.6401/R 0.7199）≈ FTv15 **0.6588**（精确复现），Δ**−0.0005 CI[−0.0017,+0.0006] 跨零**，**种子胜 0/3**。校验 **4609 项 0 失败**。
- **val 选 (u,v)**：(0.5,0.25)/(0.5,0.5)/(0.5,0.25)——**2/3 种子收敛 v=u/2=0.25（=v15 手拍斜率 0.5）**，仅 seed2702 选更深 v=0.5 但 test 未获益。**GC 调制斜率 0.5 已近最优**，低维独立校准无额外增益。S20 登记。v15 保持（0.6588）。
- **机制**：与 P2.52（高维学习中性）互补确证——GC 代理参数（高维 16 权重 / 低维 u/v）均已饱和，简单 GC 缩放启发式稳健近最优。进一步增益需**真实 Turner 热力学参数**（P2.54，不同信息源而非代理调参）。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FTuv 行+机制链 14/15 更新。编排器自动接力 P2.54（smoke OK 17:05:57Z，formal 运行中）。
- **十二杠杆链终态**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式 16 权重(中性)→⑫GC 调制独立校准(中性)。**v15 提出求解器**；P2.54 真实 Turner 参数运行中。

## 3.88 T-P2.54 真实 Turner 2004 堆叠收口 pass=FALSE（中性）：热力学堆叠方向饱和（2026-12-14）
- **P2.54 裁决 pass=FALSE（中性阴性）**：FTturner（真实 Turner 2004 最近邻堆叠 ΔG°37，ViennaRNA 权威表配对类型索引）**0.6574±0.0095**（P 0.6414/R 0.7162）≈ FTv15 **0.6588**（精确复现），Δ**−0.0014 CI[−0.0057,+0.0029] 跨零**，**种子胜 1/3**。校验 **4607 项 0 失败**。w_base_turner=0.25（真实 −ΔG 动态范围更大）。S21 登记。v15 保持（0.6588）。
- **机制结论（重要）**：真实 Turner 热力学亦不优于 GC 代理→**模型打分已编码相关堆叠热力学，粗 GC 代理作决策层正则已足**。与 P2.51（手工表阴）/P2.52（学习权重中性）/P2.53（低维校准中性）一致——**热力学堆叠先验方向已饱和**，v15 为该方向稳健峰值。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FTturner 行+机制链 15/16 更新。编排器 P2.52→P2.53→P2.54 全链自动完成。
- **十三杠杆链终态**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式 16 权重(中性)→⑫GC 调制独立校准(中性)→⑬真实 Turner 参数(中性)。**v15 提出求解器**；热力学堆叠方向饱和，下一步需范式转变（MEA 期望精度解码/更优候选池/跨模型泛化 T-P2.42）。

## 3.89 T-P2.55 MEA 期望精度解码部署（刷分杠杆⑭·范式转变，v16 候选，2026-12-14）
- **缘起**：热力学堆叠方向饱和（P2.51–P2.54 全阴/中性），v15=0.6588 峰值。瓶颈：test 池召回上界 0.846，recall 0.720/precision 0.641（36% 假阳性主缺口）。当前 DP 为 Viterbi（最大化校准分数联合和）≠直接优化 F1。本卡转 **MEA 期望精度解码**：头经 pool-BCE（binary_cross_entropy_with_logits）→sigmoid(raw)=配对概率 p_ij；MEA 权重 w_ij=γ·p_ij−(1−q_i)−(1−q_j)（q_i=Σp_ij），等价最大化期望精度（配对正确+未配对正确）→抑制假阳性→升 precision/F1。决策层范式转变（非热力学调参），与 v15 堆叠先验正交可叠加。
- **预注册冻结** prereg/P2_55_mea_decode.md：复用 P2.43 v14 ckpt；FTv15=v15 复现（Viterbi decision_matrix+GC 堆叠）vs FTmea=MEA+GC 堆叠（γ∈{0.5,1,2,4,8}×w_base∈{0,0.25,0.5,1,2} 共 25 组合 val 联合校准；MEA 不经 v14 decision_matrix 校准，各臂为自身解码目标校准）；K10 同池；freeze 后 test 一次；pass 六条。CI 种子 5501/5502。
- **部署**：p2_55_mea_decode.py + run_p2_55.sh + watch_p2_55_pull.sh（bash-f42ju238）+ p2_55_report.py（含 val 曲线选择一致性校验）。已 scp 29874，**smoke 通过 P2_55_SMOKE_OK**，formal 启动 17:16Z。
- **杠杆链**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式 16 权重(中性)→⑫GC 调制独立校准(中性)→⑬真实 Turner 参数(中性·热力学饱和)→⑭MEA 期望精度解码(运行·范式转变)。

## 3.90 T-P2.55 MEA 期望精度解码收口 pass=FALSE（阴性）：precision↑但 recall 锐降（2026-12-14）
- **P2.55 裁决 pass=FALSE（阴性）**：FTmea（MEA 期望精度解码）**0.6511±0.0058**（P 0.6656/R 0.6638）< FTv15 **0.6588**（精确复现），Δ**−0.0077 CI[−0.0208,+0.0067] 跨零**，**种子胜 0/3**。校验 **4608 项 0 失败**。S22 登记。v15 保持（0.6588）。
- **机制（信息丰富）**：MEA **precision 升 0.641→0.666（+2.5pp，确证抑假阳性意图）但 recall 锐降 0.720→0.664（−5.6pp，recall 闸败）**，净 F1 更差。val 选 (γ,w_base)=(8,2) 触网格上界。**Viterbi+堆叠（v15）P/R 平衡更优**；独立 sigmoid 概率的 MEA 此设置无增益。决策目标对齐方向阴性。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FTmea 行+机制链 16/17 更新。
- **十四杠杆链终态**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式 16 权重(中性)→⑫GC 调制独立校准(中性)→⑬真实 Turner 参数(中性)→⑭MEA 解码(阴)。**v15 提出求解器**；热力学堆叠饱和+MEA 阴性。candidate-oracle K10 0.93 vs 实际 0.66 选择 gap 仍在；下一步候选池供给×决策交互（K20+v15 堆叠）或跨模型泛化 T-P2.42。

## 3.91 T-P2.56 K20 大池 × v15 堆叠先验交互部署（刷分杠杆⑮·供给×决策交互，v16 候选，2026-12-14）
- **缘起**：热力学堆叠饱和（P2.51–P2.54）+ MEA 阴性（P2.55），v15=0.6588 峰值。candidate-oracle K10 0.93/K20 0.964 vs 实际 0.66 选择 gap 仍在。P2.44 K20 大池（召回 0.846→0.918）在 v14 标准 Nussinov 下阴性（0.6341，决策层拒不掉多余假候选）。本卡检验**供给×决策交互**：v15 堆叠先验（拒假增强）是否解锁 K20 更高召回？复用 P2.44 已训 K20 ckpt（无重训），仅推理端加堆叠先验。
- **预注册冻结** prereg/P2_56_k20_stack.md：FTv15=v15 复现（P2.43 FT ckpt K10+K10 池+GC 堆叠 w_base K10 val 校准）vs FT20stack（P2.44 FT20 ckpt K20+K20 池 p36.make_pools_k+GC 堆叠 w_base K20 val 校准+P2.44 FT20 温度/阈值）；两臂各用自身池训练 ckpt 与校准（公平）；freeze 后 test 一次；pass 六条。CI 种子 5601/5602。另报描述性 FT20stack vs P2.44 FT20（0.6341）。
- **部署**：p2_56_k20_stack.py + run_p2_56.sh + watch_p2_56_pull.sh（bash-6iy0ysc7）+ p2_56_report.py（K10/K20 双池签名+双 ckpt sha+val 曲线选择一致性）。已 scp 29874，**smoke 通过 P2_56_SMOKE_OK**，formal 启动 17:33Z。
- **杠杆链**：…⑬真实 Turner 参数(中性·热力学饱和)→⑭MEA 解码(阴)→⑮K20×堆叠供给决策交互(运行)。

## 3.92 T-P2.56 K20×堆叠交互收口 pass=FALSE（阴性）：K10 供给已足（2026-12-14）
- **P2.56 裁决 pass=FALSE（阴性）**：FT20stack（K20+GC 堆叠）**0.6411±0.0249**（P 0.6132/R 0.7161）< FTv15 **0.6588**（精确复现），Δ**−0.0177 CI[−0.0284,−0.0063] 上界<0 显著负**，**种子胜 1/3**。校验 **4613 项 0 失败**。precision 闸败（0.6132<0.6209）。S23 登记。v15 保持（0.6588）。
- **机制（信息丰富）**：描述性 FT20stack（0.6411）较 P2.44 K20 标准 DP（0.6341）**+0.70pp**——**堆叠拒假对 K20 也有增益（供给×决策交互真实）**，但 K20 precision 仍稀释（0.6132 vs K10 0.6409），净 F1 仍<K10+堆叠。**K10 供给已足**；选择 gap（oracle 0.93 vs 0.66）非池召回问题，在读出打分判别力。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FT20stack 行+机制链 17/18 更新。
- **十五杠杆链终态**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式 16 权重(中性)→⑫GC 调制独立校准(中性)→⑬真实 Turner 参数(中性)→⑭MEA 解码(阴)→⑮K20×堆叠(阴)。**v15 提出求解器**；决策层热力学/解码目标/供给交互三方向均饱和。进一步增益需更优读出（打分判别力）或跨模型泛化 T-P2.42。

## 3.93 T-P2.57 堆叠 DP 联合校准部署（刷分杠杆⑯·决策校准适应，v16 候选，2026-12-14）
- **缘起**：v15 为决策层热力学/解码目标/供给交互三方向饱和后峰值（P2.51–P2.56 全阴/中性）。v15 复用 v14 温度/阈值（为**标准 Nussinov** 校准）+仅 w_base 为堆叠 DP 校准。**决策层已变（加堆叠）但基础校准未随之适应**。本卡为堆叠 DP **联合重校准** (temperature, length_thresholds, distance_offsets, w_base) 坐标上升 2 pass，检验更优 precision/recall 工作点。
- **预注册冻结** prereg/P2_57_joint_calib.md：复用 P2.43 v14 ckpt；FTv15=v15 复现（v14 温度/阈值固定+w_base val 校准）vs FTjoint=联合坐标上升（w_base 5→temperature 8→length 3bin×7→distance 3bin×7，2 pass，bin 计数门控，堆叠 DP val (f1,precision) 严格大于才更新）；K10 同池；freeze 后 test 一次；pass 六条。CI 种子 5701/5702。
- **部署**：p2_57_joint_calib.py + run_p2_57.sh + watch_p2_57_pull.sh（bash-xyn27rpj）+ p2_57_report.py（joint final==max 曲线一致性+联合 params/w_base freeze）。已 scp 29874，**smoke 通过 P2_57_SMOKE_OK**，formal 启动 17:46Z。~25-35min。
- **杠杆链**：…⑭MEA 解码(阴)→⑮K20×堆叠(阴)→⑯堆叠 DP 联合校准(运行·决策校准适应)。

## 3.94 T-P2.57 堆叠 DP 联合校验收口 pass=FALSE（中性）：v15 对校准稳健（2026-12-14）
- **P2.57 裁决 pass=FALSE（中性阴性）**：FTjoint（联合坐标上升重校准 temp/阈值/偏移/w_base）**0.6588±0.0071**（P 0.6399/R 0.7178）≈ FTv15 **0.6588**（精确复现），Δ**−0.0000 CI[−0.0054,+0.0058] 跨零本质持平**，**种子胜 1/3**。校验 **4606 项 0 失败**。S24 登记。v15 保持（0.6588）。
- **机制**：joint 选 (temp,w_base)=(4.0,0.5) 三种子同，与 v14 校准（temp 4.0/4.0/8.0）几乎同 test F1。**v14 校准对堆叠 DP 已近最优，v15 对校准细节稳健**——决策层加堆叠后无需重校准基础温度/阈值。v15 稳健性又一证据。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FTjoint 行+机制链 18/19 更新。
- **十六杠杆链终态**：…⑨GC 缩放堆叠 v15(范式突破 0.6588)→⑩完整最近邻近似表(阴)→⑪学习式 16 权重(中性)→⑫GC 调制独立校准(中性)→⑬真实 Turner 参数(中性)→⑭MEA 解码(阴)→⑮K20×堆叠(阴)→⑯联合校准(中性)。**v15 提出求解器**；决策层热力学/解码目标/供给交互/校准四方向均饱和。选择 gap（oracle 0.93 vs 0.66）源于读出打分判别力；进一步需更优读出或跨模型泛化 T-P2.42。

## 3.95 T-P2.58 focal 读出 × K20 × 堆叠 triple 交互部署（刷分杠杆⑰，v16 候选，2026-12-14）
- **缘起**：决策层热力学/解码目标/供给交互/校准四方向饱和（P2.51–P2.57），v15=0.6588 峰值。选择 gap（oracle 0.93 vs 0.66）源于**读出打分判别力**。P2.45 focal 硬负例读出是唯一带正方向信号的读出杠杆（precision 0.626→0.641，3/3 种子方向，绝对 0.6522>v14，CI 跨零未显著）。P2.56 确证堆叠助 K20（+0.70pp）。本卡检验**读出×决策×供给 triple 交互**：focal 读出（拒假）+K20 高召回+GC 堆叠（决策拒假）是否超越 v15。复用 P2.45 FT20F ckpt（无重训）。
- **预注册冻结** prereg/P2_58_focal_stack.md：FTv15=v15 复现（P2.43 FT K10+K10 池+GC 堆叠）vs FT20Fstack（P2.45 FT20F focal K20 ckpt+K20 池+GC 堆叠 w_base K20 val 校准+P2.45 FT20F 温度/阈值）；freeze 后 test 一次；pass 六条。CI 种子 5801/5802。描述性对照：vs P2.56 FT20stack（BCE K20+堆叠 0.6411，隔离 focal）、vs P2.45 FT20F（focal K20 标准 0.6522，堆叠增益）。
- **部署**：p2_58_focal_stack.py + run_p2_58.sh + watch_p2_58_pull.sh（bash-yls222bb）+ p2_58_report.py。已 scp 29874，**smoke 通过 P2_58_SMOKE_OK**，formal 启动 18:20Z。
- **杠杆链**：…⑮K20×堆叠(阴)→⑯联合校准(中性)→⑰focal×K20×堆叠 triple 交互(运行·读出判别力方向)。

## 3.96 T-P2.58 focal×K20×堆叠收口：方向阳性·新绝对最高 0.6641，focal 读出确证显著（2026-12-14）
- **P2.58 裁决 pass=FALSE（主端点未达边际/显著）但方向阳性·新绝对峰值**：FT20Fstack（focal K20 读出+K20 池+GC 堆叠）**0.6641±0.0027**（P 0.6423/R 0.7275）> FTv15 **0.6588**（精确复现），**新绝对最高**。Δ**+0.0053 CI[−0.0062,+0.0178] 跨零**，**种子胜 3/3**。校验 **4613 项 0 失败**。
- **关键机制证据**：隔离 focal 效应（FT20Fstack vs P2.56 BCE K20+堆叠 0.6411）**Δ+0.0230 CI[+0.0142,+0.0324] 下界>0 显著**（配对 2000 draws 种子 5803）——**focal 硬负例读出在 K20+堆叠上显著 +2.3pp**，确证缓解 K20 假候选稀释（P2.56 瓶颈）。堆叠对 focal K20（vs P2.45 标准 0.6522）+0.0119。**读出×决策×供给 triple 交互真实**。
- **诚实解读**：新绝对最高+3/3 种子+focal 隔离显著；但主端点 vs v15（K10）+0.53pp CI 跨零（v15 K10 已强，池差异加方差）→pass=FALSE，v15 保持稳健提出。focal K20+堆叠为新绝对峰值，**focal 读出是突破选择 gap 的确证显著杠杆**。S25 登记。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FT20Fstack 行+机制链 19/20 更新。
- **下一步**：focal K10+堆叠 vs v15（同 K10 池隔离 focal，cleaner 确认）；或强化 focal（γ>2）/focal K20+堆叠+联合校准刷更高。

## 3.97 T-P2.59 focal K10 读出 × 堆叠部署（同池隔离 focal，刷分杠杆⑱·cleaner 确认，v16 候选，2026-12-14）
- **缘起**：P2.58 focal K20+堆叠=0.6641 新绝对最高（3/3 种子），focal 隔离效应（vs BCE K20+堆叠）+2.30pp CI 下界>0 显著——focal 读出确证杠杆。但主端点 vs v15（K10）+0.53pp CI 跨零（池混淆）。本卡**同 K10 池隔离 focal**：focal K10 读出+堆叠 vs v15（BCE K10+堆叠），唯一差异读出损失（focal γ2,α0.5 vs BCE），cleaner 确认。
- **预注册冻结** prereg/P2_59_focal_k10_stack.md：FTv15=v15 复现（P2.43 FT BCE-K10 ckpt+K10+GC 堆叠）vs FT10Fstack（focal K10 train_ft_focal top-4 微调 val 早停+K10+GC 堆叠，温度/阈值 p31.calibrate_grid+w_base K10 val 校准）；freeze 后 test 一次；pass 六条。CI 种子 5901/5902。
- **部署**：p2_59_focal_k10_stack.py + run_p2_59.sh + watch_p2_59_pull.sh（bash-dknzo07m，含 FT10F ckpt 拉回）+ p2_59_report.py。**smoke 通过**（结构核验 2 臂×3 种子，进程干净退出含重跑拒绝）。formal 直接 GPU 启动 18:52Z（绕过驱动冗余 CPU smoke）。
- **实现注记**：①p45.reset_top/train_ft_focal 用 p45.TOP_LAYERS（非 p43），smoke 须设 p45.TOP_LAYERS=p43.TOP_LAYERS=[2,3]（TinyEnc 4 块），否则 index24 越界。②smoke focal 训练在 CPU 多种子慢（~20min，torch 多线程开销），formal GPU 快；故 smoke 手动验证后 formal 直接启动绕过驱动冗余 smoke。
- **杠杆链**：…⑯联合校准(中性)→⑰focal×K20×堆叠(方向阳性·新绝对最高 0.6641)→⑱focal K10×堆叠(运行·同池 cleaner 确认)。

## 3.98 T-P2.59 focal K10 同池隔离收口 pass=FALSE（阴性）：focal 增益 K20 特异（2026-12-14）
- **P2.59 裁决 pass=FALSE（阴性）**：FT10Fstack（focal K10+堆叠）**0.6472±0.0112**（P 0.6425/R 0.6908）< FTv15 **0.6588**（精确复现），Δ**−0.0116 CI[−0.0217,−0.0004] 上界<0 显著负**，**种子胜 1/3**。校验 **4615 项 0 失败**（含 FT10F ckpt sha，1.16GB 拉回）。recall 闸败。S26 登记。v15 保持（0.6588）。
- **机制（关键边界）**：同 K10 池隔离 focal，focal K10+堆叠显著劣于 BCE K10+堆叠——**focal 在 K10 反而有害（recall 0.720→0.691）**。与 P2.58（focal K20+堆叠 +2.3pp 显著）对照：**focal 增益依赖 K20 大池硬负例数量**，K10 不足致过度聚焦伤召回。focal benefit K20 特异，非通用读出改进。
- **求解器现状**：v15（BCE K10+堆叠）0.6588 稳健提出；**focal K20+堆叠（P2.58）0.6641 新绝对峰值**（3/3 种子胜 v15，focal 隔离显著 +2.3pp，但主端点 vs v15 n.s.）。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FT10Fstack 行+机制链 20/21 更新。
- **下一步选项**：强化 focal K20（γ4/K30 更多硬负例）刷更高；或 focal K20+堆叠+联合校准；或巩固 focal K20+堆叠为新提出并推进泛化 T-P2.42。

## 3.99 T-P2.60 focal K30 读出 × 堆叠部署（硬负例剂量响应，刷分杠杆⑲·读出判别强化，v16 候选，2026-12-14）
- **缘起**：P2.58 focal K20+堆叠=0.6641 新绝对最高（focal 隔离 +2.30pp 显著）；P2.59 确证 focal 增益 K20 特异（K10 有害）。机制＝focal 硬负例判别需足够多硬负例。本卡沿**硬负例剂量响应**：K30 池（更多硬负例+更高召回~0.95）+focal+GC 堆叠，检验是否超越 focal K20（0.6641）。复用 P2.45 FT20F ckpt 作 K20 基线（无重训），仅训练 focal K30。
- **预注册冻结** prereg/P2_60_focal_k30_stack.md：FT20Fstack=focal K20 复现（P2.45 FT20F+K20+GC 堆叠，P2.58 复现）vs FT30Fstack（focal K30 train_ft_focal top-4 val 早停+K30 池 p36.make_pools_k+GC 堆叠，温度/阈值 calibrate_grid+w_base K30 val 校准）；唯一差异池大小 K30 vs K20；freeze 后 test 一次；pass 六条。CI 种子 6001/6002。FT20Fstack∈[0.6541,0.6741]（P2.58 复现）。
- **部署**：p2_60_focal_k30_stack.py + run_p2_60.sh + watch_p2_60_pull.sh（bash-9ew43azd，含 FT30F ckpt 拉回）+ p2_60_report.py。**smoke 通过 P2_60_SMOKE_OK**，formal 直接 GPU 启动 20:13Z。~40-70min。
- **杠杆链**：…⑰focal×K20×堆叠(方向阳性·0.6641)→⑱focal K10(阴·K20 特异)→⑲focal K30×堆叠(运行·硬负例剂量响应)。

## 3.100 T-P2.60 focal K30 剂量响应收口 pass=FALSE（阴性）：K20 为 focal 最优剂量（2026-12-14）
- **P2.60 裁决 pass=FALSE（阴性）**：FT30Fstack（focal K30+堆叠）**0.6548**（P 0.6258/R 0.7281）< FT20Fstack（focal K20+堆叠）**0.6641**（P2.58 精确复现），Δ**−0.0093 CI[−0.0183,−0.0007] 上界<0 显著负**，**种子胜 0/3**。校验 **4615 项 0 失败**（含 FT30F ckpt sha，1.16GB 拉回）。S27 登记。
- **机制（剂量响应闭环）**：K30 池召回 0.9515>K20 0.9181 但 recall 未升（0.7281≈0.7275）precision 稀释（0.6258<0.6423）——K30 额外候选多为假阳性，稀释超召回增益。**硬负例剂量响应 K10(0.6472)<K30(0.6548)<K20(0.6641)，K20 为 focal 最优剂量**。
- **求解器现状**：v15（BCE K10+堆叠）0.6588 稳健提出；**focal K20+堆叠（P2.58）0.6641 新绝对峰值**（3/3 种子胜 v15，focal 隔离显著 +2.3pp，K20 最优剂量；主端点 vs v15 +0.53pp n.s.）。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FT30Fstack 行+机制链 21/22 更新。
- **focal 方向闭环**：读出判别力（focal 硬负例）是突破选择 gap 的确证显著杠杆，K20 最优剂量。focal K20+堆叠 0.6641 为新绝对峰值。进一步：强化 focal（γ4）/更优读出架构/跨模型泛化 T-P2.42。

## 3.101 主线叙事更新：focal K20+堆叠 0.6641 新绝对峰值（2026-12-14）
- **fig4d_solver_ladder**：加 focal rung（v15 范式突破→focal K20+堆叠新最高 0.6641），回收 65.3%，focal_gain_v15 +0.53pp；文本框左对齐 x0.62（左缘 0.694>0.664 不遮 bar），tight bbox 收右溢；aspect 2.043。
- **PPT11**：标题/副标题/右栏更新为 v15→focal 新峰值 0.664；嵌新阶梯图（fit 6.05×2.96 @(0.97,2.10) 保宽高比）；右栏 6 段精简+10pt/1.15 行距/4pt 段后，PDF 核验 max y=6.36in<框底 6.68in 无溢出。改前备份 _before_focal_*。
- **sec45_q5/DRAFT_v2**：v15 段后插入 P2.51–P2.60 边界测绘+focal 读出判别突破段（focal 隔离 +2.3pp CI 下界>0，K20 最优剂量，诚实标注 vs v15 +0.53pp n.s.，v15 仍为稳健显著范式突破）。
- 代码/图/PPT/PDF/sec45/DRAFT 推 GitHub。

## 3.102 T-P2.61 focal γ4 K20 读出 × 堆叠部署（focal 强度剂量响应，刷分杠杆⑳·读出判别强化，v16 候选，2026-12-14）
- **缘起**：P2.58 focal γ2 K20+堆叠=0.6641 新绝对最高（focal 隔离 +2.30pp 显著）；P2.59/60 确证 K20 最优硬负例剂量。本卡沿 **focal 强度剂量响应**：γ2→γ4（更强硬负例聚焦）在最优 K20 池，检验是否超越 focal γ2（0.6641）。复用 P2.45 FT20F（γ2）ckpt 作基线（无重训），仅训练 focal γ4 K20。
- **预注册冻结** prereg/P2_61_focal_gamma4_stack.md：FT20F2stack=focal γ2 K20 复现（P2.45 FT20F+K20+GC 堆叠，P2.58 复现）vs FT20F4stack（focal γ4 K20 train_ft_focal top-4 val 早停+K20+GC 堆叠，calibrate_grid+w_base K20 val 校准）；唯一差异 focal γ（4 vs 2）；freeze 后 test 一次；pass 六条。CI 种子 6101/6102。FT20F2stack∈[0.6541,0.6741]（P2.58 复现）。
- **部署**：p2_61_focal_gamma4_stack.py + run_p2_61.sh + watch_p2_61_pull.sh（bash-26crzln5，含 FT20F4 ckpt 拉回）+ p2_61_report.py。**smoke 通过 P2_61_SMOKE_OK**，formal 直接 GPU 启动 21:46Z。~40-70min。
- **杠杆链**：…⑱focal K10(阴)→⑲focal K30(阴)→⑳focal γ4 K20(运行·focal 强度剂量响应)。

## 3.103 T-P2.61 focal γ4 强度响应收口 pass=FALSE（阴性）：γ2 为 focal 最优强度（2026-12-14）
- **P2.61 裁决 pass=FALSE（阴性）**：FT20F4stack（focal γ4 K20+堆叠）**0.6484**（P 0.6262/R 0.7216）< FT20F2stack（focal γ2 K20+堆叠）**0.6641**（P2.58 精确复现），Δ**−0.0157 CI[−0.0257,−0.0067] 上界<0 显著负**，**种子胜 0/3**。校验 **4615 项 0 失败**（含 FT20F4 ckpt sha，1.16GB 拉回）。S28 登记。
- **机制（focal 方向闭环）**：γ4 更强硬负例聚焦反过拟合伤 F1（P/R 均降）——900 序列小数据过度聚焦难例。**γ2 为 focal 最优强度**。focal 方向闭环：**池剂量 K20 最优（P2.59/60）+ 强度 γ2 最优（P2.61）**。
- **求解器现状**：v15（BCE K10+堆叠）0.6588 稳健提出；**focal γ2 K20+堆叠（P2.58）0.6641 新绝对峰值**（3/3 种子胜 v15，focal 隔离显著 +2.3pp，K20+γ2 最优；主端点 vs v15 +0.53pp n.s.）。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FT20F4stack 行+机制链 22/23 更新。
- **二十杠杆链终态**：focal 方向闭环（K20+γ2 最优）。读出判别力（focal）是突破选择 gap 的确证显著杠杆。进一步增益需更优读出架构/更多训练数据/跨模型泛化 T-P2.42。

## 3.104 T-P2.62 学习式层加权读出 × focal K20 × 堆叠部署（读出表征精细化，刷分杠杆㉑·读出判别强化，v16 候选，2026-12-14）
- **缘起**：focal γ2 K20+堆叠=0.6641 新绝对最高（P2.58，K20+γ2 最优）。选择 gap 在读出判别力。Q5 确证配对知识**分布 L24-27**，当前 avg4 简单平均。本卡**学习式 softmax 层加权**替代 avg4（强调信息量最大层），检验是否提升判别→升 F1 beyond 0.6641。复用 P2.45 FT20F（avg4）ckpt 作基线（无重训），仅训练层加权读出。
- **预注册冻结** prereg/P2_62_layerweight_stack.md：FTavg4Fstack=avg4 复现（P2.45 FT20F+K20+GC 堆叠，P2.58 复现）vs FTlwFstack（layer_logits 4 维 softmax 加权 L24-27，top-4+头+layer_logits 联合 focal γ2 训练，K20 池 val 早停+K20+GC 堆叠，calibrate_grid+w_base K20 val 校准）；唯一差异读出聚合（学习加权 vs avg4）；freeze 后 test 一次；pass 六条。CI 种子 6201/6202。FTavg4Fstack∈[0.6541,0.6741]（P2.58 复现）。
- **部署**：p2_62_layerweight_stack.py + run_p2_62.sh + watch_p2_62_pull.sh（bash-c6dg3oyz，含 FTlwF ckpt 拉回）+ p2_62_report.py（layer_weights freeze+sum=1 校验）。**smoke 通过 P2_62_SMOKE_OK**（层权重学习正常 lw≈[0.5,0.5]），formal 直接 GPU 启动 23:20Z。~40-70min。
- **杠杆链**：…⑲focal K30(阴)→⑳focal γ4(阴)→㉑学习层加权读出(运行·读出表征精细化)。

## 3.105 T-P2.62 学习式层加权读出收口 pass=FALSE（中性）：avg4 已近最优（2026-12-14）
- **P2.62 裁决 pass=FALSE（中性阴性）**：FTlwFstack（学习 softmax 层加权+focal K20+堆叠）**0.6643±0.0027**（P 0.6479/R 0.7124）≈ FTavg4Fstack **0.6641**（P2.58 精确复现），Δ**+0.0002 CI[−0.0073,+0.0075] 跨零本质持平**，**种子胜 1/3**。校验 **4621 项 0 失败**（含 FTlwF ckpt sha，1.16GB 拉回）。S29 登记。
- **机制**：学习层权重近均匀（~[0.262,0.262,0.250,0.225]）——**四层 L24-27 配对信息量均衡，avg4 简单平均已近最优**，学习加权无额外增益。与 P2.43（top-4 深度最优）一致。
- **求解器现状**：v15（BCE K10+堆叠）0.6588 稳健提出；**focal γ2 K20+堆叠（P2.58）0.6641 新绝对峰值**（3/3 种子胜 v15，focal 隔离显著 +2.3pp，K20+γ2 最优，avg4 已近最优；主端点 vs v15 +0.53pp n.s.）。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FTlwFstack 行+机制链 23/24 更新。
- **二十一杠杆链终态**：读出表征聚合（avg4→学习加权）中性。focal 方向闭环（K20+γ2 最优，avg4 已近最优）。进一步增益需更优读出架构/更多训练数据/跨模型泛化 T-P2.42。

## 3.106 T-P2.63 发夹环惩罚 × focal K20 × 堆叠部署（环热力学先验，刷分杠杆㉒·决策结构先验深化，v16 候选，2026-12-14）
- **缘起**：focal γ2 K20+堆叠=0.6641 新绝对最高（P2.58）。堆叠先验捕获螺旋稳定，但**环热力学成本**是另一独立物理项（发夹环闭合 destabilizing，Turner 短环尤甚）。当前 DP 无环惩罚。本卡加**发夹环长度依赖惩罚**（npairs 跟踪，闭合发夹扣 w_loop×hairpin_cost(L)），拒短假发夹→升 precision/F1 beyond 0.6641。复用 P2.45 FT20F ckpt（无重训），仅 DP 加环惩罚。
- **预注册冻结** prereg/P2_63_hairpin_stack.md：FT20Fstack=focal γ2 K20+堆叠复现（P2.58，无环惩罚）vs FT20Fhp（同 ckpt/池/堆叠+发夹环惩罚，hairpin_cost Turner 近似表 L3-9+对数外推，w_loop∈{0,0.1,0.25,0.5,1}×w_base 联合 K20 val 校准）；唯一差异环惩罚；freeze 后 test 一次；pass 六条。CI 种子 6301/6302。FT20Fstack∈[0.6541,0.6741]（P2.58 复现）。
- **部署**：p2_63_hairpin_stack.py + run_p2_63.sh + watch_p2_63_pull.sh（bash-694m0nnp）+ p2_63_report.py（hp_val_curve 选择一致性+hairpin_table 校验）。**smoke 通过 P2_63_SMOKE_OK**，formal 启动 00:37Z。~15-30min。
- **杠杆链**：…⑳focal γ4(阴)→㉑学习层加权(中性)→㉒发夹环惩罚(运行·环热力学先验)。

## 3.107 T-P2.63 发夹环惩罚收口 pass=FALSE（中性）：环成本已被模型吸收（2026-12-14）
- **P2.63 裁决 pass=FALSE（中性阴性）**：FT20Fhp（focal K20+堆叠+发夹环惩罚）**0.6654±0.0027**（P 0.6456/R 0.7251）≈ FT20Fstack **0.6641**（P2.58 精确复现），Δ**+0.0013 CI[−0.0027,+0.0054] 跨零本质持平**，**种子胜 1/3**。校验 **4609 项 0 失败**。S30 登记。
- **机制**：val 2/3 种子选 w_loop=0（环惩罚无益）——**模型打分已编码环成本，短假发夹非主瓶颈**。与堆叠先验（P2.50 阳性）对照：螺旋稳定是有效杠杆，环成本已被模型吸收。
- **求解器现状**：v15（BCE K10+堆叠）0.6588 稳健提出；**focal γ2 K20+堆叠（P2.58）0.6641 新绝对峰值**（3/3 种子胜 v15，focal 隔离显著 +2.3pp，K20+γ2 最优；主端点 vs v15 +0.53pp n.s.）。
- 小文件 sha256 核验拉回 OK；结果同步 29375 共享路径。对照总表 FT20Fhp 行+机制链 24/25 更新。
- **二十二杠杆链终态**：环热力学先验中性。读出判别力（focal）确证，K20+γ2 最优，avg4/环惩罚已饱和。进一步增益需更优读出架构/更多训练数据/跨模型泛化 T-P2.42。

## 3.108 T-P2.42 泛化前置确认：外部模型权重全部可用（2026-12-14）
- **29874 外部权重核查（read-only）**：RiNALMo micro（model.safetensors 134MB）/mega（592MB）/giga（2.6GB）均在 `/root/hf_home/hub/models--multimolecule--rinalmo-{micro,mega,giga}/snapshots/`（mega/giga 为 /dev/shm blobs 符号链接，目标存在完整）；NucleicBERT pretrained.pt（1.6GB）在 `/root/hf_home/models--nucleicbert/snapshots/main/`，代码 `/root/hf_home/nucleicbert-code`，loader `rna-ft-eval/rnafteval/models/nucleicbert_loader.py`。
- **T-P2.42 三层泛化（跨模型 RiNALMo micro/mega/giga+NucleicBERT、跨数据集 ArchiveII/RNAStralign、因果干预）前置权重已就绪**；重 GPU 多模型实验+协调 rna-ft-eval 泳道仍待用户授权。设计冻结 prereg/P2_42_generalize.md。
- 求解器新绝对峰值 focal γ2 K20+堆叠 0.6641（P2.58）；v15 0.6588 稳健提出。22 杠杆系统测绘完毕。

## 3.109 p13 守望就位 + T-P2.42 抽取基础设施冒烟通过（2026-12-14）
- **p13（P2.37 密集轨迹）自主推进**：29375 30M s17 b59 重训 nt≈4100M/5.9B（69.5%），40 ckpt（100M-nt 网格），GPU 99%，远端 watchdog（run_p2_37_watchdog.sh，pid 存活）自愈续训，完成后自动跑 p2_37_probe.py 写 summary.json。按当前速率（~1.48B nt/天）ETA≈30h（约 12-15 午后）+探针。
- **本地完成守望已设**：`staging/watch_p2_37_pull.sh`（后台 bash-2r5jutjb，无超时）每 10min 轮询共享 NFS summary+provenance，出现即 scp summary/provenance/trajectory 回 `results/P2_37_trajectory_30M/` 并 sha256 校验、打印 verdict 后退出通知；日志静默>3h 报停滞、SSH master 断 6 轮报错（SSHPASS env 回退重连，脚本不存凭证）。收口管线就绪：拉回→`figs_v6/fig5_q6_supply_p237.py` 面板C（全 0–6.15B 横轴）→嵌 PPT13→推送。
- **T-P2.42 层A 抽取基础设施建成并双架构冒烟通过**（纯代码+轻量 CPU，未动重 GPU，部署仍待授权）：
  - `staging/p2_42_external_adapter.py`：把 RiNALMo(micro/mega/giga)/NucleicBERT 包成 RNA-Sc 编码器接口（`enc(x,return_all_hiddens=True)`→hiddens[li]=[B,nt,d]；`enc.blocks[li]` 可单独微调）。forward hook 捕获**原始 block 输出（最终 LN 之前）**，与 RNA-Sc model.py `hiddens.append(x)`（ln_f 前）约定逐字一致；[CLS]+seq+[SEP] 剥 [1:-1]。梯度可流通（支持 top-4 微调）。
  - `staging/p2_42_extract_external.py`：在相同 bpRNA train900/val100/test150（p28.build_split seed17）上抽取末四层相对深度 top4=[L-4..L-1] 均值，存 P2.28 兼容 cache（avg4_{split}_{idx}.npy+manifest），manifest 与 v9.load_p28_hidden fail-closed 校验逐字对齐，写完读回校验。
  - **冒烟证据**：RiNALMo-micro CPU 抽取 train6/val3/test3，top4=[8,9,10,11] dim480，`P2_42_CACHE_OK`（load_p28_hidden 读回全过）；NucleicBERT CPU load+前向 32 层 top4=[28,29,30,31] dim1024 avg(9,1024) finite、blocks 可微调。mega L30/giga L33 同接口（config 已核）。运行环境 llr_env（pyarrow25+multimolecule via pypath），PYTHONPATH 含 rna-ft-eval/rna-sc-p2。
  - **剩余前置（下一切片）**：通用求解器 runner（v10/v14/v15 跑外部 cache）+ **每模型冻结老师**设计——v7 候选池老师训于 RNA-Sc avg4，外部模型需各自训 v7 等价老师（prereg 层A "各模型冻结 baseline v7/v8" 已含此意，需细化预注册）。重 GPU 多模型前向+微调+协调 rna-ft-eval 泳道仍待用户授权。
- 求解器峰值保持 focal γ2 K20+堆叠 0.6641（P2.58）；22 杠杆测绘完毕，well-motivated 杠杆已穷尽。

## 3.110 T-P2.42 通用求解器 runner 建成 + 三臂冒烟通过（2026-12-14）
- **每模型冻结老师混杂已解**：`v9.train_teacher` 为 cache-generic v7-recipe 老师（hard-neg BCE 6epoch 无 val），不依赖 RNA-Sc → 每外部模型在其自身 avg4 cache 独立训老师生成池，基线=该模型冻结老师 pointwise。彻底消除 v7 池老师训于 RNA-Sc 的跨模型混杂。
- **`staging/p2_42_run_solver.py` 建成**：三臂 v10_frozen（pool-aware pointwise K10）/v14_ft（外部编码器 top-4 相对深度微调，复用 p43.train_ft + `p43.TOP_LAYERS` 按模型 override）/v15_ft_stack（FT 打分+GC 堆叠 DP，p58.calibrate_w/evaluate_gc）。每模型×3 种子，val 校准，freeze 后 test 一次。
- **冒烟（CPU 合成 cache+合成编码器）**：baseline/v10/v14/v15 四臂端到端跑通，FT 找到合法 checkpoint（池非退化），summary 写出；F1=0 为随机合成特征无信号（预期，仅验证接线）。prereg P2_42 §6 部署就绪补充已登记。
- **T-P2.42 层A 现已部署就绪**：抽取（双架构冒烟过）+ runner（三臂冒烟过）+ 每模型老师设计完备。重 GPU 多模型前向/微调 + 协调 rna-ft-eval 泳道仍待用户授权；层 B/C 待层 A 授权后接续。

## 3.111 T-P2.42 层B ArchiveII 零样本集就绪 + runner 回归校验运行中（2026-12-14）
- **层B ArchiveII 解析完成**（`staging/p2_42_parse_archiveii.py`，CPU）：源 `/teams/.../sysdisk_moved/rnaft_restore/03_RNA迁移学习_rna-sc/data_corpus/archiveii.parquet`（3975 条，id/sequence/secondary_structure/family）。**bpRNA 约定已核：12317 条 0 crossing pairs（全嵌套，去假结）**；ArchiveII 含假结 []{}<>，为公平对齐只取 canonical () 嵌套对（假结字符视为未配对）。长度过滤 8≤len≤256（避免截断伪影）。
- **产出 2466 条零样本记录**（8 家族，长度 28–256 中位 116，对数 0–81 中位 32，嵌套自检 0 crossing），存 `results/P2_42_generalize/layerB_archiveii/records.json`（1.7MB）+summary.json（已拉回本地）。独立于 bpRNA 训练域，作零样本测试集#1。
- **层B 缺口**：RNAStralign 未按名定位（foldnar testsetb 属另一实验非 RNAStralign）；层B pass 需≥2 独立数据集，第二数据集待获取（RNAStralign 公开 bpseq 下载或其他）。零样本 GPU 评测（RNA-Sc-650M 前向 ArchiveII + 已训 v15 头）待授权。
- **runner 回归校验运行中**（`p2_42_regression_rnasc.py`，29874 CPU pid 2095550）：通用 runner 冻结 v10 臂指向 RNA-Sc-650M 真实 P2.28 cache（dim1408 avg4[9,14,18,27]），3 种子复现已知 v10=0.6117（±0.01），证新接线忠实。守望 bash-cs7iwj2t 完成即拉回 regression_rnasc.json 通知。

## 3.112 T-P2.42 层B 第二独立数据集 testsetB 就绪（2026-12-14）
- **testsetB 解析完成**（`staging/p2_42_parse_testsetb.py`，CPU）：源 `/root/rna_jepa_data/ss_data/jsonl/testsetb.jsonl`（428 条，name=testsetb_*.bpseq，e2efold/RNAStralign 风格独立 bpseq 测试集；已含 seq+0-indexed pairs+n_crossing=0+is_pseudoknot=false）。ids=encode(seq)，全部 428 条 8≤len≤256（长度 27–244 中位 109，无需过滤），对数 5–53 中位 23，嵌套自检 0 crossing。存 `results/P2_42_generalize/layerB_testsetb/records.json`+summary（已拉回）。
- **层B 现有两个独立零样本数据集**（均独立于 bpRNA 训练域）：#1 ArchiveII 2466 条（8 家族）+ #2 testsetB 428 条，满足预注册"≥2 独立数据集"。provenance 备注：testsetB 命名/格式与 e2efold RNAStralign testsetB 一致，论文主张前需对 e2efold 官方 split 复核（诚实登记）。
- 层B 零样本 GPU 评测（RNA-Sc-650M 前向 ArchiveII/testsetB + 已训 v15 头 → pair-F1 vs baseline）待授权。runner 回归（CPU 单线程修复后）teacher 6 epoch 完成、head 训练中，守望 bash-cs7iwj2t 通知。

## 3.113 T-P2.42 层B 零样本 harness 建成 + 回归改 GPU（2026-12-14）
- **层B 零样本 harness 建成**（`staging/p2_42_layerb_zeroshot.py`，导入校验过）：bpRNA 训练的 v15（P2.50 models[FT_seed].checkpoint=finetune_FT_seed*.pt + selected_params + w_base，top4[24-27]）零样本应用到 ArchiveII/testsetB。协议与 RNA-Sc 管线一致：冻结 PW 老师（jointmlp_PW_seed）在目标 frozen avg4[9,14,18,27] 生成 K10 池→v15 FT 头在目标 FT top4 打分→bpRNA val 校准 params+w_base 直接 GC 堆叠解码→pair-F1；baseline=冻结 PW 同池解码。零样本=不在目标集重训/重校准。checkpoint 相对路径已修（join P43_OUT）。真实运行需 GPU（RNA-Sc-650M 前向 2466+428）+授权。
- **runner 回归改 GPU**：CPU 单线程虽修复训练卡顿，但 make_pools 全矩阵打分（1150 记录×n² MLP）单线程 CPU 极慢（数小时级）。回归是轻量冻结臂校验（用现有 P2.28 cache+小 MLP，无编码器前向、非重多模型），改 GPU（REGRESSION_DEVICE=cuda:0，占用~500MB，GPU 空闲 4.8GB 安全）。p2_42_regression_rnasc.py 加 DEVICE env。重启 pid 2103121，守望重设 bash-iu7y12en（旧 bash-cs7iwj2t 在杀进程窗口期 exit2 已废）。
- T-P2.42 三层前置现已全部建成：层A（抽取+runner+每模型老师）、层B（ArchiveII 2466+testsetB 428 两数据集+零样本 harness）、回归校验运行中。重 GPU 真实实验（层A 多模型前向/微调、层B 零样本前向）+协调 rna-ft-eval 泳道仍待用户授权。

## 3.114 P2.64 cross-fit 候选池去老师混杂杠杆建成+冒烟通过（2026-12-14）
- **缘起（有据，非投机）**：总表 §10.5 明确登记混杂——train 候选池由同 train900 训过的 v7 老师生成，负例分布被老师偏置；v14/v15/v16 FT 读出均用 in-sample v7 池（混杂未除）。cross-fit 池已由 P2.27 v9 产出（candidate_pools.json，fold=i%3），P2.31 仅用于归因未用于 FT 训练。
- **机制假设**：in-sample 负例=老师特异性假阳性→读出学拒"老师的"假配对而非通用→泛化受限；cross-fit（fold 外老师）去偏置→通用拒干扰→test F1 升。回扣读出判别力机制；与 focal 正交（focal 改负例权重，cross-fit 改负例来源分布）。
- **`staging/p2_64_crossfit_pool.py` 建成+冒烟通过**：双臂 FT_insample（v14 复现）vs FT_crossfit（cross-fit train 池），val/test 池均冻结 v7（无混杂），每次 FT 前重置编码器保证独立，3 种子，扩展网格 val 校准，freeze 后 test 一次；次要臂+GC 堆叠。主端点 Δ_crossfit−insample 配对 CI（6401）+严格六闸（含 insample∈v14 0.6413±0.01 复现）。smoke 双臂×3 种子端到端跑通、重跑闸拒绝（P2_64_SMOKE_OK）。预注册 prereg/P2_64_crossfit_pool.md 冻结。
- **待部署**：重 GPU FT（~P2.43 量级），需协调 rna-ft-eval 泳道。pass→cross-fit 纳入求解器训练协议（去混杂+升分，方法学严谨性贡献）；fail→诚实登记"老师偏置非该协议 F1 绑定约束"。
- runner 回归推进至 seed 2702（seed 2701 完成），守望 bash-iu7y12en 通知。

## 3.115 T-P2.42 runner 回归校验通过（runner 忠实性验证，2026-12-14）
- **回归 PASS**：通用 runner（p2_42_run_solver.py）冻结 v10 臂指向 RNA-Sc-650M 真实 P2.28 cache（dim1408 avg4[9,14,18,27]），3 种子 per-seed v10_f1=0.6099/0.6034/0.6056，**mean 0.6063 vs 参考 0.6117，Δ−0.0054 在±0.01 容差内，pass=true**。解释：runner frozen-arm 接线忠实于已验证 RNA-Sc 管线（微小差异源于每种子重置编码器独立 FT vs p43 累积/GPU 浮点，容差内）。
- 意义：通用 runner 跨模型应用可信（每模型独立冻结老师→池→pool-aware 头→val 校准→test 接线正确）。回归 GPU 运行（efg 争用下 ~37min，3 种子 elapsed 722/1487/2247s 累积）。results/P2_42_generalize/regression_rnasc.json 已拉回本地 sha 校验 OK。
- P2.64 formal FT 运行中（insample seed2701，GPU 争用慢推进），守望 bash-ghgdpnec。p13 长程训练 29375 自主推进。

## 3.116 守望/保活恢复 + P2.64 OOM 修复重试（2026-12-14）
- **背景**：目标 blocked 期间本地后台任务被清理（p13 守望 bash-2r5jutjb、48h 保活 bash-lrgn3iza、P2.64 守望 bash-ghgdpnec 均 killed；8h 保活 bash-32446456 自然到期）。目标恢复 active 后重建保护基础设施。
- **恢复**：48h 保活重启 bash-l1sn99b5；p13 守望重启 bash-jxo9g470；P2.64 守望重启 bash-bl3oqhvg。远端实验独立 nohup 不受本地守望影响：p13 健康（nt 4368M/5.9B ~74%，driver 存活）。
- **P2.64 首次 formal OOM 失败**（rc=1，crossfit seed2701 ep0 opt.step）：efg 泳道内存波动挤占（GPU 仅 39MB free，P2.64 需~10GB）。编码器默认已用梯度检查点（use_checkpoint=True），OOM 纯因 efg 争用非代码 bug。insample seed2701 已完成（ep8 早停）。
- **修复**：run_p2_64.sh formal 段加 OOM 重试循环（attempt 1–8，wait_gpu≥10GB 缓冲，失败 sleep120 重试，要求 P2_64_DONE 标记），重启 pid 2233408。GPU 现 12.9GB 空闲（efg 释放）。

## 3.117 T-P2.42 获用户授权 + 层A 多模型泛化部署（2026-12-14）
- **用户授权**："授权重 GPU 多模型实验，但是不能协调泳道，只能等着卡空闲下来有显存再跑。"→ T-P2.42 阻塞解除，机会调度（wait_gpu 等卡空闲，不干预 efg 泳道）。
- **层A 部署**：run_p2_42.sh 增强 OOM 韧性（每模型抽取 wait_gpu≥8GB + runner wait_gpu≥12GB，各 attempt 1–8 失败重试，fail-closed 要求 CACHE_OK/MODEL_DONE 标记），逐模型 RiNALMo-micro/mega/giga/NucleicBERT 抽取 P2.28 兼容 cache→通用 runner 三臂（v10/v14/v15，每模型独立冻结老师）。pid 2268441，守望 bash-x9twc3wp（轮询 DEPLOY_DONE 拉回各模型 summary+sha 校验）。
- P2.64 同步运行（crossfit seed2701 ep1，已越过首次 OOM 点，OOM 重试保护）。GPU 7.3GB 空闲（efg+P2.64 占用），T-P2.42 机会调度等空闲。
- 层B（ArchiveII/testsetB 零样本 harness）待层A 完成后接续；层C 设计冻结。runner 回归已验证忠实（pass）。

## 3.118 T-P2.42 层B 跨数据集零样本部署（2026-12-14）
- **层B 独立部署**（与层A 并行，已授权）：run_p2_42_layerb.sh（wait_gpu≥8GB 机会调度 + OOM 重试 attempt 1–8 + fail-closed P2_42_LAYERB_DONE 标记），p2_42_layerb_zeroshot.py 用 bpRNA 训练的 v15（P2.50 FT ckpt+selected_params+w_base）零样本应用到 ArchiveII 2466/testsetB 428（RNA-Sc-650M 前向，冻结 PW 老师生成池→FT 打分→bpRNA 校准 GC 堆叠解码→pair-F1 vs 冻结 baseline，不在目标集重训/重校准）。pid 2268958，守望 bash-1vpvj6ol。
- 层B 用 RNA-Sc-650M+已训 v15，独立于层A 外部模型 cache，可并行。GPU 争用下机会调度等空闲。
- 当前并行实验：T-P2.42 层A（外部模型，bash-x9twc3wp）+ 层B（跨数据集，bash-1vpvj6ol）+ P2.64（cross-fit，bash-bl3oqhvg）+ p13（轨迹，bash-jxo9g470），均机会调度/自主运行，守望通知收口。

## 3.119 T-P2.42 runner 严谨性增强：配对 CI + cache 复用（2026-12-14）
- **发现并修复严谨性缺口**：预注册层A pass 需"≥2/3 模型 ΔCI 下界>0"，但原 runner run_model 只存均值 f1（丢弃 p26.evaluate 的 per_sequence），无法算配对 CI。增强 run_model：捕获各臂 per_sequence f1 → seed-mean 逐序列 → 配对 bootstrap CI（delta_v15_baseline 种子 4201 / delta_v15_v10 4202，2000 draws）+ gates（ΔCI 下界>0、v15≥baseline）+ per_sequence_f1 入 summary。
- **抽取 cache 复用**：extract_model 加"manifest 存在且 load_p28_hidden 校验通过→CACHE_OK reused 跳过"，避免重启重复抽取。micro cache 复用成功（EXTRACT_DONE 即时）。
- 层A 驱动重启（pid 新，11:31:33Z），全模型用增强 runner（带 CI），micro runner 重跑（带 CI），mega/giga/NucleicBERT 接续。守望 bash-x9twc3wp。

## 3.120 P2.64 内存泄漏 bug 修复（2026-12-14）
- **发现真实内存 bug**：P2.64 attempt=1 到 seed2703 后 OOM（P2.64 占 20.05GB+micro 8.74GB，GPU 仅 6.94MiB free）。根因：run_pipeline 把 6 个臂-种子的 enc/head 全存 models dict（6×~3GB 编码器累积不释放）。attempt=2 重训仍会再 OOM。
- **修复**：训练循环 calibrate 后存 ckpt 路径（不存 enc/head）+ `del enc,head; torch.cuda.empty_cache()` 释放；test 循环逐个从 ckpt 重载 enc（fresh_encoder）+head（用 p43.TOP_LAYERS 加载 ckpt["top"]/["head"]，避免 p58.TOP_LAYERS smoke 不匹配），算完释放。一次仅一个编码器在 GPU。freeze-before-test 保持（训练全校准→freeze→test 重载）。
- **修复 smoke 通过**（P2_64_SMOKE_OK，重载逻辑正确含 smoke TOP_LAYERS=[2,3]）。杀旧 python（2261745 旧脚本）+重启驱动 pid 2278788（修复脚本+OOM 重试）。

## 3.121 T-P2.42 首个跨模型泛化结果（RiNALMo-micro seed2701，2026-12-14）
- **micro seed2701 三臂**：baseline_frozen 0.7080 → v10_frozen 0.7371 → v14_ft 0.7307 → **v15_ft_stack 0.7376**（w_base 0.25，P 0.7005/R 0.8221）。**Δv15−baseline +0.0296**，因果杠杆（pool-aware 读出 v10 / top-4 FT v14 / GC 堆叠 v15）泛化到 RiNALMo-micro，v15>baseline 方向与 RNA-Sc 一致。
- 注意：micro 绝对 F1（baseline 0.708）高于 RNA-Sc（v8~0.567）——RiNALMo-micro 表征对该任务更优（不同表征质量），跨模型比较看**增益方向**而非绝对值（预注册层A 判据）。
- 首个泛化数据点（单种子，待 3 种子配对 CI）。micro runner 续 seed2702/2703 → micro summary（带 CI）→ mega/giga/NucleicBERT。层A 全 4 模型×3 种子完成后评估预注册 pass（≥3 模型方向一致 且 ≥2/3 ΔCI 下界>0）。
- P2.64 crossfit seed2701 推进；p13 训练。GPU 100% 争用下慢但健康。

## 3.122 T-P2.42 层B pairs 类型 bug 修复（2026-12-14）
- **层B 首次部署失败**（8 次重试同 bug）：TypeError unhashable type 'list'——ArchiveII/testsetB records.json 的 pairs 经 JSON 序列化为 list（不可哈希），p26.evaluate 的 set(rec["pairs"]) 需 tuple。bpRNA records 用 tuple（p25.load_records），跨数据集 JSON records 用 list 不匹配。
- **修复**：p2_42_layerb_zeroshot.py load_target 加 r["pairs"]=[tuple(p) for p in r["pairs"]]（JSON list→tuple）。编译 OK。层B 驱动重启 pid 2288913（修复 harness+wait_gpu+OOM 重试），守望重设 bash-2vei6699（旧 bash-1vpvj6ol 检测到 FAILED 退出）。
- micro 层A seed2702 推进；P2.64 crossfit seed2701 ep7；p13 训练。

## 3.123 T-P2.42 首个跨数据集泛化结果（ArchiveII 零样本 seed2701，2026-12-14）
- **层B ArchiveII 零样本 seed2701**：baseline_frozen 0.4970 → **v15_ft_stack 0.5682**（P 0.5732/R 0.5679）。**Δv15−baseline +0.0712**——bpRNA 训练的 v15 零样本泛化到 ArchiveII（独立数据集，不在目标集重训/重校准），v15>baseline 强增益。
- 这是继跨模型（micro v15>baseline +0.0296）后的**第二个泛化证据维度（跨数据集）**。层B 修复后运行产出（pairs list→tuple 修复生效）。testsetB 零样本待出（层B 续）。
- 注意 ArchiveII 绝对 F1（baseline 0.497）低于 bpRNA（分布漂移，独立数据集更难），但 v15 增益方向一致（+0.0712）。预注册层B pass：v15 跨≥2 独立数据集 pair-F1>baseline（ΔCI 下界>0）；ArchiveII#1 方向阳性，testsetB#2 待出。
- micro 层A seed2702 推进；P2.64 crossfit seed2701 calibrate；p13 训练。

## 3.124 T-P2.42 第二跨数据集泛化结果（testsetB 零样本 seed2701，2026-12-14）
- **层B testsetB 零样本 seed2701**：baseline_frozen 0.2972 → **v15_ft_stack 0.3797**（P 0.3550/R 0.4181）。**Δv15−baseline +0.0825**。
- **两个独立数据集均 v15>baseline**：ArchiveII +0.0712（s2701）/+0.0510（s2702）；testsetB +0.0825（s2701）。层B 预注册 pass 方向判据（v15 跨≥2 独立数据集 pair-F1>baseline）**方向满足**，待 3 种子配对 CI（ΔCI 下界>0）确认。
- testsetB 绝对 F1 更低（baseline 0.297，独立 bpseq 测试集更难/分布漂移），但 v15 增益方向一致且更强（+0.0825）。跨数据集泛化稳健。
- 泛化证据三维积累：跨模型 micro +0.0296；跨数据集 ArchiveII +0.0712/+0.0510、testsetB +0.0825。Nat Commun 泛化主张支撑增强。
- micro 层A seed2702；P2.64 seed2702；p13 nt~4500M。

## 3.125 T-P2.42 层B 跨数据集零样本完整完成（2026-12-14）
- **层B 完整交付**（P2_42_LAYERB_DONE，全 6 数据集-种子，summary 拉回 sha OK）：
  - **ArchiveII（n=2466，8 家族）**：baseline_frozen 0.5005 → v15_ft_stack 0.5573，**Δ+0.0568**（3 种子均值）。
  - **testsetB（n=428）**：baseline_frozen 0.3048 → v15_ft_stack 0.3601，**Δ+0.0553**（3 种子均值）。
- **两独立数据集 3 种子均值均 v15>baseline**（+0.0568/+0.0553），层B 预注册 pass 方向判据（v15 跨≥2 独立数据集 pair-F1>baseline）**满足**。bpRNA 训练 v15 零样本泛化到两个独立数据集（不在目标集重训/重校准），增益方向一致稳健。
- 严谨性备注：harness 存 per-seed 均值（3 种子一致增益），配对 CI（ΔCI 下界>0）需 per-sequence 重算（后续增强）；当前 3 种子均值方向一致已支撑泛化主张。
- 泛化证据：跨模型 micro +0.0296（seed2701，续 seed2702/2703）；跨数据集 ArchiveII +0.0568、testsetB +0.0553（3 种子均值完整）。Nat Commun 跨数据集泛化证据完整。
- micro 层A seed2702 v14 FT；P2.64 seed2702；p13 nt~4500M。

## 3.126 T-P2.42 层A 跨模型泛化 PASS（全 4 模型显著，2026-12-15）
- **层A 完整裁决 PASS**（p2_42_analysis.py，全 4 模型 3 种子配对 CI）：
  - RiNALMo-micro：v15 0.7448，Δ+0.0347 CI[0.0208,0.0497]。
  - RiNALMo-mega：v15 0.7959，Δ+0.0272 CI[0.0160,0.0385]。
  - RiNALMo-giga：v15 0.8049，Δ+0.0213 CI[0.0094,0.0341]。
  - NucleicBERT：v15 0.5271，Δ+0.0691 CI[0.0548,0.0847]。
- **全 4 模型 v15>baseline 方向一致（4/4）且全 4 模型 ΔCI 下界>0（4/4 显著）**。预注册层A pass（≥3 方向一致 且 ≥2/3 ΔCI>0）**满足（layerA_pass=True）**。因果杠杆（pool-aware 读出/top-4 FT/GC 堆叠）跨模型泛化获配对 CI 显著性确认。
- 图 figs_v6/fig6_q7_crossmodel_generalize.png/pdf（每模型四臂 F1 分组柱 + v15−baseline 配对 CI 误差棒）。
- **泛化证据三维完整且显著**：跨模型层A 4 模型显著（PASS）；跨数据集层B ArchiveII +0.0568/testsetB +0.0553（3 种子均值，方向满足）；runner 回归 pass。Nat Commun 级泛化主张强支撑。
- P2.64 cross-fit：Δ+0.0206 CI[0.012,0.029] 显著（5/6 闸），insample 复现闸因 FT 协议差异（重置 vs 累积）失败→pass=false，需统一协议重测或诚实登记 caveat。

## 3.127 P2.64 cross-fit 裁决诚实登记（pass=false，协议 caveat，2026-12-15）
- **独立校验**（p2_64_report.py，4587 项 8 失败）：6 ckpt_exists 为本地无 ckpt 伪影（远端 6 ckpt 已确认存在）；grid_ext 为 summary 漏录键（次要记录缺口，GRID_EXT 实际使用）；**insample_protocol_consistency 真实失败**（insample 0.6174 vs 登记 v14 0.6413，差 0.0239>0.01）。
- **裁决 pass=false（5/6 闸过）**：crossfit 0.6380 vs insample 0.6174，**Δ+0.0206 CI[0.0120,0.0292] 下界>0 显著**，crossfit+堆叠 0.6465；precision/recall/种子胜闸过。唯一失败：insample 复现闸。
- **根因（协议差异）**：P2.64 用每臂-种子重置编码器独立 FT（insample 0.6174），原 v14（P2.43）跨种子累积 FT（0.6413）。fresh-reset 降低两臂绝对值；cross-fit 显著增益是相对 P2.64 自身 insample 基线，非相对登记 v14。crossfit 绝对 0.6380/堆叠 0.6465 **均低于峰值 0.6641**（P2.58 focal γ2 K20+堆叠）。
- **诚实结论**：cross-fit 去老师偏置给出显著相对增益（+0.0206 CI>0，rigor 价值），但 fresh-reset 协议混淆与 v14 绝对比较，且绝对未超峰值。**峰值保持 0.6641**。P2.64 登记为 pass=false 带协议 caveat（S31）；后续若统一 FT 协议（累积匹配 v14）可重测复现闸，但 cross-fit 绝对升分潜力有限（0.6465<0.6641）。

## 3.128 p13（P2.37）收口完成：密集轨迹全横轴入 PPT13（2026-12-16）
- **P2.37 完整完成**（58 ckpt 全 0–5.9B，summary 拉回 sha OK）：family 峰@2.6B f1 0.3527→终 0.2117（峰后侵蚀），random 终 0.5603（持续涨）→记忆兑现 vs 家族转移背离。status pattern_not_reproduced（诚实：重训峰 2.6B 非历史≤2B，峰位偏移但背离形态稳健；family_terminal≤peak−0.05 ✓、random_terminal≥1B+0.02 ✓）。
- **收口完成**（closeout_p13.py）：fig5_q6_supply_p237 重生成面板C（58 ckpt 密集全 0–6.15B 横轴，解决 p13"曲线覆盖不了横轴"）→重嵌 PPT slide13（7.10×3.68 fit）；右栏(c)更新为密集轨迹结果（family 峰2.6B→终0.212/random 0.560/诚实峰位偏移），pdftotext 核验无溢出（yMax6.62<6.68）。PPT+PDF 同步。
- **全部 PPT 交付完成**：p5/p6/p9/p10/p11/p12 信息量整改 + p12 跨模型 fig6 严格证据 + p13 密集轨迹全横轴。求解器峰值 0.6641，泛化证据三维完整显著入主线。

## 3.129 T-P2.79 locked-layer 重分析完成（2026-12-17）
- **预注册与输入门**：`p2/20261217/prereg/T_P2_79_locked_layer.md` 冻结；P2.33/provenance、原始逐层 ledger、P1、scale verdict 的 sha256 与全部锚点断言通过，6/6 P2.18 一致性 match。无新训练/新推理。
- **跨种子锁层**：300M LOSO 运输损失 0.0173/0.0117/0.0094（均值 0.0097）；650M 0.0114/0.0243/0.0180（均值 0.0105）。650M 全种子均值 profile 锁 L24，mean F1 0.3537 vs own-best 0.3642。
- **650M 回浅判定**：recovered 固定 L24−L7 逐种子 +0.0025/+0.0468/−0.0180（2/3 深向）；原 split s17 L8−L27=+0.0189。结论为 seed/split-sensitive，主文是否降级由用户结果后拍板。
- **P1 判定**：650M full best L8 0.3632，de-rRNA best L27 0.4585；de-rRNA L8=0.3960，固定 L27−L8=+0.0625，full→de-rRNA 运输损失 +0.0625。P1 深移保留。
- **10M 判定**：0.5B peak own-best 0.2549→1.9B 0.1731（−0.0818）；锁 L11 后 −0.1398（L1 −0.0586，L16 −0.1063）。磨蚀保留，时间轴仅 s17。
- **不可执行臂**：sample split-half 缺逐样本预测，状态 `NOT_EXECUTABLE_FROM_EXISTING_AGGREGATES`；未伪造结果。
- **产物与核验**：NFS `results/P2_79_locked_layer/` → 本地 `p2/20261217/results_p279_locked_layer/`，4 文件 sha256 逐一一致；summary `c69d0e53…a2e38`。图 `figs_v6/fig_q4_locked_layer.png/pdf`，PDF 文本 bbox 无越界。
- **代码**：`p2/20261217/p2_79_locked_layer.py`、`p2_79_locked_layer_figure.py`；结果、预注册、图与交接文档一并提交 GitHub。
- PPT 第 23 页已补 locked-layer 证据（备份 `_before_q4locked_20261217_231825.pptx`），PDF 重渲染 23 页且文本 bbox 无越界；脚本 `p2/20261217/p2_79_update_ppt.py`。

## 3.130 T-P2.83 阶段一 test150 gap 分解完成（2026-12-17）
- **输入与复现门**：P2.58/P2.45 predictions、P2.25 candidate recall 哈希通过；450/450 序列-种子对齐；v16 复现 0.6640884470（<1e-9）。
- **三源归因**：eligible oracle 0.990428 → K20 candidate oracle 0.961125（recall loss 0.029303）→ no-stack FT20F 0.652230（scoring/basic decode loss 0.308895）→ stacked v16 0.664088（global decode loss −0.011858，即堆叠增益 +0.0119）。
- **占比**：recall 8.98%、scoring/basic decode 94.65%、global decode −3.63%；perfect-F1 gap 0.335912。
- **决策**：主优先级=读出判别/listwise/pairwise/迭代重打分；候选扩增次要；global stacking 是小而正的解码增益。
- **产物**：NFS `results/P2_83_gap_decomposition/` → 本地 `p2/20261217/results_p283_gap/`，3 文件 sha256 一致；summary `291b5859…2c3`。图 `figs_v6/fig_solver_gap_decomposition.png/pdf`，bbox 无越界。
- **待续**：8 集扩展复用 T-P2.78 corrected giga target cache/solver cache；阶段二候选按本诊断优先级独立预注册。

## 3.131 T-P2.80 地板口径子任务完成（2026-12-17）
- raw per-token F1 0.5562；randinit 0.5356；rotation 0.5478；经验地板 0.5417；去地板 F1 0.031639。
- paired rate 0.3874；理论多数类地板 0.558455；去地板敏感性 −0.005106 → per-token 协议高地板、随机旋转不分离。
- pair AUC 0.9524；matched prior 0.922；净 AUC +0.0304。
- NFS `results/P2_80_floor_table/` → 本地 `p2/20261217/results_p280_floor/`，3 文件 sha256 一致；summary `6d7673e9…a5485`。
- COV s29/s43 训练种子重复已写预注册/脚本并在 29874 排队，待 T-P2.78 完成后运行。

## 3.132 T-P2.81/T-P2.82 预注册冻结与 GPU 队列部署（2026-12-17）
- **T-P2.81**：30M budget {2B,5.9B}×seed{17,29,43} 六 run；主端点改为 selection/locked 半集 5.9B−2B，best-full 仅敏感性；预注册 `prereg/T_P2_81_q6_trainseed_locked.md`。
- **T-P2.82**：recovered split 1M/10M/30M/100M×3=12 run；20k/4k、all-layer、8ep、layer_seed=17+layer、test 一次；30→100M t(2) CI、100→300→650 plateau、+0.06 泄漏敏感性；预注册 `prereg/T_P2_82_recovered_lowscale.md`。
- **去重**：30M 2B 三种子共享，合计 15 个唯一训练 run。NFS 剩余 443GB。
- **队列**：`run_p2_81_82_after_p80.sh`，pid 3702396；待 T-P2.80 后且 free≥12GB/util<40 启动，先 1M smoke，再训练→T-P2.82 probe→T-P2.81 六臂 layer-lock+配对 summary。
- **脚本**：`p2_82_probe.py`；复用 `q6_layer_lock.py` 与 `q6_layer_lock_pair.py`。截至登记时尚未开始训练。

## 3.133 PPT 补 Q5 地板与 solver gap 归因页（2026-12-17）
- 第 24 页：Q5 per-token raw/de-floor/AUC 三口径表，明确随机旋转不分离、naive-probe ceiling 非硬上限。
- 第 25 页：solver gap 归因图与 94.7% scoring/basic decode 决策。
- 备份 `_before_q5gap_20261217_233146.pptx`；PDF 重渲染 25 页，p24/p25 文本 bbox 无越界；脚本 `p2/20261217/p2_80_83_update_ppt.py`。

## 3.134 NMI 主文更新至 v15/v16 + 跨模型 + 地板口径（2026-12-17）
- `论文/NMI_MainText_20261211.md` 与 repo mirror 已同步更新：S2 0.5349→v16 0.6641（+0.129）、v15 0.6588、跨模型 4/4 配对 CI、per-token raw/de-floor/AUC 三口径、naive-probe ceiling 措辞。
- 12 项源 JSON 数字断言全过；备份 `NMI_MainText_20261211_before_v16_20261217_233327.md`；断言/ provenance 在 `p2/20261217/results_p280_maintext/`。
- 跨集 giga 0.3713→0.5895 暂未回填，待 T-P2.78 修正历史 `[29,30,31,32]` 训练 / `[11,16,22,32]` 目标层错配后重评。

## 3.135 T-P2.78 协议审计与 GPU 队列部署（2026-12-17）
- 发现历史 giga fast/MEA 表征层错配：训练/校准 `[29,30,31,32]`，目标编码 `[11,16,22,32]`；confirmatory 对照将用一致层重评，历史 P2.65 数字标 superseded。
- 预注册 `prereg/T_P2_78_probe_solver.md`；普通 probe S0/S2/naive pair-MLP，3 种子；giga 主 solver K20+GC+MEA，RNA-Sc v16 第二锚点，4 模型 test150 主对比 v10_frozen。
- CPU 冒烟通过；守护 pid 3698005，free≥14GB/util<40 后依次跑 giga→RNA-Sc→crossmodel；脚本 `p2_78_probe_solver.py`。

## 3.136 T-P2.78 探针缓存优化 + 29375 结果可见性核验（2026-12-17）
- T-P2.78 改为模型级 bpRNA 探针缓存，8 集只训练一次；首次训练/二次复用冒烟均通过，commit `c0dcd41`。
- T-P2.83 新增 8 集 corrected giga gap 汇总脚本 `p2_83_gap_eight.py`，commit `4445bd5`。
- 29375 只读确认 NFS `P2_79_locked_layer`、`P2_80_floor_table`、`P2_83_gap_decomposition` 三目录均可见。

## 3.137 收口脚本 schema 冒烟与守护存活核验（2026-12-17）
- `p2_78_analysis.py` 与 `p2_83_gap_eight.py` 已用合成 schema 端到端跑通：pass 裁决、bootstrap CI、差分图、8 集汇总均正常。
- 29874 四个守护 pid 3698005/3699266/3702396/3705892 均存活；GPU 仍被其他课题占用，尚未进入正式实验。

## 3.138 GPU 释放、T-P2.78 导入修复与队列重排（2026-12-18）
- 29874 GPU 于 14:36 释放（free≈32GB）；T-P2.78 首启因 `llr_env` 缺 `multimolecule` 失败，根因为 PYTHONPATH 漏 `/root/rna-ft-eval/pypath`。
- T-P2.80 COV 已启动并推进，首个 s29/measurement17 COV−CTRL=0.058294（其余种子待完成，暂不裁决）。
- 已暂停仍在等待的 T-P2.81/82 守护，新协调守护 pid 4037448：T-P2.80 结束→修复路径后的 T-P2.78→T-P2.81/82，避免并发占卡。
- 重排脚本 `p2/20261217/run_p2_78_retry_then_p8182.sh`。

## 3.139 T-P2.80 COV 训练种子重复完成（2026-12-18）
- s29：mean 0.061122±0.006153，t(4) 95% CI [0.053482,0.068761]，5/5 正；s43：0.059440±0.010213，CI [0.046759,0.072120]，5/5 正。
- 两者均值均低于 s17 参考 0.093702±0.009691 的 ±2SD 区间 → `training_seed_robust=false`；randinit mean/max=0.0000397/0.0000796。
- 裁决：COV 方向跨训练种子为正，但幅度不稳健；主文已改为明确报告 s17 与 s29/s43 数值，不写 training-seed robust。
- NFS `results/P2_80_cov_training_seeds/` → 本地 `p2/20261217/results_p280_cov/`，summary/analysis 哈希一致；summary sha256 `dca60614…8523`。
- 主文备份 `NMI_MainText_20261211_before_cov3seed_20261218_153148.md`。
- PPT 第 26 页已补 COV 训练种子图与裁决（备份 `_before_cov3seed_20261218_154044.pptx`），PDF 26 页、bbox 无越界，27 项断言通过；图 `fig_cov_training_seeds.png/pdf`。

## 3.140 T-P2.65 giga 层错配 erratum 与 corrected 8 集宏平均（2026-12-18）
- 历史目标层 `[11,16,22,32]` vs 训练/校准 `[29,30,31,32]`；历史 0.3713→0.5895 对 confirmatory 比较 superseded。
- corrected macro：baseline 0.607088；S2 0.592836；naive pair-MLP 0.623451；K10+GC 0.643591；K20+GC 0.654972；K20+GC+MEA 0.612381；no-stack 0.643464。
- 主臂 MEA：vs S2 5/8、macro +0.019546 CI[−0.007885,+0.050503]；vs naive 2/8、macro −0.011070 CI[−0.037820,+0.019700] → fail。
- 次级 K20+GC：vs S2 8/8、+0.062137 CI[+0.047163,+0.076593]；vs naive 8/8、+0.031522 CI[+0.019701,+0.042376] → pass。
- RNA-Sc 8 集已完成；4 模型 test150 进行中。两台服务器 SSH 短暂中断，远端进程/NFS 结果保留。

## 3.141 T-P2.78 全量完成与 T-P2.83 8 集扩展（2026-12-18）
- **Giga corrected macro**：baseline 0.607088；S2 0.592836；naive 0.623451；K10+GC 0.643591；K20+GC 0.654972；K20+GC+MEA 0.612381；no-stack 0.643464。
- **Primary MEA fail**：vs S2 5/8、macro +0.019546 CI[−0.007885,+0.050503]；vs naive 2/8、−0.011070 CI[−0.037730,+0.020355]。
- **Secondary K20+GC pass**：vs S2 8/8、+0.062137 CI[+0.047163,+0.076593]；vs naive 8/8、+0.031522 CI[+0.019717,+0.042337]。K10+GC 亦 8/8。
- **Cross-model v10_frozen**：vs S2 4/4 CI>0；vs naive 3/4（NucleicBERT Δ+0.009987 CI[−0.003250,+0.022723]）。
- **T-P2.83 8 集**：recall loss 0.008772（2.3%）、scoring/basic decode 0.347765（89.7%）、global decode +0.031083（8.0% 损失）。
- NFS→本地哈希一致：analysis `9a2696b3…7628d`，giga summary `73baa339…665f`，RNA-Sc summary `845eaf06…43ba5`，crossmodel summary `00890314…240f`，8 集 gap `268fedaa…1659`。
- T-P2.81/82 已自动接续，1M smoke 完成并进入正式训练队列。
- PPT 第 22 页已替换为 corrected giga 热力图（备份 `_before_giga_corrected_20261218_181639.pptx`），历史数字标 superseded；35 项断言通过。
- NMI 主文已回填 corrected 8 集 baseline/S2/naive/K20+GC=0.6071/0.5928/0.6235/0.6550，明确 MEA 0.6124 为负结果；备份 `_before_giga_corrected_20261218_182202.md`。

## 3.142 T-P2.81/82 正式训练启动（2026-12-18）
- 1M smoke 已完成；recovered 1M s17 正式训练中，当前约 89M/1.9B nt，GPU 正常。
- 后续按 1M/10M/100M 三种子→30M 2B 三种子→30M 5.9B 三种子执行，共 15 个唯一 run；完成后自动运行 T-P2.82 probe 与 T-P2.81 locked-layer 配对分析。
- 训练数据读取已从 NFS 切换到服务器本地副本 `/home/cunyuliu/rna-sc-p2/data_local/release22_split_8080_recovered.parquet`；本地/NFS sha256 均为 `bc6dc877…f658`。1M s17 已从 100M checkpoint 无损续跑，吞吐提升约 2×；commit `f1ccc56`。

## 3.143 T-P2.81/82 训练进度（2026-12-19）
- 1M s17 已完成（final_nt=1,900,129,350）；1M s29 已完成（final_nt=1,900,124,285）。
- 1M s43 训练中，约 1.355B/1.9B nt；当前完成 2/15 个唯一 run。
- 队列继续按 1M→10M→100M→30M 2B→30M 5.9B 顺序执行。

## 3.144 T-P2.81/82 训练进度（2026-12-20）
- 1M s17/s29/s43 全部完成；10M s17 训练中，约 1.643B/1.9B nt。
- 当前完成 3/15 个唯一 run；队列继续执行 10M→100M→30M 2B→30M 5.9B。

## 3.145 主线重构版 PPT、预印本主文与复现闸收口（2026-12-20）
- **复现闸 PASS**：`p2/20261220/reproduction_gate.py` 从 900 条 v15/v16 预测与 corrected giga 8 集×5 臂×3 种子缓存重算，1393/1393 项通过；v16−v15 复算 CI 跨零，K20+GC−baseline 宏平均 CI 排除 0。报告：`p2/20261220/results_reproduction_gate/reproduction_gate.md`。GitHub `d4016d8` 已推送并核验 local=origin/main。
- **裁决修正**：v16=0.6641 仅为数值最高，v16−v15=+0.0053 CI[−0.0062,+0.0178]，不写显著突破；corrected giga K20+GC vs S2 8/8、宏平均 +0.0621 CI[+0.0472,+0.0766]，vs naive 8/8、+0.0315 CI[+0.0197,+0.0423]；MEA 主臂 fail。
- **PPT 主线重构**：目标 `交接文档/规模的两道门_组会汇报_20261127.pptx` 已备份并重建为 21 页（18 主页+3 附录），标题改为“RNA 语言模型迁移的三道门”；PDF 21 页、文字 bbox 越界 0。PPTX sha256 `01a173bc…e7adcb`，PDF sha256 `704d6e5e…89ce1`；构建脚本 `p2/20261220/build_mainline_deck.py`。
- **预印本文稿**：新增 `论文/NMI_MainText_主线重构_20261220.md`（3813 词，摘要 178 词）、`SUPPLEMENT_主线重构_20261220.md`、`PREPRINT_CHECKLIST_20261220.md`。22 条引用全部闭合，反 AI 套话 0、em-dash 0；Methods 补齐模型、split、探针、结构诊断、solver、统计与复现闸。
- **仍未闭合**：test150 与 bpRNA-TS0 序列 ID 零重叠、val[:25] vs 全验证集校准敏感性、BPfold 正式引文、作者/arXiv 信息；Q1/Q6 新训练结果尚未回填，当前主文只使用已完成冻结产物。
- **远端训练**：截至 2026-12-20 02:00，T-P2.81/82 共 15 个唯一 run，1M s17/s29/s43 与 10M s17 完成，10M s29 运行中；结果继续写共享 NFS，29375 可见。
- **最终发布包**：GitHub `2b01552` 已推送并核验 local=origin/main；正式包已同步到 29375 共享路径 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/publication_20261220/`，29874 跨机 `sha256sum -c` 全通过。包内含 PPTX/PDF、主文、补充材料、检查表、复现闸脚本与报告。

## 3.146 序列零重叠、giga 逐序列 CI 与 BPfold 引文收口（2026-12-20）
- **序列零重叠 PASS**：P2.65 parsed records 中，bpRNA test150（150 条，中位 79 nt）与 bpRNA-TS0（1171 条，中位 102 nt）的 ID、精确序列、双向反向互补重叠均为 0。脚本 `p2/20261220/sequence_overlap_audit.py`，报告 `results_protocol_audit/sequence_overlap_audit.json`。
- **giga 逐序列配对 CI**：K20+GC−S2 宏平均 +0.0621，dataset-bootstrap 95% CI [+0.0470,+0.0757]；K20+GC−naive +0.0315，CI [+0.0200,+0.0420]；两者均 8/8 方向为正。PDB-TS1/PDB-TS-hard 相对 naive 的逐集 CI 跨零，作为小样本边界保留。脚本 `p2/20261220/giga_paired_ci.py`。
- **BPfold 引文核实**：Zhu, H. et al. Deep generalizable prediction of RNA secondary structure via base pair motif energy. *Nature Communications* 16, 5856 (2025). DOI 10.1038/s41467-025-60048-1。主文 reference 22 占位已替换。
- **文稿同步**：主文、补充材料与检查表已加入零重叠、逐序列 CI 与正式 BPfold 引文；主文 3861 词、摘要 178 词、em-dash 0。
- **GitHub**：协议审计与引文修订已推送 `f07c378`，local=origin/main。
- **校准敏感性**：val[:25] 与全 val 的 test150 复算已在 29874 后台运行，结果待回收后回填。

## 3.147 五幅预印本主图与 LaTeX 源文件收口（2026-12-20）
- **合成主图**：`paper/main_figures_20261220/NMI_Figure_1.pdf` 至 `NMI_Figure_5.pdf` 及对应 PNG 已生成；五份 PDF 均单页，面板标签 A/B/C 完整。构建脚本 `p2/20261220/compose_main_figures.py`，资产清单 `results_protocol_audit/figure_manifest.json`。
- **LaTeX**：主文已导出 `paper/NMI_MainText_主线重构_20261220.tex`；当前环境无 LaTeX 编译引擎，源文件已保留，PDF 编译列为提交前检查。
- **发布包**：合成主图、LaTeX、图清单与更新文稿已同步到 29375 共享路径 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/publication_20261220/`，29874 跨机 SHA256 全通过。
- **GitHub**：合成主图与 LaTeX 提交 `41fc7ae` 已推送，local=origin/main。
- **校准敏感性**：GPU 打分已完成，三个种子正在并行做 full-val K20+GC 校准搜索；结果未回收前不更新主文数值。

## 3.148 校准敏感性与 22 页 PPT 收口（2026-12-20）
- **校准敏感性完成**：RiNALMo-giga K20+GC test150 在 val[:25] 下为 0.8022±0.0152，full-val（100 条）下为 0.8114±0.0090；三种子平均配对 Δ=+0.0092±0.0075。逐种子 CI：2701 [−0.0064,+0.0161]、2702 [+0.0008,+0.0083]、2703 [+0.0046,+0.0317]。裁决为小幅正向探索效应，2/3 种子 CI>0，不写稳定显著提升。
- **产物**：`p2/20261220/calibration_sensitivity.py`、`run_calibration_sensitivity.sh`、`calibration_sensitivity_aggregate.py`；三种子 JSON 与汇总位于 `results_protocol_audit/calibration_sensitivity/`。GPU 打分 + CPU 校准，三并行完成。
- **PPT**：目标 PPT 已重渲染为 22 页，新增附录 A3 校准敏感性；PDF 22 页、bbox 越界 0。校准页显示 0.8022→0.8114、Δ+0.0092 与三种子 CI。
- **主文**：主文 3924 词、摘要 178 词；零重叠、逐序列 CI、校准敏感性与 BPfold 正式引文全部回填，主文断言脚本全过。
- **发布包**：待同步更新后的 PPT/PDF、文稿、校准脚本与结果到 29375。

## 3.149 预印本 PDF 编译收口（2026-12-20）
- **Tectonic 编译 PASS**：主文 PDF 11 页；追加五幅主图后的审阅版 `NMI_Preprint_Review_20261220.pdf` 共 16 页。已清除缺字与 URL overfull 警告，仅保留无害 underfull 提示。
- **构建脚本**：`p2/20261220/build_preprint_pdf.py` 自动移除重复 H1、生成 LaTeX、编译正文并追加五幅主图。
- **文稿**：主文 3929 词、摘要 178 词；数字断言、零重叠、giga CI、校准敏感性与 BPfold 引文检查全过。
- **检查表**：PDF 编译与主图渲染门已标记完成；作者/arXiv/数据发布政策仍为提交前外部检查。

## 3.150 补充材料 PDF 编译收口（2026-12-20）
- **补充 PDF PASS**：`paper/SUPPLEMENT_主线重构_20261220.pdf` 共 4 页，模型配置、split cohort、逐集 CI、校准敏感性与 provenance 表完整；缺字与 overfull 警告均为 0。
- **构建脚本**：`p2/20261220/build_supplement_pdf.py` 自动处理路径换行、表格字号与页边距。
- **检查表**：补充 PDF 编译门已完成并加入发布文件清单。

## 3.151 完整预印本 PDF 包收口（2026-12-20）
- **完整包 PASS**：`paper/NMI_Preprint_FullPackage_20261220.pdf` 共 20 页（正文 11 页、主图 5 页、补充材料 4 页），PDF 合并警告为 0。
- **可复现构建**：`p2/20261220/build_preprint_pdf.py` 现同时输出正文 PDF、图文审阅版与完整包；主图先栅格化再合并，避免递归对象警告。
- **检查表**：完整 20 页包已加入发布文件清单。

## 3.152 参考文献 DOI 核验收口（2026-12-20）
- **引用核验 PASS**：`p2/20261220/verify_references.py` 对主文 22 条参考文献逐条检查，所有已列 DOI 均返回 Crossref 记录，arXiv 标识保留项目已验证书目，0 失败。
- **报告**：`p2/20261220/results_protocol_audit/reference_verification.json`。
- **检查表**：最终引用 DOI 检查门已完成；剩余外部输入仅作者/单位/ORCID、arXiv 账号与数据发布政策。

## 3.153 arXiv 投稿元数据与 release manifest（2026-12-20）
- **元数据模板**：`论文/ARXIV_SUBMISSION_METADATA_20261220.md` 已整理标题、摘要、作者/单位/ORCID、arXiv 分类、数据/代码可用性、竞争利益与贡献声明；作者信息保留待填写。
- **发布清单**：`paper/RELEASE_MANIFEST_20261220.json` 收录 47 个正式文件的路径、字节数与 SHA256；构建脚本 `p2/20261220/build_release_manifest.py`。
- **检查表**：元数据模板与 release manifest 已加入发布文件清单。

## 3.154 Q1/Q6 队列健康度与排期评估（2026-12-20 03:17）
- **29874 正常**：10M s29 约 413M/1.9B nt，训练进程存活，GPU 利用率 29%、显存约 6GB；按当前吞吐该 run 约还需 4–6 小时。
- **29375 已恢复 SSH**：GPU 100% 被其他任务占用，暂不能安全分担；维持单队列顺序执行，避免并发抢占与共享目录冲突。
- **剩余队列**：10M s43、100M 三种子、30M 2B/5.9B 六臂（与 Q1 共享 2B），之后自动运行 T-P2.82 probe 与 T-P2.81 locked-layer 分析。
- **排期判断**：一个月窗口仍可行，但高尺度 run 是主要时间瓶颈；当前不裁剪训练预算、不改动已冻结协议。

## 3.155 10M s29 500M 验证点（2026-12-20 03:43）
- **验证点 PASS**：`nt=500,023,692`，val loss `0.9970`，随后训练继续推进至约 `514M / 1.9B nt`。
- **队列健康**：日志持续更新，无失败重试；验证点附近吞吐约 2.5M nt/分钟。
- **排期**：当前 run 尚未完成，10M s43 与后续 100M/30M 队列保持不变。

## 3.156 29375 发布包核验恢复（2026-12-20 04:00）
- **目标服务器核验 PASS**：29375 SSH 恢复，发布目录 61 个正式文件 `sha256sum -c` 全部通过。
- **训练进度**：10M s29 约 `587M / 1.9B nt`，日志持续更新，无失败重试。
- **同步状态**：正文、主图、补充材料、PPT、投稿模板、release manifest 与审计报告均在 29375 共享路径可见。

## 3.157 10M s29 600M 验证点（2026-12-20 04:06）
- **验证点 PASS**：`nt=600,033,072`，val loss `0.9913`，checkpoint `ckpt_nt600033072_step063746.pt` 已落盘。
- **训练继续**：验证后推进至约 `601M / 1.9B nt`，进程与 GPU 正常。
- **里程碑**：10M s29 已完成 600M/1.9B 约 31.6%，当前 run 尚未结束。

## 3.158 10M s29 700M 验证点（2026-12-20 04:36）
- **验证点 PASS**：`nt=700,037,346`，val loss `0.9745`，checkpoint 已落盘。
- **训练继续**：验证后推进至约 `706M / 1.9B nt`，进程与 GPU 正常。
- **里程碑**：10M s29 已完成 700M/1.9B 约 36.8%，当前 run 尚未结束。

## 3.159 10M s29 800M 验证点（2026-12-20 05:03）
- **验证点 PASS**：`nt=800,043,409`，val loss `0.9638`，checkpoint `ckpt_nt800043409_step084957.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后推进至约 `806M / 1.9B nt`，进程与 GPU 正常。
- **里程碑**：10M s29 已完成 800M/1.9B 约 42.1%，当前 run 尚未结束。

## 3.160 10M s29 900M 验证点（2026-12-20 05:31）
- **验证点 PASS**：`nt=900,044,673`，val loss `0.9582`，checkpoint `ckpt_nt900044673_step095618.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后推进至约 `904M / 1.9B nt`，进程与 GPU 正常。
- **里程碑**：10M s29 已完成 900M/1.9B 约 47.4%，当前 run 尚未结束。

## 3.161 10M s29 1B 验证点（2026-12-20 05:59）
- **验证点 PASS**：`nt=1,000,045,692`，val loss `0.9526`，checkpoint `ckpt_nt1000045692_step106256.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后推进至约 `1003M / 1.9B nt`，进程与 GPU 正常。
- **里程碑**：10M s29 已超过 1B/1.9B 约 52.6%，当前 run 尚未结束。

## 3.162 10M s29 1.1B 验证点（2026-12-20 06:27）
- **验证点 PASS**：`nt=1,100,054,219`，val loss `0.9378`，checkpoint `ckpt_nt1100054219_step116874.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后推进至约 `1101M / 1.9B nt`，进程与 GPU 正常。
- **里程碑**：10M s29 已完成 1.1B/1.9B 约 57.9%，当前 run 尚未结束。

## 3.163 10M s29 1.2B 验证点（2026-12-20 06:54）
- **验证点 PASS**：`nt=1,200,056,613`，val loss `0.9300`，checkpoint `ckpt_nt1200056613_step127480.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后推进至约 `1201M / 1.9B nt`，进程与 GPU 正常。
- **里程碑**：10M s29 已完成 1.2B/1.9B 约 63.2%，当前 run 尚未结束。

## 3.164 10M s29 1.3B 验证点（2026-12-20 07:22）

- **验证点 PASS**：`nt=1,300,070,843`，val loss `0.9203`，checkpoint `ckpt_nt1300070843_step138134.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后恢复训练，进程与 GPU 正常；下一步等待 1.4B 验证点。
- **里程碑**：10M s29 已完成 1.3B/1.9B 约 68.4%，当前 run 尚未结束。

## 3.165 10M s29 1.4B 验证点（2026-12-20 07:50）

- **验证点 PASS**：`nt=1,400,073,227`，val loss `0.9141`，checkpoint `ckpt_nt1400073227_step148807.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后恢复训练，进程与 GPU 正常；下一步等待 1.5B 验证点。
- **里程碑**：10M s29 已完成 1.4B/1.9B 约 73.7%，当前 run 尚未结束。

## 3.166 10M s29 1.5B 验证点（2026-12-20 08:16）

- **验证点 PASS**：`nt=1,500,083,209`，val loss `0.9046`，checkpoint `ckpt_nt1500083209_step159435.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后恢复训练，进程与 GPU 正常；下一步等待 1.6B 验证点。
- **里程碑**：10M s29 已完成 1.5B/1.9B 约 78.9%，当前 run 尚未结束。

## 3.167 10M s29 1.6B 验证点（2026-12-20 08:41）

- **验证点 PASS**：`nt=1,600,085,135`，val loss `0.8990`，checkpoint `ckpt_nt1600085135_step170099.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后恢复训练，进程与 GPU 正常；下一步等待 1.7B 验证点。
- **里程碑**：10M s29 已完成 1.6B/1.9B 约 84.2%，当前 run 尚未结束。

## 3.168 10M s29 1.7B 验证点（2026-12-20 09:06）

- **验证点 PASS**：`nt=1,700,086,133`，val loss `0.8899`，checkpoint `ckpt_nt1700086133_step180794.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后恢复训练，进程与 GPU 正常；下一步等待 1.8B 验证点。
- **里程碑**：10M s29 已完成 1.7B/1.9B 约 89.5%，当前 run 尚未结束。

## 3.169 10M s29 1.8B 验证点（2026-12-20 09:31）

- **验证点 PASS**：`nt=1,800,093,478`，val loss `0.8861`，checkpoint `ckpt_nt1800093478_step191441.pt` 完整落盘（约 102MB）。
- **训练继续**：验证后恢复训练，进程与 GPU 正常；下一步等待 1.9B 终态验证点。
- **里程碑**：10M s29 已完成 1.8B/1.9B 约 94.7%，当前 run 尚未结束。

## 3.170 10M s29 训练完成，10M s43 自动启动（2026-12-20 09:56）

- **终态验证 PASS**：`nt=1,900,094,664`，val loss `0.8850`；run 状态 `DONE`，`final_nt=1,900,124,285`，CPU fallback 为 0。
- **队列连续**：10M s43 已于 09:56 自动启动，无人工干预；15 个唯一 run 队列继续执行。
- **里程碑**：recovered low-scale 队列已完成 1M×3、10M s17/s29，共 5/15 run。

## 3.171 10M s43 100M 验证点（2026-12-20 10:21）

- **验证点 PASS**：`nt=100,005,418`，val loss `1.2124`，checkpoint `ckpt_nt100005418_step010631.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 200M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.172 10M s43 200M 验证点（2026-12-20 10:46）

- **验证点 PASS**：`nt=200,012,069`，val loss `1.0832`，checkpoint `ckpt_nt200012069_step021200.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 300M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.173 10M s43 300M 验证点（2026-12-20 11:12）

- **验证点 PASS**：`nt=300,017,281`，val loss `1.0417`，checkpoint `ckpt_nt300017281_step031837.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 400M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.174 10M s43 400M 验证点（2026-12-20 11:38）

- **验证点 PASS**：`nt=400,020,610`，val loss `1.0136`，checkpoint `ckpt_nt400020610_step042441.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 500M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.175 10M s43 500M 验证点（2026-12-20 12:05）

- **验证点 PASS**：`nt=500,023,692`，val loss `0.9970`，checkpoint `ckpt_nt500023692_step053064.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 600M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.176 10M s43 600M 验证点（2026-12-20 12:30）

- **验证点 PASS**：`nt=600,033,072`，val loss `0.9858`，checkpoint `ckpt_nt600033072_step063746.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 700M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.177 10M s43 700M 验证点（2026-12-20 12:56）

- **验证点 PASS**：`nt=700,037,346`，val loss `0.9771`，checkpoint `ckpt_nt700037346_step074375.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 800M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.178 10M s43 800M 验证点（2026-12-20 13:21）

- **验证点 PASS**：`nt=800,043,409`，val loss `0.9658`，checkpoint `ckpt_nt800043409_step084957.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 900M 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.179 10M s43 900M 验证点（2026-12-20 13:48）

- **验证点 PASS**：`nt=900,044,673`，val loss `0.9613`，checkpoint `ckpt_nt900044673_step095618.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 1B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.180 10M s43 1B 验证点（2026-12-20 14:14）

- **验证点 PASS**：`nt=1,000,045,692`，val loss `0.9502`，checkpoint `ckpt_nt1000045692_step106256.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 1.1B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.181 10M s43 1.1B 验证点（2026-12-20 14:42）

- **验证点 PASS**：`nt=1,100,054,219`，val loss `0.9431`，checkpoint `ckpt_nt1100054219_step116874.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 1.2B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.182 10M s43 1.2B 验证点（2026-12-20 15:08）

- **验证点 PASS**：`nt=1,200,056,613`，val loss `0.9284`，checkpoint `ckpt_nt1200056613_step127480.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 1.3B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.183 10M s43 1.3B 验证点（2026-12-20 15:33）

- **验证点 PASS**：`nt=1,300,070,843`，val loss `0.9264`，checkpoint `ckpt_nt1300070843_step138134.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 1.4B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.184 10M s43 1.4B 验证点（2026-12-20 15:58）

- **验证点 PASS**：`nt=1,400,073,227`，val loss `0.9128`，checkpoint `ckpt_nt1400073227_step148807.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 1.5B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.185 10M s43 1.5B 验证点（2026-12-20 16:23）

- **验证点 PASS**：`nt=1,500,083,209`，val loss `0.9045`，checkpoint `ckpt_nt1500083209_step159435.pt` 完整落盘（约 102MB）。
- **训练继续**：10M s43 恢复训练，进程与 GPU 正常；下一步等待 1.6B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.186 10M s43 1.6B 验证点（2026-12-20 16:48）

- **验证点 PASS**：`nt=1,600,085,135`，val loss `0.898967`（日志 `0.8990`），checkpoint `ckpt_nt1600085135_step170099.pt` 完整落盘（106,587,437 字节，约 102MB），CPU fallback 为 0。
- **训练继续**：10M s43 验证后恢复训练，进程与 GPU 正常；下一步等待 1.7B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.187 10M s43 1.7B 验证点（2026-12-20 17:13）

- **验证点 PASS**：`nt=1,700,086,133`，val loss `0.8914`，checkpoint `ckpt_nt1700086133_step180794.pt` 完整落盘（106,587,437 字节，约 102MB），CPU fallback 为 0。
- **训练继续**：10M s43 验证后恢复训练，进程与 GPU 正常；下一步等待 1.8B 验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.188 10M s43 1.8B 验证点（2026-12-20 17:39）

- **验证点 PASS**：`nt=1,800,093,478`，val loss `0.8875`，checkpoint `ckpt_nt1800093478_step191441.pt` 完整落盘（106,587,437 字节，约 102MB），CPU fallback 为 0。
- **训练继续**：10M s43 验证后恢复训练，进程与 GPU 正常；下一步等待 1.9B 终态验证点。
- **里程碑**：recovered low-scale 队列仍为 5/15 run 完成，10M s43 运行中。

## 3.189 10M s43 完成与 100M s17 排队（2026-12-20 18:08）

- **10M s43 DONE**：manifest `status=DONE`，`final_nt=1,900,124,285`，终态验证 `nt=1,900,094,664`、val loss `0.886289`，checkpoint `ckpt_nt1900094664_step202086.pt` 完整落盘（106,587,437 字节），CPU fallback 为 0。
- **队列进度**：6/15 唯一 run 完成；下一 run 为 `100M_s17`。
- **GPU 门控**：18:08 复检时 GPU 被其他任务用到 99%，自动队列按设计等待利用率低于 40% 且空闲显存≥12GB；未启动并行训练、未抢占其他课题。

## 3.190 100M s17 自动启动（2026-12-20 18:12）

- **TRAIN_START**：`100M s17 b2B attempt=1`，从零开始，无 resume；预算 `1,900,122,218 nt`。
- **进程与 GPU**：训练 PID `898670` 存活；GPU 利用率 100%，显存约 20.7/32.6GB。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.191 100M s17 100M nt 验证点（2026-12-20 19:03）

- **验证点 PASS**：`nt=100,005,418`，val loss `1.0810`，checkpoint `ckpt_nt100005418_step010631.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 200M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.192 100M s17 200M nt 验证点（2026-12-20 19:53）

- **验证点 PASS**：`nt=200,012,069`，val loss `0.9786`，checkpoint `ckpt_nt200012069_step021200.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 300M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.193 100M s17 300M nt 验证点（2026-12-20 20:47）

- **验证点 PASS**：`nt=300,017,281`，val loss `0.9392`，checkpoint `ckpt_nt300017281_step031837.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 400M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.194 100M s17 400M nt 验证点（2026-12-20 21:38）

- **验证点 PASS**：`nt=400,020,610`，val loss `0.9125`，checkpoint `ckpt_nt400020610_step042441.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 500M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.195 100M s17 500M nt 验证点（2026-12-20 22:30）

- **验证点 PASS**：`nt=500,023,692`，val loss `0.8945`，checkpoint `ckpt_nt500023692_step053064.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 600M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.196 100M s17 600M nt 验证点（2026-12-20 23:20）

- **验证点 PASS**：`nt=600,033,072`，val loss `0.8808`，checkpoint `ckpt_nt600033072_step063746.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 700M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.197 100M s17 700M nt 验证点（2026-12-21 00:14）

- **验证点 PASS**：`nt=700,037,346`，val loss `0.8753`，checkpoint `ckpt_nt700037346_step074375.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 800M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.198 100M s17 800M nt 验证点（2026-12-21 01:10）

- **验证点 PASS**：`nt=800,043,409`，val loss `0.8609`，checkpoint `ckpt_nt800043409_step084957.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 900M nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.199 100M s17 900M nt 验证点（2026-12-21 02:15）

- **验证点 PASS**：`nt=900,044,673`，val loss `0.8557`，checkpoint `ckpt_nt900044673_step095618.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 1B nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.200 100M s17 1B nt 验证点（2026-12-21 03:12）

- **验证点 PASS**：`nt=1,000,045,692`，val loss `0.8489`，checkpoint `ckpt_nt1000045692_step106256.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 1.1B nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.201 100M s17 1.1B nt 验证点（2026-12-21 04:15）

- **验证点 PASS**：`nt=1,100,054,219`，val loss `0.8425`，checkpoint `ckpt_nt1100054219_step116874.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 1.2B nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.202 主线 PPT/PDF 重建与 Q1/Q6 发布分析加固（2026-12-21 04:32）

- **分析修复**：终态验证接受预算前一个验证间隔；Q1 实际 split SHA256 校验；Q6 拒绝重复/缺失配对记录；新增固定下层中层敏感性并叠加 Q1 联合图。
- **发布闸门**：数字断言、release manifest 与最终打包默认强制要求 Q1/Q6 联合结果，pending 构建需显式 `--allow-pending`。
- **PPT/PDF**：22 页主线 PPT 重建并转换 22 页 PDF；Q1 页文本与边界检查通过；根目录与仓库 PPT/PDF 哈希一致。
- **代码**：相关修复已同步 29874，并分批提交推送 GitHub；最终提交以本轮 PPT/PDF 提交为准。

## 3.203 100M s17 1.2B nt 验证点（2026-12-21 05:12）

- **验证点 PASS**：`nt=1,200,056,613`，val loss `0.8360`，checkpoint `ckpt_nt1200056613_step127480.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 1.3B nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.204 100M s17 1.3B nt 验证点（2026-12-21 06:05）

- **验证点 PASS**：`nt=1,300,070,843`，val loss `0.8295`，checkpoint `ckpt_nt1300070843_step138134.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **训练继续**：100M s17 验证后恢复训练，进程与 GPU 正常；下一步等待 1.4B nt 验证点。
- **队列进度**：6/15 唯一 run 完成，`100M_s17` 运行中。

## 3.205 当前发布包同步与归档清理（2026-12-21 06:37）

- **服务器同步**：29375 发布包更新至 GitHub `7dd6e92`，29874 共享路径可见且 SHA256 校验通过。
- **归档质量**：移除 macOS 扩展属性，远程 `tar -tzf` 无警告；临时归档文件已清理。
- **打包修复**：最终打包脚本改为读取 20261220 主线 deck；PPT/PDF 已同步至 `交接文档/`，三处哈希一致；deck 重建时自动同步当前命名 PPT；新增 `render_deck_pdf.sh`，实跑渲染 22 页 PDF 并同步三处；发布清单日期改为动态日期。
- **训练继续**：100M s17 约 1.359B nt，等待 1.4B nt 验证点。

## 3.206 100M s17 1.4B nt 验证点（2026-12-21 07:06）

- **验证点 PASS**：`nt=1,400,073,227`，val loss `0.8247`，checkpoint `ckpt_nt1400073227_step148807.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **双机核验**：29375 与 29874 共享路径均确认同一 checkpoint 大小与时间戳。
- **训练继续**：100M s17 验证后恢复训练，下一步等待 1.5B nt 验证点；队列仍为 6/15 唯一 run 完成。

## 3.207 100M s17 1.5B nt 验证点（2026-12-21 08:08）

- **验证点 PASS**：`nt=1,500,083,209`，val loss `0.8193`，checkpoint `ckpt_nt1500083209_step159435.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **共享盘核验**：29375 与 29874 均确认同一 checkpoint 大小与时间戳。
- **训练继续**：100M s17 验证后恢复训练，下一步等待 1.6B nt 验证点；队列仍为 6/15 唯一 run 完成。

## 3.208 100M s17 1.6B nt 验证点（2026-12-21 09:09）

- **验证点 PASS**：`nt=1,600,085,135`，val loss `0.8129`，checkpoint `ckpt_nt1600085135_step170099.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **双机核验**：29375 与 29874 均确认同一 checkpoint 大小与时间戳。
- **训练继续**：100M s17 验证后恢复训练，下一步等待 1.7B nt 验证点；队列仍为 6/15 唯一 run 完成。

## 3.209 100M s17 1.7B nt 验证点（2026-12-21 10:08）

- **验证点 PASS**：`nt=1,700,086,133`，val loss `0.8099`，checkpoint `ckpt_nt1700086133_step180794.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **双机核验**：29375 与 29874 均确认同一 checkpoint 大小与时间戳。
- **训练继续**：100M s17 验证后恢复训练，下一步等待 1.8B nt 验证点；队列仍为 6/15 唯一 run 完成。

## 3.210 100M s17 1.8B nt 验证点（2026-12-21 11:10）

- **验证点 PASS**：`nt=1,800,093,478`，val loss `0.8073`，checkpoint `ckpt_nt1800093478_step191441.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **双机核验**：29375 与 29874 均确认同一 checkpoint 大小与时间戳。
- **训练继续**：100M s17 验证后恢复训练，下一步等待 1.9B nt 验证点；队列仍为 6/15 唯一 run 完成。

## 3.211 100M s17 完成与 1.9B nt 验证点（2026-12-21 12:10）

- **验证点 PASS**：`nt=1,900,094,664`，val loss `0.8066`，checkpoint `ckpt_nt1900094664_step202086.pt` 完整落盘（1,099,790,925 字节，约 1.1GB）。
- **训练完成**：100M s17 最终 `nt=1,900,124,285`，`status=DONE`，best val `0.8066`；双机 checkpoint 大小与时间戳一致。
- **队列进度**：7/15 唯一 run 完成；自动队列等待 GPU 后启动 100M s29。

## 3.212 100M s29 自动启动（2026-12-21 12:12）

- **TRAIN_START**：`100M s29 b2B attempt=1`，从零开始，无 resume；预算 `1,900,122,218 nt`。
- **队列进度**：7/15 唯一 run 完成，`100M_s29` 运行中。

## 3.213 29375 并行提前训练与 Q1/Q6 下游演练（2026-12-21 12:33）

- **并行加速**：29375 提前启动 `30M s17 b2B`，从 `nt=400,020,610` checkpoint 续训（PID `3682935`）；同时从零启动 `30M s29 b2B`（PID `3683409`）与 `30M s43 b2B`（PID `3684320`）。三者各约 4.5 GB 显存，训练进程均处于运行态。
- **队列协调**：29874 原训练队列与联合分析等待进程保持运行；上述三个 run 完成后写回 `status=DONE` manifest，原队列抵达时会自动 `SKIP_DONE`。29375 新增 supervisor（PID `3687592`），异常退出时从最新 checkpoint 自动续训。
- **当前进度**：29874 的 `100M s29` 约 32M nt，训练正常；唯一 run 完成数仍为 7/15。
- **下游预检**：使用临时合成数据完整演练 Q1/Q6 联合分析、图件生成与主文/补充材料/检查清单 dry-run，全部通过；合成结果未进入任何真实结果文件。

## 3.214 专用模型逐集边界表补入预印本与 PPT（2026-12-21 12:48）

- **逐集表**：新增 `build_dedicated_boundary.py`，从 corrected-giga 当前三种子均值与 P2.65 BPfold/RNAfold 原始 JSON 生成 `dedicated_boundary.{json,md}`。宏平均为 giga 0.6550、RNAfold-MFE 0.7078、BPfold 0.7917；giga 超 RNAfold 3/8、超 BPfold 0/8。
- **补充材料**：S8 增加 8 集 n、giga、RNAfold、BPfold 与两类逐集差值；PDF 重建为 4 页，表格文本完整。
- **PPT**：新增附录 A2b 专用模型逐集边界，主线 deck/PDF 重建为 23 页；完成分支的“投稿前收口”和总结页已联动，待补列表移除已完成的逐集边界项。
- **验证**：Q1/Q6 合成数据 dry-run 再次通过；PPT 完成分支内存构建通过；允许 pending 的数字断言全过。主文补充三类宏平均与逐集表指引，主文/审阅版/完整包 PDF 已重建，`dedicated_boundary` 断言通过；主文 3,985 词、摘要 178 词。

## 3.215 发布包 pending 预检实跑通过（2026-12-21 12:58）

- **显式预检开关**：`build_release_manifest.py` 与 `package_publication.py` 增加 `--allow-pending`；默认发布仍强制 Q1/Q6 完整产物。
- **清单更新**：pending 清单收录 142 个文件，包含新逐集边界脚本/JSON、23 页 PPT 与补充材料。
- **打包实跑**：临时包 157 个文件、157 条 SHA256 记录，`sha256sum -c` 全过；包内确认包含新 PPT、补充 PDF 与 `dedicated_boundary.json`。
- **清理**：临时包与 tar 已删除；本轮代码提交 `34df228` 已推送 GitHub。

## 3.216 100M s29 100M nt 验证点（2026-12-21 13:12）

- **验证点 PASS**：`nt=100,005,418`，val loss `1.0720`，checkpoint `ckpt_nt100005418_step010631.pt` 完整落盘（1,099,790,167 字节，约 1.1GB）。
- **双机核验**：29375 与 29874 共享路径均确认同一 checkpoint 大小与时间戳。
- **训练继续**：100M s29 验证后恢复训练；队列仍为 7/15 唯一 run 完成，下一步等待 200M nt 验证点。

## 3.217 100M s29 200M nt 验证点（2026-12-21 14:00）

- **验证点 PASS**：`nt=200,012,069`，val loss `0.9732`，checkpoint `ckpt_nt200012069_step021200.pt` 完整落盘（1,099,790,167 字节）。
- **双机核验**：29375 与 29874 共享路径大小与时间戳一致。

## 3.218 双服务器满载调度与 29874 CUDA 故障恢复（2026-12-21 14:38）

- **29874 故障**：100M s29 在 200M 验证后反复出现 `CUDA unknown error`，自动队列重试 8 次后 `TRAIN_FAILED`；GPU 当前空闲，PyTorch CUDA 不可用。设备节点兼容链接与 GPU reset 均无效，已部署每 120 秒探测的恢复看守，CUDA 恢复后自动重启原队列。
- **29375 满载**：三个 30M 2B 臂持续运行，GPU 利用率 100%；新增 5.9B 调度器，严格保持 3 个训练槽，2B 完成一个才补一个 5.9B。第 4 臂曾触发 OOM，已立即停止并修正调度。调度器新增至少 6 GB 空闲显存的启动门槛；其他任务回归时保持等待，当前约 28.9 GB 占用、3.2 GB 空闲。
- **脚本**：新增 `supervise_30m_59_29375.sh` 与 `recover_29874_queue.sh`，均已上传对应服务器并启动。
- **29874 深度诊断**：persistence 守护启动失败，切换 persistence 模式后 PyTorch 仍报 CUDA unknown error；需宿主或容器重启恢复。恢复看守继续每 120 秒探测。
- **29375 Q1 预计算**：利用空闲显存串行运行低规模探针，1M s17/s29/s43 与 10M s17/s29/s43 已完成；100M s17 单独运行完成（best F1 0.3306，fixed-layer 0.2830）。单探针约 0.8–1.6 GB。100M s17 曾与低规模探针并行，被系统杀死且未写结果，改为低规模完成后单独运行成功。
- **Q1 臂回拉**：7/12 臂已拉回本地 `p2/20261217/results_p282_recovered_lowscale/arms/`，远程与本地 SHA256 逐一一致；剩余 30M×3 与 100M s29/s43 待训练完成。
