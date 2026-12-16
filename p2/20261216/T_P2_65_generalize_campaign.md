# T-P2.65 求解器跨数据集泛化战役（实验卡 + 执行顺序）_20261216

## 0. 任务来源（用户五条）
1. 多数据集泛化：ArchiveII / Rfam / ts0 / testsetB / PDB TS1/TS2/TS3/TS-hard 全测。**用户澄清：最佳求解器应在 RiNALMo-giga 表征上迭代（giga test150 0.8049 最强），giga 是头部 backbone；RNA-Sc 作对照。**
2. 找专用 RNA 二级结构预测 baseline 对照，看求解器能否超过专用模型。
3. 继续提高求解器在所有数据集上的分数（giga 基础上迭代 v16/focal + G5）。
4. 最终表格：不同模型 × 不同数据集，用我们求解器的最高分（giga 为 headline）。
5. PPT p20 读出深度为何受种子影响这么大、是否合理（**已用证据回答并补入 PPT，见 §6**）。

## 1. 现状盘点（已核实，2026-12-16）
- **GPU**：29874 GPU0 被 3 个 rna-ft-eval `finetune_regseq`（ERNIE-RNA / RiNALMo-650M-full / RNA-FM）占满（~25GB/32GB，100%）。**约束：不协调泳道，等卡空闲有显存再跑（wait_gpu 机会调度 + OOM 重试）**。
- **专用 baseline 可用**：venv-core 已装 **ViennaRNA 2.7.2**（RNAfold 热力学 MFE，CPU，冒烟通过）。无 LinearFold/SPOT-RNA/UFold/MXfold2 二进制；学习类 baseline 需权重+环境，离线不可得则诚实标注，主对照用自跑 RNAfold（同 records apples-to-apples）。
- **数据源齐全**（`/root/rna_jepa_data/ss_data/jsonl/`，均含 0-indexed pairs + n_crossing=0）：
  | 数据集 | 文件 | 原始 n | 长度 min/med/max | cohort |
  |---|---|---|---|---|
  | bpRNA-ts0 | bprna_ts0.jsonl | 1288 | 22/108/499 | **同域扩大 held-out**（与 test150 同语料 bpRNA TS0，非独立跨域） |
  | ArchiveII | archiveii.jsonl | 3966→≤256 约2466 | 28/120/1800 | 独立跨域 |
  | testsetB | testsetb.jsonl | 428 | 27/109/244 | 独立（e2efold/RNAStralign split，论文前需复核官方 split） |
  | Rfam-temporal | rfam_temporal.jsonl | 436 | 26/78/210 | 独立跨域（时间分裂，主 Rfam 代表） |
  | Rfam-fam | rfam_fam.jsonl | 10790 | 26/85/951 | 独立跨域（大，可选/子集） |
  | PDB-TS1 | ref_pdb_ts1.jsonl | 63 | 33/70/189 | 独立实验结构 |
  | PDB-TS2 | ref_pdb_ts2.jsonl | 39 | 33/42/155 | 独立实验结构 |
  | PDB-TS3 | ref_pdb_ts3.jsonl | 19 | 38/69/167 | 独立实验结构 |
  | PDB-TS-hard | ref_pdb_ts_hard.jsonl | 28 | 34/50/189 | 独立实验结构（难） |
  - 注：`ncrna_rfamnovel_*` 只有家族标签无结构，**不适用**二级结构评测，排除。
- **求解器头持久化**：RNA-Sc-650M 头已存（`P2_43_top_finetune/`：jointmlp_PW_seed{2701,2702,2703}.pt + finetune_FT_seed*.pt）+ P50/P58 校准 params/w_base。**外部模型（RiNALMo micro/mega/giga、NucleicBERT）P2.42 只存 hidden_cache+summary，未存头权重** → 需按 P2.42 协议重训+持久化头再零样本搬运。RiNALMo HF 快照就位；NucleicBERT 走 rna-ft-eval loader。
- **峰值**：bpRNA test150 v16/focal γ2 K20+GC堆叠 **0.6641±0.0027**；v15 0.6588±0.0067。well-motivated 杠杆在 bpRNA 已穷尽（P2.41–64）。
- **活跃 git 仓库**：本地 `backup_mirror/code_git_p228_sync`（HEAD c7dee90，origin git@github.com:Cunyu-Liu/RNA-scaling.git，p2/20261211/ 映射）。远端脚本部署 `/home/cunyuliu/rna-sc-p2/`。共享 NFS `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/` 两服务器可见（结果同步自动满足）。

## 2. 核心协议（继承 P2.28/P2.42，不可放宽）
- **records 约定**：ids=encode(seq)（ACGU，T→U，≤MAXNT=256），8≤len≤256；pairs 0-indexed 嵌套、滤 ≤len(ids)；0-crossing 自检。所有数据集统一此约定（与训练域一致）。
- **零样本** = 目标集上**不重训、不重校准**。头/老师/校准 params/w_base 全部来自 bpRNA train900/val100。
- **freeze-before-test**：每个目标集每臂每种子只评一次；3 种子 {2701,2702,2703}；配对 bootstrap CI（2000 draws）；独立校验器重算；编码器权重 sha256 校验。
- **指标**：逐序列 pair-F1/P/R（prf），macro 平均。主指标 pair-F1。
- **cohort 分离**：ts0 标"同域扩大"，不与独立跨域混算泛化均值；testsetB 带 split 复核 caveat。
- **诚实纪律**：阴性诚实登记；不夸大（零样本可能低于 RNAfold，如实报）；预注册判据；校验 0 失败。

## 3. 实验卡
### G1（CPU，现在可跑）统一解析
- 脚本 `p2_65_parse_datasets.py`：把 9 个 jsonl（ts0/archiveii/testsetb/rfam_temporal/rfam_fam/pdb_ts1/2/3/hard）解析为 bpRNA 一致 records.json + summary（计数/长度/对数/0-crossing 自检/ dropped-char 诊断）。
- 产物 `results/P2_65_generalize/<ds>/records.json`+`summary.json`。复用 ArchiveII/testsetB 已有解析交叉核对计数。
- 闸：每数据集 crossing_self_check=0；dropped_char≈0（否则索引重映射并登记）。

### G2（CPU，现在可跑）专用 baseline RNAfold
- 脚本 `p2_65_rnafold_baseline.py`：ViennaRNA `RNA.fold`（MFE）在**同一 records**（同 ids≤256、同嵌套 GT）上预测，dotbracket→0-indexed pairs→pair-F1 macro + bootstrap CI。另跑 MEA/centroid 变体（`RNA.pfl_fold`/centroid）作热力学第二臂。
- 产物 `results/P2_65_generalize/rnafold/<ds>.json`。这是"专用二级结构预测模型"对照（热力学 SOTA 类，无训练）。
- 公平性：RNAfold 用全序列热力学、不受候选池限制；我方求解器受 bpRNA 训练域+候选池限制。in-domain（test150/ts0）我方有训练优势；独立跨域是真正泛化考验。**如实报谁高谁低**。

### G3（GPU，wait_gpu）RNA-Sc-650M 零样本全数据集
- 脚本 `p2_65_zeroshot_rnasc.py`：复用 P43 头（PW 老师 K10/K20 池 + FT top4[24-27]）+ P50/P58 校准，v15（FT+GC堆叠）与 v16/focal（K20+堆叠）两臂，零样本到 9 数据集，3 种子，配对 CI vs 冻结 baseline。
- 产物 `results/P2_65_generalize/rnasc/<ds>.json`。

### G4（GPU，wait_gpu）外部模型零样本全数据集
- 脚本 `p2_65_zeroshot_external.py`：每模型按 P2.42 协议在 bpRNA 训老师+FT头并**持久化**（torch.save），校准 params/w_base val 选定冻结；零样本 v15 到 9 数据集，3 种子。RiNALMo micro/mega/giga + NucleicBERT。
- 产物 `results/P2_65_generalize/external/<model>/<ds>.json` + 头 ckpt。
- 注：Rfam 主代表用 rfam_temporal(436)；rfam_fam(10790) 可选子集，避免 giga 前向过重。

### G5（GPU，wait_gpu）有界原理性提升（预注册）
- 围绕已发现机制（互补/堆叠先验是跨模型跨数据集可迁移的因果杠杆）做**少量**预注册增强尝试（如 MEA 读出 vs MFE-DP、堆叠权重温度），看是否跨数据集一致提升。
- **不 grind 投机杠杆**；bpRNA well-motivated 杠杆已穷尽，进一步需范式变更。阴性诚实登记，峰值保持。预注册判据（+0.01 实用边际 + 配对 CI 下界>0 + 3/3 种子）先冻结后测。

### G6（CPU）模型×数据集最高分表 + 图
- 脚本 `p2_65_table.py`：汇总 G2/G3/G4，行=模型（RNA-Sc-650M / RiNALMo-micro/mega/giga / NucleicBERT / RNAfold-MFE / RNAfold-MEA），列=9 数据集，cell=最佳 pair-F1（mean±SD over 3 seeds，标最佳变体）。
- 图：热力图/分组条形（模型×数据集），cohort 分色（同域 vs 独立）。产物 `论文/SOLVER_GENERALIZATION_TABLE_20261216.md` + figs_v6/fig_generalization_matrix.{png,pdf}。

### G7 呈现 + 同步
- PPT 新增泛化页（多数据集 + baseline 对照 + 模型×数据集表）；p20 加一句澄清（best-F1 值稳、argmax 坐标平顶病态）。
- 交接文档 current_progress 新增 §3.129+；镜像 `交接文档/交接文档/`。
- 每任务确认代码推 GitHub（活跃仓库 backup_mirror/code_git_p228_sync）。

## 4. 执行顺序
1. **现在（CPU，GPU 忙）**：G1 解析 → G2 RNAfold baseline。同时写卡（本文件）。
2. **wait_gpu**：G3 RNA-Sc 零样本 → G4 外部模型零样本（机会调度，OOM 重试）。
3. G5 有界提升（预注册）。
4. G6 表+图 → G7 PPT+交接+GitHub。
5. #5 p20 已回答（§6），PPT 澄清随 G7。

## 5. 预算与风险
- 用户未设硬预算。GPU 机会调度（等空闲≥12GB），CPU 小算子 OMP/MKL_NUM_THREADS=1。
- 风险：GPU 长期被占 → G3/G4 排队；外部模型头需重训（GPU 训练量）；学习类 baseline 离线不可得 → 用 RNAfold 主对照 + 诚实标注。
- 不夸大泛化：零样本可能不及 RNAfold（热力学跨域强），如实报；ts0 同域不混算。

## 6b. 已完成结果（G1/G2，2026-12-16，CPU）
**G1 解析计数**（8≤len≤256，0 丢字符，0 交叉）：ts0=1171、archiveii=2466（与 P2.42 逐字一致）、testsetb=428（一致）、rfam_temporal=436、rfam_fam=10420、pdb_ts1/2/3/hard=63/39/19/28。
**G2 RNAfold 专用 baseline（ViennaRNA 2.7.2，同 records，pair-F1 macro）**：
| 数据集 | MFE | MEA | centroid | cohort |
|---|---|---|---|---|
| bprna_ts0 | 0.5172 | 0.5296 | 0.5363 | 同域扩大 |
| testsetb | 0.5430 | 0.5548 | 0.5577 | 独立 |
| archiveii | 0.6796 | 0.6935 | 0.6912 | 独立 |
| rfam_fam | 0.7160 | 0.7317 | 0.7362 | 独立 |
| rfam_temporal | 0.8259 | 0.8478 | 0.8510 | 独立 |
| pdb_ts1 | 0.7244 | 0.7232 | 0.7168 | 独立实验 |
| pdb_ts2 | 0.8505 | 0.8469 | 0.8454 | 独立实验 |
| pdb_ts3 | 0.7738 | 0.7777 | 0.7759 | 独立实验 |
| pdb_ts_hard | 0.7480 | 0.7641 | 0.7463 | 独立实验难 |

**诚实预判（待 G3/G4 证实）**：RNAfold 在 bpRNA-ts0(0.52)/testsetB(0.54) 弱 → 我方求解器（同域~0.65、testsetB 零样本~0.6）有望超；在 ArchiveII(0.68)/Rfam(0.72–0.83)/PDB(0.72–0.85) 强 → 零样本我方未必能超。**"能否超专用模型"答案是数据集依赖的：同域能超，独立跨域热力学很强**。这正是泛化战役要量化诚实呈现的。MEA/centroid 普遍略高于 MFE（+0.01–0.02）。

## 7. 进度日志
- 2026-12-16：G1/G2 完成（CPU）；G3/G4 脚本就绪+编译过+wait_gpu 守护在岗（29874 GPU 被 rna-ft-eval 占，等 free≥12GB&util<40）。p20 已证据回答（§6）。G1/G2 代码+结果推 GitHub p2/20261216/。
- 2026-12-16（续）：**GitHub 22 端口超时 → 改用 ssh.github.com:443 fallback 推送成功**。**PPT p20 已补答案文本框**（左下 L0.5/T5.55/W7.95/H1.75，11pt 雅黑深蓝；备份 _before_p20answer_*；PDF 重渲染 p20 yMax469.5<540 无溢出）。**G6 表脚本就绪+测通**，已补 bpRNA-test150 同域参考列（RNA-Sc v16 0.6641 / RiNALMo-micro 0.7448 / mega 0.7959 / giga 0.8049 / NucleicBERT 0.5271，与 P2.42 Δ 逐字吻合）；零样本列待 G3/G4。G5 MEA 预注册冻结（prereg/P2_65_mea_generalize.md）。
- 2026-12-16（续2）：**用户澄清 giga 为最佳 backbone**。G4 增强：加 v16/focal K20+GC堆叠臂（--focal，复用 p45.train_ft_focal，模型自适应 top4，base_top 重置），守护改 **giga 优先带 --focal**，其余模型 v15。G6 外部臂加 v16。e50a25c/1f9d02d 推送落地（443）。
- 2026-12-16（续3）：**G3 OOM 修复**——根因＝每种子 load_frozen_encoder 重载整 650M 不释放→显存累积。修复＝base_top 重置 top4 替代重载 + del head + empty_cache + expandable_segments；G4 同类修复。守护 pgrep 自匹配修复（bin/python 前缀）+ 内存安全门控 free≥6GB。14:56 修复版启动，越过 seed2702 无 OOM。
- 2026-12-16（续4）：**G3 全部完成（8 数据集，无 OOM）**。RNA-Sc 零样本最佳：test150† 0.6641、TS0‡ 0.4347、ArchiveII 0.6112、testsetB 0.3941、Rfam-temp 0.6983、PDB-TS1/2/3/hard 0.582/0.588/0.496/0.523。**关键：bprna_ts0 与 test150 零序列重叠（0/150）、更长（中位102 vs 79）→ ts0 准独立（cohort‡）**。G6 裁决：RNA-Sc 全 8 独立集不及 RNAfold（ArchiveII Δ-0.068 最近）。giga 迭代是反超路径。test150 验证臂 records 已建。
- 2026-12-16（续5）：**G4-giga 改在 29375 启动**（29874 free1.3GB 满；29375 free10.8GB）。从 29874 拉全 74 p2_*.py 补 29375（修 p2_24 导入）。15:42 giga --focal 启动。G7 PPT 构建脚本就绪。
- 2026-12-16（续6）：**G4 改快速冻结法**——FT 路径 ~6-10h 过慢（校准 CPU O(n³)×98 + giga 反向）；依据 P2.42 giga FT 增益极小（0.8042→0.8049）改冻结 pool-aware 头+GC堆叠（目标冻结 hidden 只编码一次共享，校准 val[:25] 子集）。p2_65_frozen_stack.py。
- 2026-12-16（续7）：**G4fast 3 种子完整完成**。giga frozen_K20_stack 3 种子均值：ArchiveII 0.7016（超 RNAfold 0.6796 +0.022 SD0.065）、testsetB 0.5222（interim 反超不稳健）、Rfam-temp 0.7444、TS0 0.4629、PDB-TS1/2/3/hard 0.566/0.684/0.493/0.517。诚实：仅 ArchiveII 超 RNAfold；小 PDB 集 RNA-Sc v16 略胜 giga frozen，大集 giga 全面更强。G6 全表（10 模型）+裁决完成。
- 2026-12-16（续8）：**G5 MEA 启动**；**G7 PPT 第22页泛化页嵌入**（最终热力图+裁决，p22 yMax371.8 无溢出）PPT/PDF 推送。G6 全表+裁决推送。
- 2026-12-16（续9）：**G5 MEA 完成——混合/部分阳性**。ArchiveII MEA 0.7412 vs MFE 0.7016 Δ+0.040 CI>0 六闸pass（超 RNAfold +0.062）；其余集 MEA 有增有减，平均 Δ+0.003 主端点 fail 诚实登记。G6 表纳入 giga-MEA。
- 2026-12-16（续10）：**用户新目标：继续换思路迭代求解器**，缩小/反超与 RNAfold 跨域差距（部分数据集未超不算达标）**。历史：bpRNA 域内热力学堆叠/MEA 饱和（选择 gap 瓶颈），跨域不同（G5 MEA ArchiveII +0.04）。p2_66 全矩阵诊断+迭代（pool recall K10/20/50 + full_MFE/full_MEA vs pooled_K20，去候选池限制）29375 运行。计划 p2_67 跨 backbone 集成（giga+RNA-Sc 互补）+ 种子集成。
- 2026-12-16（续11）：**接入 BPfold SOTA 对照**。装 heqin-zhu/BPfold（Nature Commun 2025, base pair motif energy；pip BPfold 入 llr_env + releases v0.2 model_predict 6×pth 本地下→scp 29375）。冒烟 OK（CI 0.913/0.892 与官方一致）。**pdb_ts1：BPfold F1=0.7749**（> RNAfold 0.7244 > 我方 giga-MEA 0.5881）——BPfold 确为当前 SOTA。其余 7 集评测后台运行（~4s/seq 争用慢）。p2_66 修 bug（hids_=tgt[nm]）后运行中。计划：BPfold 全结果→G6 表纳入 SOTA 对照；迭代升级为 LM 读出 + BPfold motif energy 先验融合。
- 2026-12-16（续12）：**BPfold PDB 评测**：pdb_ts1 0.7749 / pdb_ts2 0.8173 / pdb_ts3 0.7485 / pdb_ts_hard 0.7007（vs RNAfold 0.724/0.851/0.774/0.748——BPfold 仅 ts1 超 RNAfold，ts2/ts3/hard RNAfold 略高；BPfold 远高于我方 giga）。**p2_70 hybrid 启动（29874）**：LM 读出 + BPfold motif energy（BPM_energy 已验证 (2,L,L)）+ GC堆叠，权重 bpRNA val 校准，消融 LM-only/BPM-only/hybrid。p2_66（29375）编码尾声。BPfold 续跑 testsetb/rfam_temp/ts0/archiveii。后台轮询监视 p2_70/BPfold。
- 2026-12-16（续13）：**BPfold testsetB F1=0.7939**（远 > RNAfold 0.543、我方 0.522！BPfold SOTA 强）；BPfold 续 rfam_temporal/ts0/archiveii。**p2_70 修正版（校准+ BPM 先验；lm arm 复现 G4fast）在 29874 因服务器过载（load25/存储 FUSE 等待）多次启动卡 0 字节；改到 29375 启动成功**（已编码目标，pid 1885866）。G6 已加 BPfold 行+Section D（PDB×4+testsetB 对比）。

## 6. #5 p20 读出深度种子敏感性——证据回答
**结论：合理，且正是 Q6 layer-lock 的动机；跳动的是 argmax 坐标，不是读出性能。**
- 数据（P2.33 逐层 family profile，recovered split，3 训练种子 s17/s29/s43）：
  - **best-F1 的值跨种子极稳**：300M 0.3531±0.0046、650M 0.3642±0.0092（相对 SD ~1–2.5%）。
  - **argmax 层位（rel_depth=best_layer/(L−1)）跳动大**：300M 0.594±0.321（L22/L8/L11）、650M 0.642±0.344（L25/L20/L7）。
- 机制（逐层 F1 定量验证）：深度-F1 曲线**顶部宽平**。650M 均值曲线 top6 层（L24/L25/L13/L19/L8/L16）F1 全在 0.0096 内，rel_depth 从 0.296(L8) 横跨到 0.926(L25)；650M s17 甚至 L8(0.296) 与 L25(0.926) 双峰近并列（差<0.005）。当多层间距 < 种子噪声（~0.005–0.01），**argmax 由噪声决定**→坐标在浅/深层间翻转。这是平顶曲线 argmax 的经典病态，非 bug。
- 诚实 caveat：并非纯噪声——跨种子搬运 argmax 会损失 0.01–0.05 F1（300M 峰较尖，within-0.005 仅 1 层），说明不同训练种子确把家族判别信息放在略不同深度，叠加在宽平顶部上。但**可达最佳 F1 稳定**，"选错层"的代价有界（~0.01–0.05），故 rel_depth 的大 SD 夸大了实际影响。
- 回扣：单一 best-layer 坐标不是稳定模型属性，是协议/种子依赖坐标 → 方法用固定多层平均（avg4）/layer-lock 而非逐 run argmax，正是为此。**大 argmax SD = 真实但良性，反映宽平最优 + 轻度真实种子差异，不是读出质量不稳。**
- 2026-12-16（续14）：**BPfold rfam_temporal F1=0.8693**（已测 6 集 0.70–0.87，均 >> 我方）。**p2_70 修正版 archiveii seed2701：lm_only 0.759（复现 G4fast 0.7596 ✓）、hybrid 0.7454<lm_only（w_bpm=0.1）→ motif energy 先验未提升 archiveii，混合思路 archiveii 阴性**。BPfold 续 ts0/archiveii；p2_70 续其余种子/集。
- 2026-12-16（续15）：**p2_70 混合思路一致阴性**（seed2701 三集 hybrid<lm_only：archiveii 0.7454<0.759、testsetb 0.5428<0.5508、rfam 0.726<0.7328，w_bpm=0.1）→ BPfold motif energy 作决策加性先验无益；停 p2_70。**p2_71 上下文窗口打分启动**（思路④：配对特征扩展 h_{i±1},h_{j±1} 邻域上下文，K20 池在 giga 冻结 cache 训头，bpRNA val 校准，零样本 8 数据集，3 种子；针对已确认的选择 gap 瓶颈）。BPfold 续 bprna_ts0（随后 archiveii）。
- 2026-12-17（续16）：**用户收窄目标：做好求解器头对头（head-to-head）跨数据对比**（头 vs 头，非头 vs 其它模型）。已交付 `论文/SOLVER_HEAD_TO_HEAD_TABLE_20261217.md` + `fig_headtohead.{png,pdf}`：7 头（RNA-Sc baseline/v15/v16；giga baseline/K10/K20/MEA）× 8 数据集 3 种子均值±SD。每集最佳头：giga K20+GC+MEA 4 集（ArchiveII 0.7412/PDB-TS1 0.5881/TS2 0.6862/TS3 0.5438）、giga K20+GC 3 集（testsetB 0.5222/Rfam-temp 0.7444/TS0 0.4629）、RNA-Sc v15 1 集（PDB-TSHard 0.5226）。8 集平均：giga K20+GC+MEA 0.5895≈giga K20+GC 0.5863>giga K10 0.5643>RNA-Sc v16 0.5310>v15 0.5182>baseline 0.4920>giga baseline 0.3713。BPfold bprna_ts0 0.7336（7 集已测，archiveii 推理中）；p2_71 context head 待出。
- 2026-12-17（续17）：**按用户新要求更新 PPT**：①固定 RiNALMo-giga、只比求解器头（slide22 改写：标题「补充·固定 RiNALMo-giga：不同求解器读出跨数据集对比（零样本）」/新图 fig_giga_solver_heads.png/右侧叙事「结构信息在 giga 表征里，需设计求解器读出」，baseline 0.3713→K10 0.5643→K20 0.5863→K20+MEA 0.5895，K20+GC 与 MEA 各占 4 集最佳）；②全 PPT 正文 1.5 倍行距+微软雅黑（83 段正文改 1.5、70 段补雅黑）；③语义配色统一（近似重复色相 #2E7D8A→#42949E、#4878A8→#3775BA、#D1495B→#B64342、#8A642C→#C46210，重生成并回嵌 fig3d/fig9/fig5_q6_p237）；④渲染 22 页无溢出/裁切（p11 yMax538.3<540；p5/p7 重叠为用户既有批注框不动）；⑤giga 求解器表 32 格+最优标记回溯 per_seed JSON 校验 PASS；p22 标题 24pt 统一。产物 `论文/SOLVER_GIGA_HEADS_TABLE_20261217.md`+`fig_giga_solver_heads.{png,pdf}`。
