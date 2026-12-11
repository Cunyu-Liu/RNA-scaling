# P2.36 预注册：求解器 v11 —— 池自洽迭代 × 候选池扩容（2×2 析因）

状态：**已冻结（2026-12-11）**。授权依据：用户 2026-12-11 指令"求解器在这个思路上继续迭代、提高指标、完善对比严谨性、重点实现"（总表 §10.1）。
复用实现：p2_24/25/26/27v2/28/31/32（不另写打分/DP/校准/池生成逻辑）。

## 1. 机制假设（回扣测评发现的规律）

- P2.25：候选生成不是主瓶颈，但 K10 eligible recall=0.8929（10.7% 真配对不在池）；K20 recall=0.944、candidate-set Oracle 0.930→0.964。v7 下扩 K 无增益（决策头未按扩池分布训练）。
- P2.32（pass=TRUE）：pool-aware 训练目标（决策头按推理候选池分布训练）是 v8→v10 增益的因果机制（Δ_obj +0.0541 CI[+0.0396,+0.0699]）。
- P2.29（阴性）：前向 COV 条件重打分不是擦除剩余 oracle gap 的变量。
- v10 残留两处失配：①训练/推理池均由 v7 老师生成，而学生自身打分已强于老师——老师池≠学生部署池；②K10 截断丢失召回余量。
- 假设 H1（自洽）：用 round-1 冻结学生自产 top-K 池重训决策头（训练分布=自身推理分布，自洽迭代）提高 F1。
- 假设 H2（扩容）：pool-aware 目标下 K=20 训练+推理把召回余量兑现为 F1。
- 主题升华：供给×读出两道门之外，"读出端训练分布与推理分布匹配"是可迭代擦除的第三类失配；本实验检验其自洽不动点方向。

## 2. 冻结设计

- 数据/表征/划分：bpRNA seed17 **900 train / 100 val / test150**（与 P2.28/32 逐位同划分，split 签名三方校验）；冻结 RNA-Sc-650M_s17 **avg4=[9,14,18,27]** 表征，只读 P2.28 hidden_cache（encoder sha256 三方校验，不加载 encoder）。
- 臂（4）×种子（3：2701/2702/2703）：
  - **R1K10**＝v10 精确复现：v7 老师 top-10 池训练（v9.train_arm pointwise pool-BCE）、老师 val 池扩展网格校准、老师 test 池评估。
  - **R1K20**：同上但 K=20（老师 top-20 池训练/校准/评估）。
  - **R2K10**：round-1＝同种子 R1K10 冻结 net；用其自产 top-10 重建 train+val 池，从**相同初始种子**重训（同配方）；校准 val 池与 test 池均由**最终 round-2 冻结 net 自产**（自洽部署口径）。
  - **R2K20**：同 R2K10 但 K=20，round-1＝同种子 R1K20。
- 训练配方（全臂相同）：JointMLP(2d+9→512→128→1)，AdamW lr1e-3/wd0.01，MAX_EPOCHS=60/patience=6/IMPROVE_EPS=1e-5，val 早停；同种子跨臂初始权重逐位相同、epoch shuffle 严格配对（v9.train_arm 既有实现）。
- 池生成：p25.score_all（静态软互补 bonus 0.5，与 v9.make_pools 一致）+ p25.candidate_pool(top-K)；K∈{10,20}。
- 校准：p31.calibrate_grid 扩展温度网格 {0.25,0.5,0.75,1.0,1.5,2.0,4.0,8.0}，validation-only（各臂在自己的校准 val 池上），报边界命中。
- 读出：非交叉 DP（j−i≥4），p26.decision_matrix/nussinov 既有实现。
- **候选臂选择**：在 {R2K10, R1K20, R2K20} 中按 **3 种子平均 validation F1** 选最优（平局按此固定顺序取先），写入 freeze_manifest；**不得按 test 选择**。
- 冻结后 test150 每臂每种子**恰评一次**（主口径＝各臂自身部署池）；freeze_manifest 含全部 checkpoint sha256、校准参数、池签名、候选臂。
- 次要描述性（不设门、不入排名，同样只评一次）：R1K10 在自产池上的 F1；R2 两臂在老师池上的 F1（分离"重训效应"与"池来源效应"）；各臂池召回（v9.pool_recall 全真配对口径）与 no_true 计数。

## 3. 主端点与统计

- test150 pair-F1（macro，逐序列）mean±SD（ddof=1，3 种子）。
- 配对 sequence-bootstrap 95% CI（2000 draws，固定种子 3601/3602/3603/3604）：
  - Δ_self10 = R2K10 − R1K10（H1 在 K10）；
  - Δ_K20 = R1K20 − R1K10（H2 在 round1）；
  - Δ_self20 = R2K20 − R1K20（H1 在 K20）；
  - Δ_cand = 候选臂 − R1K10（主张端点）。
- 逐种子胜负计数。

## 4. pass 判据（六条，全部满足才 pass）

1. **复现闸**：R1K10 每种子 test F1 与 P2.32 P 臂登记值 |Δ|≤0.001（3/3）。
2. 候选臂 mean test F1 ≥ R1K10 mean + 0.01。
3. Δ_cand 配对 CI 下界 > 0。
4. 候选臂 precision ≥ R1K10 precision − 0.02。
5. 候选臂 recall ≥ R1K10 recall − 0.02。
6. 候选臂逐种子胜 R1K10 ≥ 2/3。

pass=TRUE → v11 为协议内提出求解器（fail-closed finalizer 更新 fig4d/PPT11/sec45/补充材料）；pass=FALSE → 诚实阴性入补充材料，v10 保持，不得据 test 调参重跑。

## 5. fail-closed 纪律

- summary.json 已存在拒绝重跑；cache manifest/split 签名/encoder sha256 与 P2.28 provenance/freeze 三方不一致拒绝；CPU fallback 拒绝（cuda:0 + GPUGuard）；训练 loss NaN/Inf 立即失败；skip-count 一致性检查（v9.train_arm 既有）。
- 全臂冻结写 freeze_manifest 后才评 test；候选臂选择在冻结内。
- --smoke：小合成 CPU 走完整同一管线，含 R1K10 确定性重训复现自检（同种子二次训练 test F1 差 ≤1e-9）与重跑拒绝闸；smoke 拒绝写真实输出目录。

## 6. 产物与同步

- 远端共享 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_36_solver_v11/`：summary.json / predictions.jsonl / freeze_manifest.json / provenance.json / jointmlp_{arm}_seed{seed}.pt。
- 本地 `补证_P2_20261125/results/P2_36_solver_v11/`（sha256 核验拉回）；29375 经共享路径可读。
- 泳道：29874，空闲显存≥10GB 门控，flock 单实例；预计 1–3h（复用 hidden cache，不加载 encoder）。
- GitHub：预注册+脚本+runner+结果确认后推送 Cunyu-Liu/RNA-scaling。

## 7. 边界

- 限冻结 650M_s17 avg4 + bpRNA test150 协议内的 solver 比较；非通用结构预测 SOTA。
- R2 臂与 R1 臂的部署池来源不同（自洽 vs 老师）——主对比是**部署管线级**比较；池来源效应由次要描述性口径分离，不得混排。
- 与 P2.28 统一基准的关系：R1K10 即 v10（P2.32 P）；本实验不重跑 P2.28 任何臂。