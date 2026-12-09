# P2.27 v2 求解器 v9 修订版：cross-fitted 候选池 listwise 结构化决策训练

## 修订动机（相对 v9 旧版）

旧版 `P2_27_solver_v9_listwise.md` 因协议审计暂停：train900 的 top-10 候选池由 full v7 生成，而 full v7 正是在同一批 train900 上训练出来的。老师见过学生的全部训练序列，train 池带有 in-sample 乐观偏差，listwise/pointwise 两臂在"被老师背过的池"上训练，机制归因不干净。v2 用 3-fold cross-fitting 重建 train 池：每条 train 序列的池由从未见过它的 fold 老师生成。val/test 池不变（full v7 从未在 val/test 上训练，无泄漏）。其余修订：多种子配对、扩展温度网格并报告边界命中、显式冻结 manifest 与 fail-closed 闸、完整通过判据（含 paired CI 与 precision/recall 约束）。

## 冻结协议

- 数据：`bpRNA_parsed.parquet`；`random.Random(17)` 抽 1000 条、shuffle 后前 900 train / 后 100 validation；test 为 `test[:150]`。split 构造直接复用 `p2_28.build_split`，逐记录签名与 P2.28 provenance/freeze manifest 三方校验，任何不匹配立即失败。
- 表征：**复用 P2.28 `results/P2_28_solver_benchmark/hidden_cache/` 的 avg4 缓存**（四层 `[L//3, L//2, 2L//3, L-1]`，冻结 RNA-Sc-650M s17）。不重新提取、不加载 encoder 模型；只重算 encoder 权重 checkpoint 文件的 sha256，与 cache manifest 及 P2.28 provenance 中的 `encoder_weight_sha256` 三方一致才放行。缓存只读；缺文件、签名不符、hash 不符一律 fail-closed。
- 候选池：top-10 per-position unordered union（`p2_25.candidate_pool`，K=10），打分用 `p2_25.score_all` + 0.5 软互补（v7 armB / P2.25 约定），合法距离 `j-i>=4`。
  - **train900：3-fold cross-fitting**。fold  assignment 固定 `fold(idx) = idx % 3`（train900 顺序即 seed-17 split 顺序），每折 300 条。对每折 k，用其余 600 条训练一个 v7 配方 JointMLP 老师（`p2_24.mine_negs` 3 负/正 hard-negative mining + pair BCE，AdamW lr=1e-3、weight_decay=0.01，逐序列更新），**固定 6 epochs、不做早停、不接触 val/test**，取第 6 epoch 末权重为该折老师；老师构造与 shuffle/mining 种子固定 `2710+k`。held-out 300 条的池由该折老师生成。三个老师 checkpoint 全部落盘。
  - **val100 / test150：既有 full v7**（P2.24 `jointmlp_best.pt`，冻结加载，sha256 记入 provenance）。
- 架构：学生与老师均为 `p2_25.JointMLP(2d+9 -> 512 -> 128 -> 1)`。
- 学生训练：AdamW lr=1e-3、weight_decay=0.01，最多 60 epochs、patience=6、改善阈 1e-5；早停只看各自目标在 val100 上的 loss（pointwise 看 val BCE，listwise 看 val listwise loss），不接触 test。
- 初始化种子 **{2701, 2702, 2703}**；同种子下两臂 `torch.manual_seed(seed)` 后构造（初始权重逐位相同）、`random.Random(seed)` 控制 epoch shuffle，严格配对。老师与池在三个种子间共享（池是冻结输入，不随学生种子变化）。
- GPU：强制 `cuda:0`，`census.GPUGuard.check` + `torch.cuda.is_available`；每个训练阶段与 test 前 `verify_cuda_alive`；任何 CPU fallback 立即失败。

## 两臂对照

1. **pointwise-pool**：同一 cross-fitted top-10 池上标准 BCE（真配对 1、候选负例 0）。
2. **listwise-pool v9**：同一池上 soft-target cross-entropy，目标分布均匀分配给池内真配对。

**两臂都跳过池内无真配对的序列**（训练与 val loss 均跳过），并按 split 报告跳过计数；两臂跳过集合必须一致（池相同），不一致立即失败。test150 指标仍在全部 150 条上计算（无真配对的序列照常计入均值），另报 test 池无真配对计数作诊断。两臂训练 loss 均不含软互补奖励；评估决策沿用 v8 的固定 0.5 软互补（`p2_26.bonus_matrix`/`decision_matrix`）。

## 校准（validation-only）

每个 seed × 臂独立在 val100 上复用 v8 坐标下降（`p2_26.evaluate`/`key`，global 温度×阈值 → 长度分层阈值 → 距离分层偏移；分层样本量下限沿用 `MIN_LENGTH_BIN_SEQS=20`、`MIN_DISTANCE_BIN_PAIRS=200`，不足回退全局值）。**温度网格扩展为 {0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0}**；阈值/偏移网格沿用 v8 `THRESHOLDS`。逐 seed × 臂报告**边界命中**：选中温度等于网格最小/最大值、非回退分层的阈值/偏移落在网格端点，均显式记录；边界命中提示网格仍需扩展，但不得据 test 结果扩网格重跑。

## 冻结与 test 一次性评估

全部 **6 个模型（3 seeds × 2 臂）** 训练、val 校准完成后，将每模型 best epoch、best val loss、选中参数、老师 checkpoint sha256、池签名、split 签名写入 `freeze_manifest.json`；此后才对 test150 评估，**每模型恰一次**。`summary.json` 已存在拒绝重跑；freeze manifest 已存在且与当前冻结配置不一致拒绝评估；重跑必须换全新输出目录。

## 端点与通过判据

指标：pair-F1 / precision / recall（`p2_25.prf`，`normalize_pairs`）。v8 参照取 **P2.28 统一协议下的 v8_calibrated_frozen**（test150 F1≈0.5668），逐序列值直接读 P2.28 `predictions.jsonl`（ids 逐条核对、均值对 summary 核对），不重新评 v8 test；P2.26 登记值作交叉核对记录。

输出每 seed × 臂的 val/test 指标与 sequence-bootstrap 95% CI、跨 seed mean/SD（样本 SD，ddof=1）、每 seed 每序列 predictions。paired sequence-bootstrap（同一重采样索引作用于两臂逐序列差值，2000 draws）给出：

- Δ_lp = mean-seed(listwise − pointwise) 的 test150 paired CI；
- Δ_lv8 = mean-seed(listwise) − v8 的 test150 paired CI。

**pass 当且仅当以下全部成立**（mean 均指跨 3 seed 平均）：

1. mean val F1(listwise) ≥ mean val F1(pointwise)；
2. mean test F1(listwise) ≥ mean test F1(pointwise) + 0.01；
3. mean test F1(listwise) ≥ v8 F1 + 0.01；
4. Δ_lp 与 Δ_lv8 两个 paired CI 下界均 > 0；
5. mean test precision(listwise) ≥ mean test precision(pointwise) − 0.02 且 ≥ v8 precision − 0.02；recall 同约束；
6. 至少 2/3 种子 test F1(listwise) > F1(pointwise)。

未通过只登记为机制诊断，不更新 SOTA，不得据 test 结果改参重报。

## 产物（`results/P2_27_solver_v9_v2/`）

- `solver_v9_listwise_v2.json`：协议、老师训练曲线与种子、fold/val/test 池召回与跳过计数、每 seed × 臂训练曲线/best epoch/校准参数/边界命中/val 与 test 指标及 CI、跨 seed mean/SD、paired CI、逐条 pass 判据。
- `predictions.jsonl`：每 seed × 臂 × split（val/test）每序列 true/pred/candidate、candidate raw scores、F1/precision/recall。
- `teacher_fold{0,1,2}.pt`：cross-fit 老师 checkpoint；`jointmlp_{pointwise,listwise}_seed{2701,2702,2703}.pt`：6 个学生 checkpoint。
- `candidate_pools.json`：train（含 fold 归属）/val/test 全部池、逐折与整体召回、跳过计数。
- `freeze_manifest.json`：test 前冻结配置。
- `provenance.json`：数据 parquet、encoder 权重 checkpoint（重算 sha256）、P2.28 cache manifest/summary/provenance/predictions/freeze、v7 checkpoint 与 JSON、v8 JSON、复用代码文件 sha256；split 签名、fold 配方、种子、网格、freeze manifest 哈希、设备与 torch 版本。

## 工程约束

- 复用而非复制：`p2_25`（load_records/JointMLP/pair_features/score_all/candidate_pool/nussinov/prf/normalize_pairs/bootstrap_ci）、`p2_26`（bonus_matrix/decision_matrix/evaluate/key/length_bin/distance_bin/分层下限）、`p2_24`（mine_negs）、`p2_28`（build_split/record_signature/split_signature/encoder_ckpt_path/sha256_file/make_synthetic）。DP、打分、校准决策不另写实现。
- `--smoke`：小合成数据（CPU、独立输出目录）走完整同一管线（cross-fit 老师、两臂三种子、扩展网格校准、freeze、test 一次、paired CI、pass 判据），并自检：DP 读出在构造分数上恢复真匹配、predictions 与指标逐条一致且两臂各种子共享同一池，以及四道 fail-closed 闸——summary 已存在拒绝重评、cache manifest encoder hash 篡改拒绝、split 签名篡改拒绝、freeze manifest 不匹配拒绝。smoke 拒绝写入真实 OUT，默认不运行。
- 本脚本仅 staged；不在本地或远端运行 GPU 实验，不上传 GitHub。

## 边界

v9 v2 仍是冻结 650M 表征、bpRNA test150 协议的求解器方法学实验，不是通用结构预测 SOTA。cross-fitting 只消除 train 池的 in-sample 泄漏，不改变"池召回上限约束 F1"这一 P2.25 结论。若通过，下一步才在独立 validation 上预注册 DP-margin 或 forward-COV 重打分；不得用 test150 反复试错。