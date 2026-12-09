# P2.31 预注册：cross-fit pointwise 求解器的独立确认与机制归因（v10 候选）

- 状态：**已预注册冻结，待运行**（2026-12-09）。本文只冻结协议，不代表已执行。
- 上游证据：P2.25（瓶颈在决策层，候选生成非主瓶颈）、P2.28（统一 11 臂基准，v8=0.566825 第一）、P2.27 v2（pass=FALSE；**cross-fit pointwise 臂 test150 均值 F1 0.5987±0.0275 > v8**，listwise 目标本身无益）。
- 脚本：`补证_P2_20261125/staging/p2_31_crossfit_attribution.py`（复用 p2_24/25/26/27v2/28 实现，不另写 DP/打分/校准）。
- 运行机：29874（强制 cuda:0，GPUGuard，拒绝 CPU fallback）；产物落共享路径 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_31_crossfit_attribution/`（29375 可读），本地 sha256 核验后拉回 `补证_P2_20261125/results/P2_31_crossfit_attribution/`。

## 1. 科学问题与机制假设

P2.27 v2 发现：把 train900 的 top-10 候选池从"full v7 老师 in-sample 生成"换成"3-fold cross-fitting 生成"后，**pointwise BCE 学生**的 test150 F1 从 v8 的 0.5668 升到 0.5987（+0.032），而 listwise 目标反而略降。机制假设：

> **H1（cross-fit 主效应）**：增益来自 cross-fitting 清除硬负例的老师 in-sample 偏置，使决策层学到更干净的"真配对 vs 候选负例"边界——而非 listwise 排序目标。回扣 P2.25"瓶颈在决策/排序层"与论文"供给×读出"主题：**部分读出墙是求解器训练协议的伪影，不是表征知识缺失**。

但 +0.032 有两个混杂未隔离：①cross-fitting（池）；②v9 把温度网格从 v8 原版 {0.5,0.75,1.0,1.25,1.5,2.0} 扩展为 {0.25,0.5,0.75,1.0,1.5,2.0,4.0,8.0}（校准）。P2.31 用 **2×2 析因**把两者分开，并对 v8 做配对确认。

## 2. 设计（2×2 析因，冻结表征，最小新训练）

因子 A＝train 池 {in-sample（full v7 老师在 train900 上自生成）, cross-fit（3-fold，复用 P2.27 v2 冻结池）}；因子 B＝温度网格 {original＝p26.TEMPERATURES, extended＝v9 TEMPERATURES_V2}。两因子均 **validation-only** 校准，pointwise BCE 学生，其余配方与 v9 逐字一致。

| 臂 | 池 | 网格 | 学生权重来源 | test150 |
|---|---|---|---|---|
| A in-sample×original | in-sample | original | **新训** 3 种子 | 冻结后评一次 |
| B in-sample×extended | in-sample | extended | 同 A 权重（网格仅校准） | 冻结后评一次 |
| C cross-fit×original | cross-fit | original | **复用 v9 冻结** jointmlp_pointwise_seed*.pt | 冻结后评一次 |
| D cross-fit×extended | cross-fit | extended | 同 C 权重＝**v9 pointwise** | **复用 v9 冻结 predictions，不重评** |

- **温度网格只作用于校准**（训练后处理），不改学生权重；故 A/B 共享权重、C/D 共享权重。新训练仅 in-sample 学生 ×3 种子。
- 种子 {2701,2702,2703}，与 v9 严格配对（同种子初始权重逐位相同、shuffle 配对）；in-sample 与 cross-fit 学生同种子配对。
- in-sample 池：用冻结 full v7（`jointmlp_best.pt`，P2.24）在 train900 上生成 top-10（与 v7/v8 历史协议一致，eligible j−i≥4，含 G–U wobble）；cross-fit 池：只读 P2.27 v2 `candidate_pools.json` 的 train 池（fold=idx%3）。val100/test150 池两因子共用冻结 full v7 池（与 v9 一致）。
- 表征：只读 P2.28 `hidden_cache/` avg4（encoder sha256 三方校验：cache manifest / P2.28 provenance / 现场 650M ckpt）；split 签名与 P2.28 provenance/freeze 三方校验。
- 学生训练配方（与 v9 pointwise 逐字一致）：JointMLP(2d+9→512→128→1)，3 负/正 hard-negative mining + pair BCE，AdamW lr1e-3/wd0.01，MAX_EPOCHS=60、PATIENCE=6、IMPROVE_EPS（v9 同值），validation 早停选 best epoch；两臂同跳过池内无真配对序列并落盘计数。
- 校准：v8 坐标下降（全局温度×阈值→长度分层阈值→距离分层偏移，分层下限沿用 p26），仅网格按因子 B 切换；逐臂报告边界命中。

## 3. 冻结与 test 纪律

- A/B/C 的全部学生训练 + validation 校准冻结写入 `freeze_manifest.json` 后，test150 对 A/B/C **每臂每种子恰评一次**；D 直接读 v9 冻结 predictions（ids/true 逐条核对、均值对 v9 summary 核对），**不重评 D**。
- `summary.json` 已存在拒绝重跑；cache/freeze/split 签名不匹配即失败（fail-closed）。
- v8 参照取 P2.28 `v8_calibrated_frozen` 冻结 predictions（0.566825），不重评。
- 不得据 test150 结果改网格/池/配方再重报；本析因是确认+归因，不是调参。

## 4. 端点与判据（已冻结）

主端点（test150 pair-F1，跨 3 种子 mean±SD ddof=1）：
- **cross-fit 主效应** Δ_pool = mean(C,D) − mean(A,B)，逐序列配对 sequence-bootstrap 95% CI（2000 draws，同重采样索引作用于差值）。
- **grid 主效应** Δ_grid = mean(B,D) − mean(A,C)，同法 CI。
- **交互** (D−C)−(B−A)，描述性报告。
- **SOTA 确认** Δ_Dv8 = D − v8，配对 CI。

**pass（v10 候选成立，当且仅当全部成立）**：
1. mean test F1(D) ≥ v8 + 0.01（即 ≥0.5768）；
2. Δ_Dv8 配对 CI 下界 > 0；
3. **Δ_pool 配对 CI 下界 > 0**（增益归因于 cross-fitting，而非网格）；
4. mean test precision(D)、recall(D) 均 ≥ v8 对应值 − 0.02；
5. ≥2/3 种子 D > B（同 extended 网格下 cross-fit 胜 in-sample）。

次端点：Δ_grid CI（网格是否独立贡献）、逐种子 A/B/C/D F1/precision/recall 与 CI、池召回（eligible macro/micro 双口径）、跳过计数、边界命中、长度/距离/互补性分层。

**未通过**：只登记机制诊断（例如增益主要来自网格而非 cross-fit，则 H1 弱化），不更新 SOTA；不得据 test 改参重报。

## 5. 边界

- 限冻结 RNA-Sc-650M_s17 四层平均表征、bpRNA seed17 test150 协议内的求解器比较，**不是通用结构预测 SOTA**；与 Oracle 的差距是构造上界差距。
- 若 pass，提出求解器更新为 **v10＝cross-fit pointwise + 机制驱动组件（多层集成←层迁移、非交叉 DP←匹配先验、决策校准←P2.25 决策层瓶颈）+ 协议去偏训练（cross-fitting）**，入稿 sec45/discussion 与 PPT 第11页（fail-closed finalizer，改前备份）；机制叙事回扣"供给×读出两道门"：求解器既是读出仪器，其训练协议本身也是一道可被假象污染的门。
- 若 pass，T-P2.29（DP-margin/forward-COV 重打分）方进入独立 validation 预注册。

## 6. 产物

`summary.json`、`predictions.jsonl`（A/B/C 逐序列 + D/v8 引用核对）、`freeze_manifest.json`、`provenance.json`（含 encoder/split/池签名、v9 复用 ckpt 与 predictions 哈希、新训 in-sample ckpt 哈希）、`p2_31_report.md`（独立校验+析因表+机制裁决）、`jointmlp_insample_seed{2701,2702,2703}.pt`。