# P2.32 预注册：求解器训练目标归因（mined-neg vs pool-aware，v10 候选确认）

- 状态：**已预注册冻结，待运行**（2026-12-09）。本文只冻结协议，不代表已执行。
- 上游证据：P2.25（瓶颈在决策层）、P2.28（v8=0.566825）、P2.27 v2（listwise 无益）、**P2.31（cross-fit 与网格主效应均≈0，被否证；四臂含 in-sample 均 ~0.60–0.61>v8）**。
- 脚本：`补证_P2_20261125/staging/p2_32_objective_attribution.py`（复用 p2_24/25/26/27v2/28/31 实现）。
- 运行机：29874（强制 cuda:0，GPUGuard，拒绝 CPU fallback）；产物落共享 `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/P2_32_objective_attribution/`（29375 可读），本地 sha256 核验后拉回。

## 1. 科学问题与机制假设

P2.31 否证了 cross-fit/网格归因，但留下一个稳健事实：**用 v9 学生协议新训的决策头（含 in-sample 池）全部 ~0.60–0.61，显著高于复用 v7 冻结权重的 v8（0.5668）**。核查 p2_24 源码，v7 与 v9 **都训到收敛**（patience=6、range(60)、lr1e-3/wd0.01），故"收敛"不是差异点。真实差异：

- **训练目标/负例分布**：v7 在"真配对 + 3 个挖掘硬负例（近距/同互补类/随机，`mine_negs`）"上做 pair-BCE；v9 在 **full v7 老师生成的 top-10 候选池**上对每个池配对按真值打标签做 pool-BCE（`sequence_loss`）。
- 表征：v7 用其指定层集；P2.31 用 avg4。划分：v7 用 rng.sample；P2.31 用确定性 seed17。

> **H1（pool-aware 目标主效应）**：把决策头训练在**它推理时实际面对的候选池分布**上（pool-aware），而非挖掘负例代理（mined-neg），是 v8→0.61 增益的主因。回扣 P2.25"瓶颈在决策层"与论文"供给×读出"：知识在表征里（供给），读出墙的一部分是**决策头训练分布与推理分布失配**——按推理分布训练决策头即可解锁。

P2.32 **固定表征（avg4）、划分（seed17 900/100/test150）、池（in-sample，full v7 老师）、种子、校准**，只变训练目标，隔离 H1。

## 2. 设计（两臂配对，冻结其余一切）

| 臂 | 训练目标 | 负例来源 | 其余 |
|---|---|---|---|
| M mined-neg | pair-BCE on 真配对+3 挖掘硬负例（`p24.mine_negs`，v7 目标） | 近距/同互补类/随机 | 同 P |
| P pool-aware | pool-BCE on top-10 候选池逐配对真值标签（`v9.sequence_loss` pointwise，v9 目标） | full v7 老师 top-10 池 | 同 M |

- 表征：只读 P2.28 `hidden_cache/` avg4（encoder sha256 三方校验）；split 签名三方校验。
- 池：in-sample，full v7（`jointmlp_best.pt`）在 train900 上生成 top-10（eligible j−i≥4，含 G–U wobble）；val/test 池同 full v7。两臂共享同一池。
- 种子 {2701,2702,2703}，同种子两臂初始权重逐位相同、shuffle 严格配对。
- 训练配方两臂一致：JointMLP(2d+9→512→128→1)，AdamW lr1e-3/wd0.01，MAX_EPOCHS=60、patience=6、IMPROVE_EPS=1e-5，validation 早停选 best epoch；两臂同跳过池内无真配对序列并落盘计数（M 臂按 v7 跳过无真配对序列）。
- 校准：validation-only v8 坐标下降，扩展温度网格 {0.25,0.5,0.75,1.0,1.5,2.0,4.0,8.0}，逐臂报边界命中。

## 3. 冻结与 test 纪律

- 两臂 ×3 种子训练+校准全部冻结写入 `freeze_manifest.json` 后，test150 每臂每种子恰评一次；`summary.json` 已存在拒绝重跑；cache/split/freeze 签名不匹配拒绝；CPU fallback 拒绝。
- v8 参照取 P2.28 `v8_calibrated_frozen` 冻结 predictions（0.566825），不重评。
- 不得据 test150 改目标/配方/网格再重报。

## 4. 端点与判据（已冻结）

主端点（test150 pair-F1，跨 3 种子 mean±SD ddof=1）：
- **目标主效应** Δ_obj = P − M，逐序列配对 sequence-bootstrap 95% CI（2000 draws，同重采样索引）。
- **SOTA 确认** Δ_Pv8 = P − v8，配对 CI。

**pass（v10 候选成立，当且仅当全部成立）**：
1. mean test F1(P) ≥ v8 + 0.01（≥0.5768）；
2. Δ_Pv8 配对 CI 下界 > 0；
3. **Δ_obj 配对 CI 下界 > 0**（增益归因于 pool-aware 目标）；
4. mean test precision(P)、recall(P) 均 ≥ v8 对应值 − 0.02；
5. ≥2/3 种子 P > M。

次端点：逐种子 M/P F1/precision/recall 与 CI、池召回（eligible macro/micro）、跳过计数、边界命中、长度/距离/互补性分层、M/P 训练曲线与 best epoch。

**未通过**：只登记机制诊断（例如增益主要来自表征/划分而非目标，则 H1 弱化，须另立表征/划分归因），不更新 SOTA；不得据 test 改参重报。

## 5. 边界与后续

- 限冻结 RNA-Sc-650M_s17 avg4 表征、bpRNA seed17 test150 协议，**非通用结构预测 SOTA**。
- P2.32 隔离的是**训练目标**（表征/划分固定为 avg4/seed17）。v8→0.61 总差距还含 v7 指定层→avg4 的表征求；若 pass，v10＝**pool-aware pointwise JointMLP + avg4 多层集成 + 非交叉 DP + 决策校准**，入稿 sec45/discussion + PPT11（fail-closed finalizer）。表征贡献可另立敏感性臂（avg4 vs v7 层）描述性报告，不阻塞 H1。
- 机制叙事回扣"供给×读出两道门"：求解器决策头按推理候选池分布训练，是擦干净"读出端训练分布失配"这道门。

## 6. 产物

`summary.json`、`predictions.jsonl`、`freeze_manifest.json`、`provenance.json`（encoder/split/池签名、两臂 ckpt 哈希）、`p2_32_report.md/json`（独立校验+目标归因+裁决）、`jointmlp_{minedneg,poolaware}_seed{2701,2702,2703}.pt`。