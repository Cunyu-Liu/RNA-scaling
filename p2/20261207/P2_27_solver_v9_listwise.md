# P2.27 求解器 v9：候选池 listwise 结构化决策训练

## 问题与机制假设

P2.25 证明 K=10 候选召回 0.8929、candidate-set Oracle F1 0.9303，但 v7 实际 F1 仅 0.5483；P2.26/v8 通过 validation-only 温度与长度/距离校准把 test150 F1 提到 0.5668。剩余差距主要位于候选池内的排序、阈值与全局匹配决策，而非候选生成。

v9 检验一个更直接的机制假设：v7 的点级 BCE 只优化单个 pair 的分类，不直接优化“多个真配对相对候选负例的联合排序”。将同一 JointMLP 的训练目标换成候选池 listwise softmax，应在不改变冻结表征、候选池和架构的情况下改善决策层，并把增益兑现为 pair-F1。

## 冻结协议

- 数据：`bpRNA_parsed.parquet`；与 v7/v8 相同随机种子 17 的 900 train / 100 validation；test 使用 `test[:150]`。
- 表征：冻结 RNA-Sc-650M s17，四层 hidden average；只提取一次并缓存，后续实验复用。
- 候选池：用冻结 v7 armB（JointMLP + 0.5 软互补）生成 top-10 per-position unordered union，合法距离 `j-i>=4`，与 P2.25 一致。
- 架构：与 v7 相同 `JointMLP(2d+9 -> 512 -> 128 -> 1)`。
- 训练：AdamW，lr=1e-3，weight_decay=0.01，最多 60 epochs，patience=6；两臂使用相同随机初始化种子 2701。
- GPU：强制 `cuda:0`，`GPUGuard` 检查；任何 CPU fallback 立即失败并保留证据。

## 两臂对照

1. **Pointwise-pool control**：在同一 top-10 候选池上做标准 BCE，标签为真配对 1、候选负例 0。它控制“候选池限制”这一混杂，孤立 listwise 目标本身的作用。
2. **Listwise-pool v9**：在同一候选池上做 soft-target cross-entropy；目标分布均匀分配给池内真配对。若池内无真配对，该序列不参与训练/验证 loss。

两臂都不在训练 loss 中加入软互补奖励；评估时沿用 v8 的固定 0.5 软互补奖励，保证与 v8 决策效用一致。

## 模型选择与校准

- 早停：pointwise 臂按 validation BCE，listwise 臂按 validation listwise loss；均不使用 test。
- 校准：对每个臂单独在 100 条 validation 上复用 v8 的 temperature、长度分层阈值、距离分层偏移坐标下降。
- test150：仅在两臂训练与 validation 校准全部冻结后评估一次；不得据 test 结果改参数再重报。

## 端点与判据

- 主端点：listwise-pool 在 test150 K=10 的 pair-F1。
- 对照端点：pointwise-pool 在同池、同校准流程下的 K=10 pair-F1；外部基线为 v8 K=10 0.5668。
- 机制端点：validation F1、precision、recall 与 candidate-set Oracle 的差距；逐序列 true/pred/candidate 与原始候选分数落盘，供后续误差归因。
- 通过条件：listwise 臂 validation F1 不低于 pointwise 臂，且 test150 K=10 F1 同时高于 pointwise 臂与 v8，至少 +0.01；precision/recall 不得出现单指标崩塌。未通过则只登记为机制诊断，不更新 SOTA。
- 敏感性：all-candidate F1；sequence-bootstrap 95% CI。

## 产物

- `solver_v9_listwise.json`：协议、两臂 loss 曲线、最佳 epoch、校准参数、validation/test 指标与 CI。
- `predictions.jsonl`：每臂每序列 true/pred/candidate、candidate raw scores、F1/precision/recall。
- `jointmlp_pointwise_pool.pt`、`jointmlp_listwise_pool.pt`。
- `hidden_cache/`：冻结表征缓存与 manifest/sha256，供后续 structured DP-margin 或 forward-COV 重打分复用。

## 边界

v9 仍是冻结 650M 表征、bpRNA test150 协议的求解器方法学实验，不是通用结构预测 SOTA。若 listwise 通过，下一步才在独立 validation 上预注册 DP-margin 或 forward-COV 重打分；不得用 test150 反复试错。
