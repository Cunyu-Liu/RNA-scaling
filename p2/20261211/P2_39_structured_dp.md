# P2.39 预注册：结构化 DP-aware 训练目标（structured perceptron，v12 候选）

状态：**已冻结（2026-12-11）**。授权依据：用户 2026-12-11"求解器继续迭代、提高指标、重点实现、回扣机制升华思想"。
复用 p2_25/26/28/31/36 实现（JointMLP/池生成/校准/DP/freeze 纪律）。

## 1. 机制假设（回扣测评规律）

- P2.25：剩余 oracle gap（K10 candidate-set Oracle 0.930 vs 实际 0.612）在**决策/全局匹配**层。
- P2.32：pool-aware 点级 pool-BCE（按推理候选池分布训练）是已确认因果杠杆（v10）。
- 未试失配：点级 pool-BCE 独立优化每对分数，**不感知非交叉 DP 的全局结构约束**——训练目标的结构粒度（点级）与推理的全局匹配粒度失配。
- 假设 H_struct：用结构化目标（直接对 DP 匹配 outcome 优化，structured perceptron + cost-augmented inference）训练决策头，擦除"点级打分≠全局匹配"失配，提高 test150 pair-F1。
- 升华：供给×读出×分布匹配之外，**训练目标的结构粒度**是第四类失配；本卡检验其是否为剩余 gap 的因果变量。

## 2. 冻结设计

- 数据/表征/划分：bpRNA seed17 900/100/test150（P2.28 签名三方校验）；冻结 650M_s17 avg4（P2.28 缓存只读，encoder sha 校验）。
- 臂（2）×种子（3：**2707,2708,2709**，独立 P2.36/38）：
  - **PW**＝v10 点级 pool-BCE 复现（老师 top-10 池，v9.train_arm pointwise，同配方）。
  - **SP**＝structured perceptron：同 JointMLP(2d+9→512→128→1)、同老师 top-10 池、同 AdamW lr1e-3/wd0.01、60ep/patience6；损失＝结构化 hinge：
    - 对每序列，当前分数 s 上跑非交叉 DP（p25.nussinov，j−i≥4）得预测匹配 Ŷ；
    - cost-augmented 分数 s'=s+κ·1[(i,j)∈Y_true]（κ=1.0，boost 真配对找最难竞争匹配）跑 DP 得 Ŷ_cost；
    - loss = max(0, margin + Σs(Ŷ_cost) − Σs(Y_true))，margin=1.0；对选中对做子梯度更新（增真配对分、降 Ŷ_cost 分）；
    - 池内无真配对序列跳过（与 PW 同跳过集合，落盘计数）。
  - val 早停指标：val 匹配 macro-F1（DP on val 分数，与 test 同读出）；PW 用 val pool-BCE loss（各自自然指标，早停 patience6）。
- 校准：p31.calibrate_grid 扩展网格 validation-only（两臂同流程，老师 val 池）。
- 读出：非交叉 DP（j−i≥4），p26.decision_matrix/nussinov。
- 全臂冻结写 freeze_manifest 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑。

## 3. 主端点与统计

- test150 pair-F1 mean±SD（3 种子）；Δ_SP−PW 逐序列配对 sequence-bootstrap 95% CI（2000 draws，固定种子 3901）。
- 次要：Δ_SP−v8（P2.28 冻结参照）、逐种子胜负、precision/recall。
- 复现闸：PW 新种子 mean F1 与 v10 登记 0.6117 |Δ|≤0.01（协议一致性，新种子非逐位）。

## 4. pass 判据（六条全过）

1. SP mean test F1 ≥ PW mean + 0.01。
2. Δ_SP−PW 配对 CI 下界 > 0。
3. SP precision ≥ PW − 0.02。
4. SP recall ≥ PW − 0.02。
5. 逐种子 SP>PW ≥ 2/3。
6. 复现闸：PW mean ∈ [0.6017, 0.6217]。

pass=TRUE → v12 结构化求解器为协议内提出 SOTA（fail-closed finalizer 更新 fig4d/PPT11/sec45）；pass=FALSE → 点级→结构化粒度失配非剩余 gap 主因，诚实阴性入补充材料 S7，v10 保持。

## 5. fail-closed 纪律

- summary 已存在拒绝重跑；cache/split/encoder sha 三方校验；CPU fallback 拒绝；训练 loss NaN/Inf 立即失败；freeze 后 test 一次；不得据 test 调参重跑。
- --smoke 小合成 CPU 走完整管线（含 SP 结构化损失/DP 读出恢复构造真匹配自检）+ 重跑拒绝闸。

## 6. 产物与同步

- 远端共享 `rna-sc-p2/results/P2_39_structured_dp/` → 本地 `补证_P2_20261125/results/P2_39_structured_dp/`（sha256 核验）。
- 泳道 29874 轻-中 GPU（复用 hidden cache；SP 每 epoch 双 DP inference 开销大于点级，~3–5h），空闲≥10GB 门控，flock 单实例。
- GitHub：预注册+脚本+结果确认后推送。

## 7. 边界

- 限冻结 650M_s17 avg4 + test150 协议；非通用结构预测 SOTA。
- structured perceptron 子梯度近似（DP argmax 非微分），κ/margin 先验固定（不据 test 调）；若 pass 可另立敏感性卡。
- 与 P2.28/32/36/38 同固定 test150 基准；新训练种子保证独立。