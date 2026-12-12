# P2.39v2 预注册：结构化 DP-aware 修正重测（早停伪影修复，v12 候选）

状态：**已冻结（2026-12-12）**。授权依据：用户"求解器继续迭代、重点实现"。P2.39 退化诊断见 S7/§3.60。
复用 p2_39 脚本，仅修两处设计伪影；其余协议不变。

## 1. P2.39 退化根因与修正

- **根因**：P2.39 SP val 早停指标用**未校准原始匹配 F1**。结构化 hinge 训练的原始分数尺度/偏移未定（margin-based，非概率），raw DP（nussinov 选正分贡献对）F1≈0 → 早停选欠训练 ep1-3 → SP 崩溃 0.3349。假设未获干净检验。
- **修正 1（早停指标）**：SP val 早停改用**校准后匹配 macro-F1**——每 epoch 用 p31.calibrate_grid 在 val 上拟合温度+长度/距离阈值（与 test 完全同读出），取校准后 val F1 早停（patience6）。与 PW 同用 val 做模型选择（PW=val pool-BCE loss），test 留出；对称。
- **修正 2（种子）**：种子改回 **{2701,2702,2703}**（与 v10/P2.32 同），PW 精确复现 v10（mean 0.6117，协议一致性闸过），消除 P2.39 新种子 PW 0.5884 的方差混杂。SP 同种子，干净 isolate 结构粒度变量。

## 2. 冻结设计（其余同 P2.39）

- avg4（P2.28 缓存只读）/seed17 900-100-test150/老师 top-10 池/扩展网格 validation-only 校准/非交叉 DP（j−i≥4）。
- 2 臂 PW（v9.train_arm pointwise）vs SP（structured perceptron：cost-augmented DP + hinge 子梯度，κ=1.0/margin=1.0 先验固定）；同 JointMLP/AdamW lr1e-3/wd0.01/60ep/patience6。
- SP 早停＝校准后 val 匹配 F1（修正 1）；PW 早停＝val pool-BCE loss。
- freeze 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑。

## 3. 主端点与 pass（同 P2.39 六条）

- Δ_SP−PW 逐序列配对 CI（2000 draws，种子 3901）；Δ_SP−v8（3902）。
- pass：SP≥PW+0.01、Δ_SP−PW CI 下界>0、SP precision/recall≥PW−0.02、种子胜≥2/3、PW mean∈[0.6017,0.6217]。
- pass=TRUE→v12 结构化 SOTA（fail-closed finalize PPT11/sec45）；pass=FALSE→**干净阴性**（结构粒度失配非剩余 gap 主因），S7 更新，v10 保持。

## 4. fail-closed / 产物 / 边界

- 同 P2.39（cache/split/encoder sha 校验、CPU 拒绝、freeze 后 test 一次、smoke）。
- 远端 `results/P2_39v2_structured_dp/` → 本地 `补证_P2_20261125/results/P2_39v2_structured_dp/`；29874 轻-中 GPU ~3–5h（SP 每 epoch 双 DP + 校准）。
- 限冻结 650M_s17 avg4 + test150 协议；κ/margin 先验固定；非通用结构预测 SOTA。
- 与 P2.39 区分：本卡修复早停伪影+同种子，为结构粒度假设的**干净检验**；P2.39 退化结果留档 S7 不作主张。