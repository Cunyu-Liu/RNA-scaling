# P2.46 预注册：更深读出层适应（top-8 L20-27，刷分杠杆⑤，v16 候选）

状态：**已冻结（2026-12-13），待部署（P2.45 裁决后）**。授权依据：用户"不断刷高求解器分数"。
缘起：v14（P2.43 top-4 L24-27 适应）=0.6413（+2.97pp over v10），是首个成功刷分杠杆（读出层任务适应）。P2.44 确证供给非瓶颈、决策层是绑定约束。P2.45 检验硬负例目标（focal）。本卡沿**读出适应深度**轴延伸：top-4→top-8（L20-27），检验适应更多深层是否回收更多配对信号。

## 1. 机制假设
- H_depth：Q5 定位配对知识在顶层；v14 适应 top-4 已擦除部分读出 gate。适应 top-8（含 L20-23 更深语法/组合层）可能进一步把更多层从 MLM 适应到配对判别→升 pair-F1 beyond v14。
- 风险：L20-23 偏通用语法，适应它们对配对判别增益不确定，且 900 序列小数据下更多可训参数→过拟合风险升（val 早停保护）。
- 回扣 supply×readout：v10 分布匹配→v14 层适应（深度4）→v16 层适应（深度8），逐级逼近决策层瓶颈。

## 2. 冻结设计
- encoder L0-19 冻结，微调 L20-27（top-8）+JointMLP 头；avg8_top 表征（top-8 均值）；pool-BCE；AdamW 顶层 lr1e-4/头 lr1e-3；60ep/patience6 val 早停；扩展网格 validation-only 校准；非交叉 DP。
- **候选池 K=10**（与 v14 同池，隔离深度效应；固定老师 top-10 on frozen avg4）。
- 2 臂 ×3 种子 {2701,2702,2703}：
  - **FT4**＝v14 复现（top-4 L24-27 微调 + K10 + avg4_top，精确复现 P2.43 FT）。
  - **FT8**＝top-8 L20-27 微调 + K10 + avg8_top。
- 编码器状态管理：base_top8 reset + 按 ckpt 恢复测试。freeze 后 test150 每臂每种子恰评一次；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FT8−FT4 逐序列配对 CI（2000 draws，种子 4601）；次要 Δ_FT8−v8（4602）。
- pass：FT8 mean F1 ≥ FT4+0.01；Δ CI 下界>0；FT8 precision/recall ≥ FT4−0.02；种子胜≥2/3；FT4 mean∈[0.6313,0.6513]（v14 复现 ±0.01）。
- pass=TRUE→v16（更深适应）刷分成功；pass=FALSE→深度无稳健额外增益（或过拟合），诚实阴性 S13，v14 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_46_deep_adapt/` → 本地 `补证_P2_20261125/results/P2_46_deep_adapt/`；29874 GPU free≥10GB；~2-3h（top-8 反向传播略贵）。
- 限冻结 650M_s17 + bpRNA test150；900 序列过拟合 caveat（val 早停）；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_46_report.py`（ARMS FT8/FT4、delta_FT8_FT4/delta_FT8_v8、CI_SEEDS 4601/4602、objective top_finetune_pool_bce、V14_MEAN 0.6413±0.01、top_layers FT8=[20..27]/FT4=[24..27]）。