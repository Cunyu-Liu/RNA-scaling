# P2.59 预注册：focal K10 读出 × 堆叠（同池隔离 focal，刷分杠杆⑱·读出判别 cleaner 确认，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：P2.58 focal K20+堆叠=0.6641 新绝对最高（3/3 种子胜 v15），**focal 隔离效应（vs BCE K20+堆叠）+2.30pp CI 下界>0 显著**——focal 读出确证为突破选择 gap 的杠杆。但主端点 vs v15（K10）+0.53pp CI 跨零（K20 vs K10 池差异加方差）。本卡**同 K10 池隔离 focal**：focal K10 读出+堆叠 vs v15（BCE K10 读出+堆叠），唯一差异是读出训练损失（focal γ2,α0.5 vs plain pool-BCE），排除池大小混淆，cleaner 确认 focal 是否显著提升→v16。

## 1. 机制假设
- H_focal_k10：focal 硬负例训练提升读出判别（precision↑），在 K10 池上同样增强假候选拒绝→升 F1 beyond v15。同池对比排除 P2.58 的池混淆，若显著则 focal 读出为确证 v16 杠杆。
- 回扣：读出判别力是选择 gap（oracle 0.93 vs 0.66）的可撬动杠杆（P2.58 确证）；本卡是其 cleaner 确认（同池隔离），直接回扣"读出适应→判别增强→决策拒假"因果链。

## 2. 冻结设计
- **FTv15**＝v15 复现：P2.43 FT ckpt（BCE K10 训练）+ K10 池 + GC 堆叠（w_base∈{0,0.25,0.5,1,2} K10 val 校准）+ v14 温度/阈值。
- **FT10Fstack**＝focal K10 读出（train_ft_focal γ2,α0.5，top-4 微调，K10 池训练，val 早停 patience6/max60，reset_top 到 base）+ K10 池 + GC 堆叠（同 w_base 网格 K10 val 校准）+ 扩展网格 validation-only 温度/阈值校准（p31.calibrate_grid，与 v14 同协议）。
- 2 臂 ×3 种子 {2701,2702,2703}；选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。
- 两臂同 K10 池、同堆叠、同校准协议；唯一差异是读出训练损失（focal vs BCE）。FT10Fstack 温度/阈值为其自身 val 校准（focal 读出分数分布不同）。

## 3. 主端点与 pass（六条）
- Δ_FT10Fstack−FTv15 逐序列配对 CI（2000 draws，种子 5901）；次要 Δ_FT10Fstack−v8（5902）。
- pass：FT10Fstack mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FT10Fstack precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现）。
- pass=TRUE→v16（focal K10+堆叠 DP）刷分成功·focal 读出 cleaner 确证；pass=FALSE→诚实阴性 S26，v15 保持（若 focal K10 不优于 BCE K10，说明 focal 增益依赖 K20 大池的硬负例数量）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝；训练 val 早停曲线落盘。
- 远端 `results/P2_59_focal_k10_stack/` → 本地 `补证_P2_20261125/results/P2_59_focal_k10_stack/`；29874 GPU；~20-40min（focal K10 训练 3 种子+复用 v15 ckpt 推理+w_base 校准 DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_59_report.py`（ARMS FT10Fstack/FTv15、delta_FT10Fstack_FTv15/delta_FT10Fstack_v8、CI_SEEDS 5901/5902、w_base per-arm 校准 freeze、池签名、ckpt sha、stacking-aware 预测一致性、六闸重算）。