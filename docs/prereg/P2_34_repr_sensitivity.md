# P2.34 预注册：v10 表征敏感性（多层 avg4 vs 单层 L15/L27）

版本：2026-12-11（冻结）。描述性敏感性臂，**非 SOTA 判决**。

## 背景更正
v7(p2_24) 与 P2.28 avg4 的层集公式相同：`[L//3, L//2, 2L//3, L-1] = [9,14,18,27]`（L=28）。
故"avg4 vs v7 指定层"实为**同一表征**，该差异空泛；v7→v10 的差异在训练目标（mined-neg vs
pool-aware，P2.32 已隔离 +0.0541）与划分（rng.sample vs 确定性 seed17），非表征。真正的表征
问题是**多层集成 vs 单层**，本臂在 v10 的 pool-aware 目标下隔离它（与 P2.28 的 v3−multilayer_L15
消融互补）。

## 固定协议
- 表征：RNA-Sc-650M_s17 冻结，三臂层集 avg4=[9,14,18,27]、l15=[15]、l27=[27]，非 pad token 均值池化。
- 目标：pool-aware pointwise（v9.train_arm objective="pointwise"，full v7 老师 top-10 in-sample 池）。
- 划分：bpRNA seed17 900/100/test150（p28.build_split，签名与 P2.28 provenance 校验）。
- 种子：{2701,2702,2703}；JointMLP(2d+9→512→128→1)，AdamW lr1e-3/wd0.01，MAX_EPOCHS60/patience6/eps1e-5，val 早停。
- 校准：validation-only 扩展温度网格（v9.TEMPERATURES_V2）坐标下降（p31.calibrate_grid）。
- 纪律：三臂×3 种子全部训练+校准冻结写 freeze_manifest 后，test150 每臂每种子恰评一次；summary 已存在拒绝重跑；encoder/split 签名校验；CPU fallback 拒绝。

## 端点
- 各臂 test150 pair-F1/precision/recall 跨种子 mean±SD（ddof=1）。
- 相对 avg4 的逐序列配对 sequence-bootstrap 95% CI（2000 draws）：l15−avg4、l27−avg4。
- 描述性报告多层集成贡献；无 pass/fail SOTA 门。

## 产物
`results/P2_34_repr_sensitivity/`：summary.json、predictions.jsonl、freeze_manifest.json、provenance.json、jointmlp_{arm}_seed{seed}.pt、hidden_cache/。