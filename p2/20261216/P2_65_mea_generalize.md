# T-P2.65 G5 预注册：跨数据集有界原理性提升（机制锚定）

## 动机（回扣主题）
测评发现的因果杠杆 = **互补/堆叠先验**（GC 缩放序列依赖堆叠 bonus）是跨模型（P2.42 层A 4/4）、跨数据集（层B ArchiveII/testsetB +0.05）可迁移的拒假机制。G2 显示热力学 RNAfold 在独立跨域（Rfam/PDB/ArchiveII）很强（0.68–0.85），我方零样本未必能超。G5 不 grind 投机杠杆（bpRNA well-motivated 已穷尽 P2.41–64），而是检验**一个机制锚定的读出改进是否跨数据集一致提升**。

## 候选改进（预注册，先冻结后测）
**MEA 期望精度读出 vs 当前 MFE-式最大权 DP**：当前 stacking_nussinov 求最大权非交叉匹配（MFE 类比）；MEA（maximum expected accuracy）用配对概率期望优化，理论上更贴 pair-F1。用冻结头 raw 分配对概率（sigmoid(raw/temperature)），MEA-DP 解码 + 同一 GC 堆叠先验。
- 假设 H1：MEA 读出在独立跨域（ArchiveII/Rfam/PDB）平均 pair-F1 ≥ MFE-DP + 0.01，且 3/3 种子方向一致。
- 对照：G3 v16（MFE-DP+堆叠）为零样本基线；MEA 臂仅换读出，头/池/校准/堆叠权重全冻结（不重训不重校准）。

## 判据（六闸，继承 P2.58 纪律）
1. 主端点：MEA 跨独立数据集平均 ΔF1 ≥ +0.01（实用边际）。
2. 配对 bootstrap CI（2000 draws）下界 > 0（按数据集配对）。
3. 种子胜 ≥ 2/3（每数据集）。
4. precision/recall 不劣化超 0.02。
5. freeze-before-test：每数据集每臂每种子一次。
6. 独立校验器重算 0 失败。
**阴性诚实登记**：若 MEA 不升或跨数据集不一致，pass=false，保持 v16 峰值，不夸大。

## 边界
- 零样本约束不可破：不在目标集重训/重校准。MEA 概率温度用 bpRNA val 冻结值。
- 若 G3 显示我方已超 RNAfold 的数据集，G5 仅锦上添花；若不及，G5 是缩小差距的尝试，**不承诺一定超专用模型**。
- 范式级提升（更丰富 context-aware scorer / 更多训练数据）超出 G5 有界范围，登记为未来工作。

## 状态
预注册冻结待 G3 零样本基线产出后执行（GPU 排队）。脚本待写 p2_65_mea_decode.py（复用 p25/p26/p58 + MEA-DP）。