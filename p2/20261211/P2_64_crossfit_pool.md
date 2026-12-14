# P2.64 预注册：cross-fit 候选池去老师混杂 × FT 读出（刷分杠杆㉓，由登记混杂导出）

状态：**设计冻结（2026-12-14），待部署（重 GPU FT，需协调泳道）**。
缘起：总表 §10.5 明确登记混杂——"train 候选池由在同 train900 上训练过的 v7 老师生成，负例分布被老师偏置；修订：cross-fitting（fold 外模型生成 train 池）或独立老师"。v14/v15/v16 的 FT 读出均用 **in-sample v7 train 池**（混杂未除）。cross-fit 池已由 P2.27 v9 产出（candidate_pools.json，fold_of_train=i%3），P2.31 仅用于归因，**未用于 FT 求解器训练**。

## 1. 机制假设（回扣读出判别力机制）
- H_cf：in-sample v7 池的负例是 v7 老师特异性假阳性（老师偏置），读出学会拒"老师的"假配对而非"通用"假配对→泛化受限。cross-fit（fold 外老师生成 train 池）使负例分布去老师偏置→读出学会通用拒干扰→test pair-F1 升。
- 回扣 supply×readout×readout-discrimination：候选池负例分布是读出判别力训练的供给分布；去偏置供给→更泛化判别。与 focal（硬负例加权）正交：focal 改负例**权重**，cross-fit 改负例**来源分布**。

## 2. 冻结设计
- 2 臂×3 种子{2701,2702,2703}，top-4 FT（L24-27）+JointMLP 头，K10 池，val 早停+扩展网格校准，非交叉 DP，freeze 后 test 一次：
  - **FT_insample**＝v14 复现（in-sample v7 train 池，=P2.43 FT）；
  - **FT_crossfit**＝cross-fit train 池（p31.build_crossfit_pools 读 P2_27_solver_v9_v2/candidate_pools.json，fold=i%3 校验）；val/test 池两臂均用冻结 v7 老师（v7 未训 val/test，无混杂）。
- 唯一差异：train 池来源（in-sample v7 vs cross-fit）。其余 FT 协议/头/校准/解码全同。
- 次要臂：FT_crossfit+GC 堆叠（v15 式，w_base val 校准）vs FT_insample+堆叠，检验去偏置供给与决策结构先验是否叠加。

## 3. 主端点与 pass（严格六闸）
- 主端点：Δ_FT_crossfit−FT_insample 逐序列配对 bootstrap CI（种子 6401，2000 draws）；次要 Δ_FT_crossfit−v8（6402）。
- pass：FT_crossfit mean ≥ FT_insample+0.01（实用边际）、ΔCI 下界>0、P/R≥FT_insample−0.02、种子胜≥2/3、FT_insample∈v14 0.6413±0.01 复现、独立校验 0 失败。
- pass→cross-fit 池纳入求解器训练协议（去混杂+升分，方法学严谨性贡献）；fail→诚实登记"老师偏置非该协议 F1 绑定约束"，in-sample 保持。

## 4. fail-closed / 产物 / 边界 / 算力
- 预注册冻结+3 种子+配对 CI+独立校验 p2_64_report.py+freeze 后 test 一次；cross-fit 池 fold 规则 fail-closed 校验。
- 重 GPU FT（top-4 编码器微调，~P2.43 量级），需协调 rna-ft-eval 泳道。远端 results/P2_64_crossfit_pool/ → 本地+29375 同步。
- 边界：限冻结 650M_s17+bpRNA test150；cross-fit 仅去 train 池老师偏置，val/test 池仍 v7（无混杂）；非通用结构预测 SOTA 主张。
- 与 T-P2.42 泛化正交：P2.64 协议内去混杂升分；T-P2.42 跨模型/数据集泛化。