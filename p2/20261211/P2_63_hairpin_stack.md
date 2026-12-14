# P2.63 预注册：发夹环惩罚 × focal K20 × 堆叠（环热力学先验，刷分杠杆㉒·决策结构先验深化，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：focal γ2 K20+堆叠=0.6641 新绝对最高（P2.58）。堆叠先验捕获螺旋稳定（相邻配对），但**环（loop）热力学成本**是另一独立物理项：发夹环（hairpin）闭合需付出 destabilizing 代价（Turner 环惩罚，短环尤甚）。当前 DP 无环惩罚。本卡加**发夹环长度依赖惩罚**（闭合发夹时按环长扣减），偏好长螺旋/拒绝短假发夹→升 precision/F1 beyond 0.6641。复用 P2.45 FT20F ckpt（无重训），仅 DP 加环惩罚。

## 1. 机制假设
- H_hairpin：发夹环闭合有 destabilizing 热力学成本（Turner：短环 L3-8 成本 ~5-6 kcal/mol，长环对数增长）。当前 DP 无环惩罚，可能闭合过多短假发夹。加环长依赖惩罚→拒绝短假发夹、偏好长螺旋→precision↑→升 F1 beyond 0.6641。
- 回扣：堆叠先验（螺旋稳定，P2.50）与环惩罚（环成本）是 RNA 热力学两独立项；本卡是决策结构先验的**环项深化**（与堆叠正交），直接回扣"决策层物理先验是有效杠杆"。

## 2. 冻结设计
- **FT20Fstack**＝focal γ2 K20+堆叠复现（P2.45 FT20F ckpt + K20 池 + GC 堆叠，w_base∈{0,0.25,0.5,1,2} K20 val 校准 + P2.45 FT20F 温度/阈值）＝P2.58 复现（无环惩罚）。
- **FT20Fhp**＝同 ckpt/池/堆叠 + **发夹环惩罚**：stacking_nussinov 跟踪 npairs[i,j]（区域最优结构配对数）；当配对 (i,j) 闭合发夹（npairs[i+1,j-1]==0）时扣减 w_loop×hairpin_cost(L=j-i-1)；hairpin_cost：L<3 不允许（min_loop=3），L∈[3,9] 用 Turner 近似表 {3:5.4,4:5.6,5:5.7,6:5.4,7:5.9,8:5.5,9:6.4}，L>9 用 6.4+1.75×ln(L/9)；w_loop∈{0,0.1,0.25,0.5,1.0} K20 val 校准（与 w_base 联合）。
- 2 臂 ×3 种子 {2701,2702,2703}；选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。
- 两臂同 ckpt/池/堆叠/校准；唯一差异是发夹环惩罚（w_loop>0 vs 无）。

## 3. 主端点与 pass（六条）
- Δ_FT20Fhp−FT20Fstack 逐序列配对 CI（2000 draws，种子 6301）；次要 Δ_FT20Fhp−v8（6302）。
- pass：FT20Fhp mean F1 ≥ FT20Fstack+0.01；Δ CI 下界>0；FT20Fhp precision/recall ≥ FT20Fstack−0.02；种子胜≥2/3；FT20Fstack mean∈[0.6541,0.6741]（P2.58 复现 0.6641±0.01）。
- pass=TRUE→v16（环惩罚+focal K20+堆叠 DP）刷分成功·环热力学先验深化；pass=FALSE→诚实阴性 S30，focal γ2 K20+堆叠（0.6641）保持新绝对峰值（若环惩罚不优于无，说明模型打分已编码环成本或短假发夹非主瓶颈）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝。
- 远端 `results/P2_63_hairpin_stack/` → 本地 `补证_P2_20261125/results/P2_63_hairpin_stack/`；29874 GPU；~15-30min（复用 ckpt 推理+环惩罚 DP+w_loop/w_base 校准）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_63_report.py`（ARMS FT20Fhp/FT20Fstack、delta_FT20Fhp_FT20Fstack/delta_FT20Fhp_v8、CI_SEEDS 6301/6302、w_loop/w_base per-arm 校准 freeze、池签名、ckpt sha、环惩罚 DP 预测一致性、六闸重算）。