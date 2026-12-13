# P2.54 预注册：真实 Turner 2004 堆叠自由能（刷分杠杆⑬，v16 候选）

状态：**已冻结（2026-12-14）**。授权依据：用户"不断刷高求解器分数"+"重点实现"+"围绕测评发现的规律机制"。
缘起：P2.50 GC 缩放堆叠（v15）范式突破成功（0.6588），但 GC 含量只是堆叠稳定性的粗代理。P2.51 手工"Turner-inspired"16 步表阴性（权重不准确）。本卡改用**权威 Turner 2004 最近邻堆叠自由能**（ViennaRNA rna_turner2004.par `# stack` 表，已存 `prereg/turner2004_stack.par` 带来源），按 (闭合配对类型, 内层配对类型) 索引——正是本堆叠 bonus 的几何——以真实热力学替代 GC 代理，检验更准确螺旋稳定先验是否继续升分。

## 1. 机制假设
- H_turner：真实堆叠 ΔG°37 比 GC 计数更准确刻画螺旋稳定性（区分 CG/GC vs GC/CG、GU 摆动、去稳定堆叠）。stability=−ΔG（越负越稳定→bonus 越高；部分堆叠 ΔG>0 去稳定→负 bonus 惩罚）→更准螺旋选择→升 F1 跨越 +1pp 边际。
- 回扣：GC 缩放序列依赖堆叠是测评发现的范式突破机制（P2.50）；本卡是该机制的**热力学精度深化**（真实参数替代粗代理），直接回应 P2.51"近似权重未捕捉真实热力学"的失败诊断。与 P2.53（GC 代理参数校准）互补：P2.53 调代理、P2.54 换真实参数。

## 2. 冻结设计
- 复用 P2.43 三个 v14 ckpt（top-4，sha 校验）；K10 固定老师池；v14 温度/阈值 per-seed 复用。
- **Turner stacking-aware Nussinov**：stack_bonus[i,j] = w_base × (−STACK[outer_type][inner_type]/100)；outer_type=pair_type(ids[i],ids[j])、inner_type=pair_type(ids[i+1],ids[j-1])；pair_type：(C,G)→CG=0,(G,C)→GC=1,(G,U)→GU=2,(U,G)→UG=3,(A,U)→AU=4,(U,A)→UA=5,其他→NN=6。配对 (i,j) 且内层配对 (i+1,j-1) 且 ids[j-1]∈COMP[ids[i+1]] 时施加（与 P2.50 同门控，唯一差异是 bonus 值）。
- STACK 表（0.01 kcal/mol）冻结于 `prereg/turner2004_stack.par`（sha 校验入 provenance）。
- 2 臂 ×3 种子 {2701,2702,2703}：**FTv15**＝v15 复现（GC 缩放，w_base 网格 {0,0.25,0.5,1.0,2.0} val 校准）vs **FTturner**（真实 Turner 堆叠，同 w_base 网格 val 校准）。
- 选择键 (val_f1, val_precision) 严格大于才更新；freeze 后 test 一次；非交叉 DP；summary 已存在拒绝重跑。

## 3. 主端点与 pass（六条）
- Δ_FTturner−FTv15 逐序列配对 CI（2000 draws，种子 5401）；次要 Δ_FTturner−v8（5402）。
- pass：FTturner mean F1 ≥ FTv15+0.01；Δ CI 下界>0；FTturner precision/recall ≥ FTv15−0.02；种子胜≥2/3；FTv15 mean∈[0.6488,0.6688]（v15 复现）。
- pass=TRUE→v16（真实 Turner 堆叠 DP）刷分成功·热力学精度深化；pass=FALSE→诚实阴性 S21，v15 保持（若真实 Turner 不优于 GC 代理，说明模型打分已编码大部分热力学，粗代理作为正则已足够）。

## 4. fail-closed / 产物 / 边界 / 算力
- encoder/ckpt sha 校验；CPU 拒绝；freeze 后 test 一次；smoke 小合成走完整管线+重跑拒绝；STACK 表 sha 入 provenance。
- 远端 `results/P2_54_turner_stack/` → 本地 `补证_P2_20261125/results/P2_54_turner_stack/`；29874 GPU；~10-20min（复用 ckpt 推理+Turner stacking DP）。
- 限冻结 650M_s17 + bpRNA test150；test150 held-out 验泛化；非通用结构预测 SOTA。
- 独立校验 `p2_54_report.py`（ARMS FTturner/FTv15、delta_FTturner_FTv15/delta_FTturner_v8、CI_SEEDS 5401/5402、w_base 校准 freeze、池签名、ckpt sha、STACK 表 sha、stacking-aware 预测一致性、六闸重算）。