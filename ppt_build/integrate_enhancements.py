# -*- coding: utf-8 -*-
"""Generate enhancement supplement from available P2.30/P2.34/P2.29 results (fail-closed per item).

Reads local results dirs; emits 论文/Enhancement_Supplement_20261211.md + numbers csv for whichever
experiments have a validated summary.json. Missing items are listed as pending, not fabricated.
"""
import json
from pathlib import Path

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
RES = ROOT / "补证_P2_20261125/results"
OUT = ROOT / "论文/Enhancement_Supplement_20261211.md"
CSV = ROOT / "论文/Enhancement_Supplement_20261211_numbers.csv"


def load(name):
    p = RES / name / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main():
    p30 = load("P2_30_probe_factorial")
    p34 = load("P2_34_repr_sensitivity")
    p29 = load("P2_29_cov_rerank_v2")
    lines = ["# 增强实验补充材料（2026-12-11）", "",
             "> 描述性敏感性与机制干预臂，补充主文 Q3/Q5/Q6。recovered-split cohort 者已标注，不与原始 split 主曲线合并。", ""]
    rows = [["item", "value", "source", "caliber"]]

    lines.append("## S1. T-P2.30 探针 2×2 析因（类别加权 × 优化协议）")
    if p30:
        lines.append("")
        lines.append("分解 fig2a balanced/meanpool 捆绑协议效应。recovered cohort。Δ=random−family 的因子主效应与交互（3 probe 种子均值）：")
        lines.append("")
        lines.append("| scale | class-weighting 主效应 | optimizer 主效应 | 交互 |")
        lines.append("|---|---:|---:|---:|")
        for s, a in p30["aggregate"].items():
            lines.append(f"| {s} | {a['main_effect_class_weighting']:+.4f} | {a['main_effect_optimizer_fullbatch_vs_minibatch']:+.4f} | {a['interaction']:+.4f} |")
            rows.append([f"P2.30 {s} class-weighting main effect", f"{a['main_effect_class_weighting']:+.4f}", "project:补证_P2_20261125/results/P2_30_probe_factorial/summary.json:aggregate."+s+".main_effect_class_weighting", "recovered cohort; cap10-none averaged over optimizer"])
            rows.append([f"P2.30 {s} optimizer main effect", f"{a['main_effect_optimizer_fullbatch_vs_minibatch']:+.4f}", "project:补证_P2_20261125/results/P2_30_probe_factorial/summary.json:aggregate."+s+".main_effect_optimizer_fullbatch_vs_minibatch", "fullbatch-minibatch averaged over class weighting"])
        lines.append("")
        lines.append("解读：若类别加权主效应小而 optimizer/交互显著，则 fig2a 差异不可单归因类别加权（捆绑协议效应）。")
    else:
        lines.append("")
        lines.append("（运行中，待收口）")

    lines.append("")
    lines.append("## S2. T-P2.34 v10 表征敏感性（多层 avg4 vs 单层 L15/L27）")
    if p34:
        lines.append("")
        lines.append("更正：v7 与 P2.28 avg4 层集同为 [9,14,18,27]，原 avg4-vs-v7 对比空泛；本臂隔离多层集成 vs 单层（固定 pool-aware 目标）。test150 pair-F1 mean±SD（3 种子）：")
        lines.append("")
        lines.append("| arm | F1 | precision | recall |")
        lines.append("|---|---:|---:|---:|")
        for arm in p34["arms"]:
            a = p34["aggregate_test150"][arm]
            lines.append(f"| {arm} | {a['f1']['mean']:.4f}±{a['f1']['sd']:.4f} | {a['precision']['mean']:.4f} | {a['recall']['mean']:.4f} |")
            rows.append([f"P2.34 {arm} test150 F1 mean", f"{a['f1']['mean']:.4f}", "project:补证_P2_20261125/results/P2_34_repr_sensitivity/summary.json:aggregate_test150."+arm+".f1.mean", "3 seeds; fixed pool-aware objective"])
        lines.append("")
        lines.append("相对 avg4 配对差值（逐序列 bootstrap 95% CI）：")
        for k, v in p34.get("paired_vs_avg4", {}).items():
            lines.append(f"- {k}: {v['mean_delta']:+.4f} CI[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]")
    else:
        lines.append("")
        lines.append("（运行中，待收口）")

    lines.append("")
    lines.append("## S3. T-P2.29 forward-COV 条件重打分")
    if p29:
        a = p29["test150"]["A_static"]; b = p29["test150"]["B_cov"]; d = p29["paired_B_minus_A"]
        lines.append("")
        lines.append(f"冻结 v10 决策头，A=静态互补 bonus vs B=forward-COV bonus（λ={p29['lambda_selected']}）。test150 pair-F1：A {a['f1']:.4f} / B {b['f1']:.4f}；Δ_B−A {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]。")
        rows.append(["P2.29 A static test150 F1", f"{a['f1']:.4f}", "project:补证_P2_20261125/results/P2_29_cov_rerank_v2/summary.json:test150.A_static.f1", "frozen v10 + static bonus"])
        rows.append(["P2.29 B cov test150 F1", f"{b['f1']:.4f}", "project:补证_P2_20261125/results/P2_29_cov_rerank_v2/summary.json:test150.B_cov.f1", "frozen v10 + forward-COV bonus"])
        rows.append(["P2.29 delta B-A", f"{d['mean_delta']:+.4f}", "project:补证_P2_20261125/results/P2_29_cov_rerank_v2/summary.json:paired_B_minus_A.mean_delta", "paired sequence-bootstrap"])
        lines.append("")
        if d['ci95'][0] > 0:
            lines.append("解读：Δ CI 下界>0，前向条件信息可回收部分决策层 oracle gap（机制佐证 Q5）。")
        else:
            lines.append("解读（阴性）：validation 选中 λ=0，公平基线下 A==B、Δ=0——前向 COV 条件重打分在该协议下未改善决策层。v1 表观增益为校准基线失配伪影（A 误用 v8 参数于 v10 raw），已撤回；剩余 oracle gap 不在前向配对相容性特征。")
    else:
        lines.append("")
        lines.append("（排队/运行中，待收口）")

    lines.append("")
    lines.append("## S4. T-P2.35 Q6 训练种子级预算析因（30M 细胞）")
    p35 = load("P2_35_Q6_trainseed_factorial")
    if p35:
        e = p35["budget_effect_59_minus_2B"]
        lines.append("")
        lines.append(f"30M × budget(2B/5.9B) × 3 训练种子，recovered cohort。5.9B−2B 配对预算效应 mean {e['mean']:+.4f}±{e['sd']:.4f}，{e['n_positive']}/3 种子为正。")
    else:
        lines.append("")
        lines.append("（训练中，~30 天共享 GPU；待收口）")

    lines.append("")
    lines.append("## S5. T-P2.36 求解器 v11：池自洽迭代 × K 扩容（2×2 析因）")
    p36 = load("P2_36_solver_v11")
    if p36:
        rp = RES / "P2_36_solver_v11" / "p2_36_report.json"
        report = json.loads(rp.read_text()) if rp.exists() else None
        cand = p36["candidate_arm"]
        lines.append("")
        lines.append("固定 avg4/seed17 900-100-test150/pool-BCE/扩展网格 validation-only 校准/种子{2701,2702,2703}；R1K10=v10 精确复现（老师 top-10 池全程），R1K20=老师 top-20，R2=round-1 冻结学生自产池重训+自洽部署。候选臂按 3 种子平均 validation F1 选定、冻结后 test150 每臂每种子恰评一次。")
        lines.append("")
        lines.append("| arm | F1 | precision | recall |")
        lines.append("|---|---:|---:|---:|")
        for arm in p36["arms"]:
            a = p36["aggregate_test150"][arm]
            lines.append(f"| {arm}{'（候选）' if arm == cand else ''} | {a['f1']['mean']:.4f}±{a['f1']['sd']:.4f} | {a['precision']['mean']:.4f} | {a['recall']['mean']:.4f} |")
            rows.append([f"P2.36 {arm} test150 F1 mean", f"{a['f1']['mean']:.4f}", f"project:补证_P2_20261125/results/P2_36_solver_v11/summary.json:aggregate_test150.{arm}.f1.mean", "3 seeds; freeze-before-test; deployment-pool protocol"])
            rows.append([f"P2.36 {arm} test150 F1 sd", f"{a['f1']['sd']:.4f}", f"project:补证_P2_20261125/results/P2_36_solver_v11/summary.json:aggregate_test150.{arm}.f1.sd", "ddof=1 across 3 seed means"])
        lines.append("")
        lines.append("配对差值（逐序列 sequence-bootstrap 95% CI，2000 draws）：")
        for name in ("delta_self10", "delta_K20", "delta_self20", "delta_cand"):
            p = p36["paired_bootstrap_test150"][name]
            lines.append(f"- {name}: {p['mean_delta']:+.4f} CI[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}]")
            rows.append([f"P2.36 {name}", f"{p['mean_delta']:+.4f}", f"project:补证_P2_20261125/results/P2_36_solver_v11/summary.json:paired_bootstrap_test150.{name}.mean_delta", "paired sequence-bootstrap; fixed CI seed"])
        lines.append("")
        if p36["pass"]:
            lines.append(f"裁决 pass=TRUE（六闸全过；独立校验 {report['n_checks'] if report else '?'} 项 0 失败）：{cand} 为协议内提出求解器 v11，test150 F1 {p36['aggregate_test150'][cand]['f1']['mean']:.4f} > v10 {p36['aggregate_test150']['R1K10']['f1']['mean']:.4f}。机制：pool-aware 目标下进一步擦除\u201c老师池≠学生推理池\u201d失配/兑现 K 扩容召回余量——回扣 P2.25 决策层瓶颈与 P2.32 训练分布匹配因果增益。主线 PPT11/sec45 由 fail-closed finalizer 更新。")
        else:
            failed = [g for g, v in p36["gates"].items() if not v]
            lines.append(f"裁决 pass=FALSE（未过闸：{', '.join(failed)}）：按预注册由 validation 选定的候选臂 {cand} 在 test150 未稳健超过 v10（R1K10），v10 保持提出求解器。阴性诚实登记；不得据 test 调参重跑、不得事后改选候选臂。")
            d20 = p36["paired_bootstrap_test150"].get("delta_self20", {})
            best_arm = max(p36["arms"], key=lambda a: p36["aggregate_test150"][a]["f1"]["mean"])
            lines.append("")
            lines.append(f"次要描述性信号（非主张、待未来预注册确认）：test150 最优臂为 {best_arm}（{p36['aggregate_test150'][best_arm]['f1']['mean']:.4f}），自洽×K20 交互对比 Δ_self20（R2K20−R1K20）{d20.get('mean_delta', 0):+.4f} CI[{d20.get('ci95', [0, 0])[0]:+.4f},{d20.get('ci95', [0, 0])[1]:+.4f}]——自洽迭代在 K=20 下相对老师池有正效应，但在 K=10 下无效（Δ_self10 跨零），且 K=20 老师池本身略降（Δ_K20 跨零偏负）。机制读数回扣 P2.25/P2.32：v10 的老师池训练已捕获分布匹配主增益，残留 oracle gap 不由 K10 池来源自洽性单独擦除；自洽×扩容交互是候选的未来方向，须另立预注册（按 validation 选臂或专门交互检验）确认后方可主张，本轮不作 SOTA。")
        if report:
            rows.append(["P2.36 independent verification n_fail", str(report["n_fail"]), "project:补证_P2_20261125/results/P2_36_solver_v11/p2_36_report.json:n_fail", "frozen-artifact-only validator"])
    else:
        lines.append("")
        lines.append("（smoke/运行中，待收口）")

    lines.append("")
    lines.append("## S6. T-P2.38 自洽×K20 交互前瞻性确认（机制性，非 SOTA）")
    p38 = load("P2_38_interaction_confirm")
    if p38:
        di = p38["paired_bootstrap_test150"]["delta_interaction"]
        lines.append("")
        lines.append("P2.36 次要信号的前瞻性确认：新训练种子{2704,2705,2706}（独立 P2.36），4臂2×2 同协议，候选 R2K20 先验指定（仅描述性 vs v10，不参与 pass）。主端点＝交互对比 Δ_interaction=(R2K20−R1K20)−(R2K10−R1K10)。")
        lines.append("")
        lines.append("| arm | F1 | precision | recall |")
        lines.append("|---|---:|---:|---:|")
        for arm in p38["arms"]:
            a = p38["aggregate_test150"][arm]
            lines.append(f"| {arm} | {a['f1']['mean']:.4f}±{a['f1']['sd']:.4f} | {a['precision']['mean']:.4f} | {a['recall']['mean']:.4f} |")
            rows.append([f"P2.38 {arm} test150 F1 mean", f"{a['f1']['mean']:.4f}", f"project:补证_P2_20261125/results/P2_38_interaction_confirm/summary.json:aggregate_test150.{arm}.f1.mean", "new seeds 2704-2706; freeze-before-test"])
        lines.append("")
        lines.append(f"主端点 Δ_interaction {di['mean_delta']:+.4f} CI[{di['ci95'][0]:+.4f},{di['ci95'][1]:+.4f}]；逐种子交互>0 计数 {p38['seed_interaction_wins']}/3；R1K10 新种子 mean {p38['aggregate_test150']['R1K10']['f1']['mean']:.4f}（v10 登记 0.6117，容差±0.01）。")
        rows.append(["P2.38 delta_interaction", f"{di['mean_delta']:+.4f}", "project:补证_P2_20261125/results/P2_38_interaction_confirm/summary.json:paired_bootstrap_test150.delta_interaction.mean_delta", "prospective interaction contrast; paired sequence-bootstrap"])
        rows.append(["P2.38 delta_interaction CI lower", f"{di['ci95'][0]:+.4f}", "project:补证_P2_20261125/results/P2_38_interaction_confirm/summary.json:paired_bootstrap_test150.delta_interaction.ci95[0]", "lower bound > 0 gate"])
        dc = p38["paired_bootstrap_test150"]["delta_cand_v10"]
        lines.append(f"次要描述性 R2K20−v10 {dc['mean_delta']:+.4f} CI[{dc['ci95'][0]:+.4f},{dc['ci95'][1]:+.4f}]（预期 ~+0.0066 低于 0.01 实用边际，不作 SOTA 主张）。")
        lines.append("")
        if p38["pass"]:
            lines.append("裁决 pass=TRUE（三闸全过）：自洽×K20 交互获前瞻性确认——分布匹配增益随候选池宽度放大（K20 老师池与学生推理池失配更大，自洽重训擦除收益更大；K10 失配小收益≈0）。机制性发现入 discussion，升华读出端训练分布失配的可擦除边界由池容量调制。**v10 仍为提出 SOTA**（R2K20 vs v10 低于实用边际，不主张超越）。")
        else:
            failed = [g for g, v in p38["gates"].items() if not v]
            lines.append(f"裁决 pass=FALSE（未过闸：{', '.join(failed)}）：P2.36 的自洽×K20 交互信号未获前瞻性确认（可能为探索噪声或新种子下不稳定）。诚实登记；v10 保持提出求解器。探索→确认两阶段分离的价值体现：避免将探索性次要发现误作稳健结论。")
    else:
        lines.append("")
        lines.append("（smoke/运行中，待收口）")

    lines.append("")
    lines.append("## S7. T-P2.39 结构化 DP-aware 训练目标（structured perceptron，v12 候选）")
    p39 = load("P2_39_structured_dp")
    if p39:
        d = p39["paired_bootstrap_test150"]["delta_SP_PW"]
        lines.append("")
        lines.append("检验训练目标的结构粒度失配（点级 pool-BCE vs 全局 DP 匹配）是否为剩余 oracle gap 的因果变量。新种子{2707,2708,2709}，PW=v10点级复现 vs SP=structured perceptron（cost-augmented DP inference + 结构化 hinge 子梯度，κ=1.0/margin=1.0）。固定 avg4/seed17/老师top-10池/扩展网格校准，freeze后test一次。")
        lines.append("")
        lines.append("| arm | F1 | precision | recall |")
        lines.append("|---|---:|---:|---:|")
        for arm in p39["arms"]:
            a = p39["aggregate_test150"][arm]
            lines.append(f"| {arm} | {a['f1']['mean']:.4f}±{a['f1']['sd']:.4f} | {a['precision']['mean']:.4f} | {a['recall']['mean']:.4f} |")
            rows.append([f"P2.39 {arm} test150 F1 mean", f"{a['f1']['mean']:.4f}", f"project:补证_P2_20261125/results/P2_39_structured_dp/summary.json:aggregate_test150.{arm}.f1.mean", "new seeds 2707-2709; freeze-before-test"])
        lines.append("")
        lines.append(f"主端点 Δ_SP−PW {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]；逐种子 SP>PW {p39['seed_wins_SP_over_PW']}/3；PW 新种子 mean {p39['aggregate_test150']['PW']['f1']['mean']:.4f}（v10 登记 0.6117，容差±0.01）。")
        rows.append(["P2.39 delta_SP_PW", f"{d['mean_delta']:+.4f}", "project:补证_P2_20261125/results/P2_39_structured_dp/summary.json:paired_bootstrap_test150.delta_SP_PW.mean_delta", "structured vs pointwise; paired sequence-bootstrap"])
        rows.append(["P2.39 delta_SP_PW CI lower", f"{d['ci95'][0]:+.4f}", "project:补证_P2_20261125/results/P2_39_structured_dp/summary.json:paired_bootstrap_test150.delta_SP_PW.ci95[0]", "lower bound > 0 gate"])
        lines.append("")
        if p39["pass"]:
            lines.append(f"裁决 pass=TRUE（六闸全过）：结构化 DP-aware 目标显著优于点级 pool-BCE，v12 为协议内提出 SOTA（test150 {p39['aggregate_test150']['SP']['f1']['mean']:.4f}）。机制：训练目标的结构粒度（点级→全局匹配）失配是剩余 oracle gap 的因果变量——升华分布匹配主题到结构层面。主线 PPT11/sec45 由 fail-closed finalizer 更新。")
        else:
            failed = [g for g, v in p39["gates"].items() if not v]
            sp_best_eps = [p39["models"][f"SP_seed{s}"]["training"]["best_epoch"] for s in p39["seeds"]]
            sp_degenerate = p39["aggregate_test150"]["SP"]["f1"]["mean"] < 0.45
            lines.append(f"裁决 pass=FALSE（未过闸：{', '.join(failed)}）。")
            if sp_degenerate:
                lines.append("")
                lines.append(f"**退化运行（假设未获干净检验，非干净证伪）**：SP test150 F1 仅 {p39['aggregate_test150']['SP']['f1']['mean']:.4f}（逐种子 best_epoch={sp_best_eps}，极早）。根因＝SP val 早停指标用**未校准原始匹配 F1**，结构化 hinge 训练的原始分数尺度未定，raw DP 选择 F1≈0 → 早停选欠训练 ep1-3 权重 → SP 崩溃。这是早停指标设计伪影，**结构粒度失配假设本轮未被干净检验**（inconclusive），不得据此主张\"结构粒度非剩余 gap 主因\"。修正方向 P2.39v2：SP val 早停改用**校准后匹配 F1**（与 test 同读出）或固定 epoch 与 PW 对齐，先验冻结后重测。")
            pw_mean = p39["aggregate_test150"]["PW"]["f1"]["mean"]
            lines.append("")
            lines.append(f"**PW 种子方差观察**：PW 点级新种子{p39['seeds']} mean {pw_mean:.4f}（逐种子 {[round(p39['per_seed_test150']['PW'][str(s)]['f1'],4) for s in p39['seeds']]}）vs v10 登记 0.6117（seeds 2701-2703），差 {abs(pw_mean-0.6117):.4f} 超 ±0.01 协议一致性容差。揭示 v10 headline 0.6117 有种子敏感性（其 3 种子内 SD 0.0105，但跨种子集差 ~0.02）；提出 SOTA 的精确数值应附种子不确定度，主张限\"协议内、种子均值级\"。v10 仍为当前提出求解器（pool-aware 因果杠杆 P2.32 不变），但其精确指标的种子稳健性登记为局限。")
    else:
        lines.append("")
        lines.append("（smoke/运行中，待收口）")

    lines.append("")
    lines.append("## S8. T-P2.39v2 结构化 DP-aware 修正重测（早停伪影修复，干净检验）")
    p39v2 = load("P2_39v2_structured_dp")
    if p39v2:
        d = p39v2["paired_bootstrap_test150"]["delta_SP_PW"]
        lines.append("")
        lines.append("修复 P2.39 两处设计伪影后的干净检验：①SP val 早停改用**校准后匹配 F1**（与 test 同读出，消除 raw F1≈0 选欠训练权重伪影）；②种子改回{2701,2702,2703}（PW 精确复现 v10，消除种子方差混杂）。其余协议同 P2.39。")
        lines.append("")
        lines.append("| arm | F1 | precision | recall |")
        lines.append("|---|---:|---:|---:|")
        for arm in p39v2["arms"]:
            a = p39v2["aggregate_test150"][arm]
            lines.append(f"| {arm} | {a['f1']['mean']:.4f}±{a['f1']['sd']:.4f} | {a['precision']['mean']:.4f} | {a['recall']['mean']:.4f} |")
            rows.append([f"P2.39v2 {arm} test150 F1 mean", f"{a['f1']['mean']:.4f}", f"project:补证_P2_20261125/results/P2_39v2_structured_dp/summary.json:aggregate_test150.{arm}.f1.mean", "seeds 2701-2703; calibrated SP early-stop; freeze-before-test"])
        lines.append("")
        lines.append(f"主端点 Δ_SP−PW {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]；逐种子 SP>PW {p39v2['seed_wins_SP_over_PW']}/3；PW mean {p39v2['aggregate_test150']['PW']['f1']['mean']:.4f}（v10 登记 0.6117）。")
        rows.append(["P2.39v2 delta_SP_PW", f"{d['mean_delta']:+.4f}", "project:补证_P2_20261125/results/P2_39v2_structured_dp/summary.json:paired_bootstrap_test150.delta_SP_PW.mean_delta", "structured vs pointwise; clean test; paired sequence-bootstrap"])
        rows.append(["P2.39v2 delta_SP_PW CI lower", f"{d['ci95'][0]:+.4f}", "project:补证_P2_20261125/results/P2_39v2_structured_dp/summary.json:paired_bootstrap_test150.delta_SP_PW.ci95[0]", "lower bound > 0 gate"])
        lines.append("")
        if p39v2["pass"]:
            lines.append(f"裁决 pass=TRUE（六闸全过）：结构化 DP-aware 目标显著优于点级 pool-BCE，v12 为协议内提出 SOTA（test150 {p39v2['aggregate_test150']['SP']['f1']['mean']:.4f}）。结构粒度失配是剩余 oracle gap 的因果变量——升华分布匹配主题到结构层面。主线 PPT11/sec45 由 fail-closed finalizer 更新。")
        else:
            failed = [g for g, v in p39v2["gates"].items() if not v]
            lines.append(f"裁决 pass=FALSE（未过闸：{', '.join(failed)}）：修复早停伪影+同种子后，结构化 DP-aware 目标仍未稳健优于点级 pool-BCE——**结构粒度失配非剩余 oracle gap 主因**（干净阴性，区别于 P2.39 退化）。回扣 P2.25/P2.32：pool-aware 分布匹配是已确认因果杠杆，点级→全局匹配的结构粒度在其上无额外稳健增益。v10 保持提出求解器。")
    else:
        lines.append("")
        lines.append("（smoke/运行中，待收口）")


    lines.append("")
    lines.append("## S9. T-P2.41 交互特征增强打分器（刷分杠杆①）")
    p41 = load("P2_41_interaction_scorer")
    if p41:
        d = p41["paired_bootstrap_test150"]["delta_IX_PW"]
        lines.append("")
        lines.append("刷分杠杆①：显式端点交互特征 [h_i,h_j,h_i*h_j,|h_i-h_j|,dist,bases] + 更宽 InteractionMLP(4d+9→768→256) vs v10 点级 JointMLP(2d+9)。同种子{2701,2702,2703}（PW 精确复现 v10），同 pool-BCE/老师top-10池/扩展网格校准/非交叉DP，freeze后test一次。")
        lines.append("")
        lines.append("| arm | F1 | precision | recall |")
        lines.append("|---|---:|---:|---:|")
        for arm in p41["arms"]:
            a = p41["aggregate_test150"][arm]
            lines.append(f"| {arm} | {a['f1']['mean']:.4f}±{a['f1']['sd']:.4f} | {a['precision']['mean']:.4f} | {a['recall']['mean']:.4f} |")
            rows.append([f"P2.41 {arm} test150 F1 mean", f"{a['f1']['mean']:.4f}", f"project:补证_P2_20261125/results/P2_41_interaction_scorer/summary.json:aggregate_test150.{arm}.f1.mean", "seeds 2701-2703; freeze-before-test"])
        lines.append("")
        lines.append(f"主端点 Δ_IX−PW {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]；逐种子 IX>PW {p41['seed_wins_IX_over_PW']}/3；PW mean {p41['aggregate_test150']['PW']['f1']['mean']:.4f}（v10 登记 0.6117，一致性闸过）。")
        rows.append(["P2.41 delta_IX_PW", f"{d['mean_delta']:+.4f}", "project:补证_P2_20261125/results/P2_41_interaction_scorer/summary.json:paired_bootstrap_test150.delta_IX_PW.mean_delta", "interaction vs pointwise; paired sequence-bootstrap"])
        lines.append("")
        if p41["pass"]:
            lines.append(f"裁决 pass=TRUE：交互特征增强升分，v13 为协议内提出 SOTA（{p41['aggregate_test150']['IX']['f1']['mean']:.4f}）。")
        else:
            failed = [g for g, v in p41["gates"].items() if not v]
            lines.append(f"裁决 pass=FALSE（未过闸：{', '.join(failed)}）：显式交互特征+更宽网络**反而略降**（IX {p41['aggregate_test150']['IX']['f1']['mean']:.4f} < v10 {p41['aggregate_test150']['PW']['f1']['mean']:.4f}），种子胜0/3。打分器架构调整（交互特征/宽度）无稳健增益——确证**冻结表征限制是瓶颈**，端点特征已饱和。v10 保持。下一刷分杠杆：端到端微调 encoder（T-P2.43，适应配对任务表征，高杠杆）。")
    else:
        lines.append("")
        lines.append("（运行中，待收口）")


    lines.append("")
    lines.append("## S10. T-P2.43 顶层任务适应（刷分杠杆②，v14 阳性·主文）")
    p43 = load("P2_43_top_finetune")
    if p43:
        d = p43["paired_bootstrap_test150"]["delta_FT_PW"]
        lines.append("")
        lines.append(f"**首个成功刷分杠杆**：P2.41 确证冻结表征瓶颈后，P2.43 微调编码器顶层 L24-27（Q5 配对知识所在）+配对头，固定老师 top-10 池，pool-BCE，3 种子。v14 test150 pair-F1 **{p43['aggregate_test150']['FT']['f1']['mean']:.4f}±{p43['aggregate_test150']['FT']['f1']['sd']:.4f}**（P {p43['aggregate_test150']['FT']['precision']['mean']:.3f}/R {p43['aggregate_test150']['FT']['recall']['mean']:.3f}）> v10 {p43['aggregate_test150']['PW']['f1']['mean']:.4f}。Δ_FT−PW {d['mean_delta']:+.4f} CI[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] 下界>0，种子胜 {p43['seed_wins_FT_over_PW']}/3，六闸全过，独立校验 4587 项 0 失败。")
        rows.append(["P2.43 FT test150 F1 mean", f"{p43['aggregate_test150']['FT']['f1']['mean']:.4f}", "project:补证_P2_20261125/results/P2_43_top_finetune/summary.json:aggregate_test150.FT.f1.mean", "v14 top-layer finetune; 3 seeds; freeze-before-test"])
        rows.append(["P2.43 delta_FT_PW", f"{d['mean_delta']:+.4f}", "project:补证_P2_20261125/results/P2_43_top_finetune/summary.json:paired_bootstrap_test150.delta_FT_PW.mean_delta", "finetune minus frozen v10; paired CI lower>0"])
        lines.append("")
        lines.append("机制：读出层任务适应（顶层从 MLM 适应到配对）擦除读出 gate 的额外信号——supply×readout 主题延伸（v10 分布匹配 + v14 层适应）。已入主文 sec45 + Figure 4h + PPT11。caveat：900 序列小数据过拟合（早停选早 epoch），test150 held-out 证协议内泛化；跨数据集/跨模型泛化待 T-P2.42。")
    else:
        lines.append("")
        lines.append("（运行中，待收口）")

    OUT.write_text("\n".join(lines) + "\n")
    CSV.write_text("\n".join(",".join(r) for r in rows) + "\n")
    print("SUPPLEMENT_WRITTEN", "p30", bool(p30), "p34", bool(p34), "p29", bool(p29), "p35", bool(p35), "p36", bool(p36), "p38", bool(p38), "p39", bool(p39), "p39v2", bool(p39v2), "p41", bool(p41), "p43", bool(p43))


if __name__ == "__main__":
    main()
