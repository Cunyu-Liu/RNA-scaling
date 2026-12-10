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

    OUT.write_text("\n".join(lines) + "\n")
    CSV.write_text("\n".join(",".join(r) for r in rows) + "\n")
    print("SUPPLEMENT_WRITTEN", "p30", bool(p30), "p34", bool(p34), "p29", bool(p29), "p35", bool(p35))


if __name__ == "__main__":
    main()