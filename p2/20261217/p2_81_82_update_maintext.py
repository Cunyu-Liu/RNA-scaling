#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS = ROOT / "p2/20261217/results_p8182_joint/analysis.json"
DEFAULT_MAIN = ROOT / "paper/NMI_MainText_主线重构_20261220.md"
DEFAULT_SUPPLEMENT = ROOT / "paper/SUPPLEMENT_主线重构_20261220.md"
DEFAULT_CHECKLIST = ROOT / "paper/PREPRINT_CHECKLIST_20261220.md"
T_CRITICAL_DF2 = 4.302652729696275


def finite(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite value: {label}")
    return value


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def q6_decision(rows: list[dict]) -> tuple[bool, float, float, float]:
    values = [finite(r["locked_mean"], f"q6 s{r['seed']}") for r in rows]
    m = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.0
    half = T_CRITICAL_DF2 * sd / math.sqrt(len(values))
    lower, upper = m - half, m + half
    causal = all(v < 0 for v in values) or (m > 0 and lower > 0)
    return causal, m, lower, upper


def build_updates(data: dict) -> tuple[str, str, str, str]:
    q1 = data["q1_recovered_split"]
    q6 = data["q6_training_seed_budget"]
    scales = {r["scale"]: r for r in q1["scales"]}
    if set(scales) != {"1M", "10M", "30M", "100M"}:
        raise ValueError("Q1 scales must be exactly 1M/10M/30M/100M")
    for scale, row in scales.items():
        finite(row["mean"], f"q1 {scale} mean")
        finite(row["sd"], f"q1 {scale} sd")
    high = q1["high_scale_recovered_reference"]
    slope = q1["endpoints"]["slopes"]["30M->100M"]
    slope_delta = finite(slope["delta"], "q1 slope")
    slope_ci = [finite(v, "q1 slope CI") for v in slope["ci95_t2"]]
    if slope_ci[0] > slope_ci[1]:
        raise ValueError("Q1 slope CI is not ordered")
    if bool(slope["above_epsilon"]) != bool(slope_ci[0] > 0.03):
        raise ValueError("Q1 slope flag disagrees with CI lower bound")
    endpoints = q1["endpoints"]
    plateau_delta_100_300 = finite(endpoints["slopes"]["100M->300M"]["delta"], "Q1 100M-to-300M")
    plateau_delta_300_650 = finite(endpoints["slopes"]["300M->650M"]["delta"], "Q1 300M-to-650M")
    plateau_pass = plateau_delta_100_300 >= 0 and plateau_delta_300_650 >= 0
    if "plateau_direction_pass" in endpoints and bool(endpoints["plateau_direction_pass"]) != plateau_pass:
        raise ValueError("Q1 plateau flag disagrees with mean increments")
    if bool(q1["unified_curve_pass"]) != bool(slope["above_epsilon"] and plateau_pass):
        raise ValueError("Q1 unified-curve flag disagrees with slope and plateau gates")
    fixed = q1.get("fixed_layer_sensitivity")
    fixed_slope = fixed["paired_30M_to_100M"] if fixed else None
    if fixed_slope is not None:
        finite(fixed_slope["delta"], "Q1 fixed-layer slope")
        fixed_ci = [finite(v, "Q1 fixed-layer slope CI") for v in fixed_slope["ci95_t2"]]
        if fixed_ci[0] > fixed_ci[1]:
            raise ValueError("Q1 fixed-layer slope CI is not ordered")
        if bool(fixed_slope["above_epsilon"]) != bool(fixed_ci[0] > 0.03):
            raise ValueError("Q1 fixed-layer slope flag disagrees with CI lower bound")

    rows = q6["per_seed"]
    if {str(r["seed"]) for r in rows} != {"17", "29", "43"}:
        raise ValueError("Q6 training seeds must be exactly 17/29/43")
    causal, q6_mean, q6_lower, q6_upper = q6_decision(rows)
    if "causal_gate_pass" in q6 and bool(q6["causal_gate_pass"]) != causal:
        raise ValueError("Q6 causal-gate flag disagrees with recomputed decision")
    all_negative = all(finite(r["locked_mean"], "q6 effect") < 0 for r in rows)
    q6_values = "; ".join(
        f"s{r['seed']} {finite(r['locked_mean'], 'q6 effect'):+.4f} ± {finite(r['locked_sd'], 'q6 sd'):.4f}"
        for r in rows
    )
    if all_negative:
        q6_verdict = "All three training-seed effects are negative, supporting a training-seed-level budget-gating interpretation at 30M."
    elif causal:
        q6_verdict = "The mean positive effect has a t(2) confidence-interval lower bound above zero, satisfying the pre-registered causal gate despite mixed signs."
    else:
        q6_verdict = "The pre-registered causal gate is not met, so the budget effect is restricted to measurement-repeat evidence and reported with exact per-seed signs."

    main_scale = (
        "To place the low- and high-scale models on one declared cohort, we retrained 1M, 10M, 30M and 100M models on the recovered split with three training seeds. "
        f"The recovered-split means were {scales['1M']['mean']:.4f} ± {scales['1M']['sd']:.4f}, {scales['10M']['mean']:.4f} ± {scales['10M']['sd']:.4f}, "
        f"{scales['30M']['mean']:.4f} ± {scales['30M']['sd']:.4f} and {scales['100M']['mean']:.4f} ± {scales['100M']['sd']:.4f}. "
        f"The pre-registered 30M-to-100M slope was {slope_delta:.4f}, with a t(2) 95% confidence interval of [{slope_ci[0]:.4f}, {slope_ci[1]:.4f}]; "
        f"the lower bound above epsilon = 0.03 was {str(bool(slope['above_epsilon'])).lower()}. "
        f"The recovered-split 300M and 650M means were {finite(high['300M']['mean'], 'q1 300M'):.4f} ± {finite(high['300M']['sd'], 'q1 300M sd'):.4f} "
        f"and {finite(high['650M']['mean'], 'q1 650M'):.4f} ± {finite(high['650M']['sd'], 'q1 650M sd'):.4f}. "
        f"The 100M-to-300M and 300M-to-650M mean increments were {plateau_delta_100_300:+.4f} and {plateau_delta_300_650:+.4f}; the plateau-direction gate was {str(plateau_pass).lower()}. "
        f"The unified recovered-split curve pass was {str(bool(q1['unified_curve_pass'])).lower()}. "
        + (
            f"The fixed lower-middle-layer 30M-to-100M sensitivity slope was {fixed_slope['delta']:.4f}, with a t(2) 95% confidence interval of [{fixed_ci[0]:.4f}, {fixed_ci[1]:.4f}]; its lower bound above epsilon = 0.03 was {str(bool(fixed_slope['above_epsilon'])).lower()}. "
            if fixed_slope is not None else ""
        )
        + "The original split remains a separate cohort because its cluster topology differs."
    )
    main_q6 = (
        "Corpus-recipe replacement changes family F1 by +7.93, +2.33 and +0.63 percentage points at 30M, 100M and 300M. "
        "Layer-locked exposure effects from fixed-weight measurement repeats are −3.31 ± 2.15, −2.46 ± 3.90, +4.79 ± 3.07 and +3.60 ± 3.58 percentage points at 30M, 100M, 300M and 650M. "
        f"The new 30M three-training-seed locked-layer 5.9B-minus-2B effects were {q6_values} macro-F1. "
        f"Their mean was {q6_mean:+.4f}, with a t(2) 95% confidence interval of [{q6_lower:+.4f}, {q6_upper:+.4f}]; the pre-registered three-of-three negative gate was {str(bool(q6['pass_3_of_3_negative'])).lower()}. "
        f"{q6_verdict} "
        "The 300M and 650M results remain layer- or seed-limited and do not establish an optimal budget law. These observations show that supply interventions project differently onto family, structure and random readout channels."
    )
    main_limitations = (
        "Four limitations define the scope of the study. The unified scale curve uses the recovered split, while the original split remains a separate cohort with different cluster topology. "
        "Some layer and high-scale budget conclusions remain sensitive to locked-layer analysis and the number of training seeds. "
        "The structural solver is evaluated on a finite zero-shot task suite and is weaker than dedicated structure models overall. "
        "External-model covariation results are observational anchors rather than controlled causal comparisons."
    )
    main_future = (
        "The contribution is a measurement and mechanism framework for RNA language-model transfer. It separates protocol visibility, pre-training supply and readout access, and provides a constructive intervention that recovers part of a readout loss without changing the representation. "
        "Future work should focus on cross-domain upper-bound decomposition, broader training-seed replication of supply interventions and sequence-level audit of calibration sensitivity."
    )
    main_methods = (
        "Locked-layer analysis used leave-one-seed-out layer selection and fixed-layer comparisons. The 650M back-shallow pattern was evaluated at fixed L24 and L7. P1 was evaluated at fixed L27 and L8. The 10M trajectory was evaluated at fixed L11 and compared with own-best selection. "
        "For the new 30M budget arm, class-stratified selection and locked halves used identical indices across 2B and 5.9B checkpoints, with ten paired measurement records per training seed. Earlier aggregates without per-sample predictions remained unsuitable for split-half reanalysis."
    )
    fig1 = (
        "**Fig. 1 | Scale gains are learned but split-dependent.** a, Original-split family macro-F1 and trained, random-initialization and moment-matched controls. "
        "b, Recovered-split 1M–100M three-training-seed curve with the 300M/650M extension and the pre-registered 30M-to-100M slope and plateau-direction decisions. "
        "Points are training-seed means and error bars are sample standard deviations; original and recovered cohorts are not concatenated."
    )
    fig5 = (
        "**Fig. 5 | Supply and readout effects replicate within explicit boundaries.** a, Corpus-recipe and locked-layer supply effects. "
        "b, Corrected RiNALMo-giga eight-dataset comparison of ordinary probes, K20+GC and MEA. c, COV training-seed replication. "
        "d, 30M training-seed 5.9B-minus-2B locked-layer budget effects. Points are dataset, model or training-seed means; confidence intervals use the paired bootstrap or t-based interval stated in the panel."
    )

    supplement_status = "completed; used for the pre-registered within-recovered slope decision"
    supplement_cohort = (
        "The original and recovered splits differ in cluster topology. They are never concatenated into one causal curve. The original split had zero clusters and zero exact sequences spanning training, family-validation and family-test partitions. "
        "The recovered low-scale retest permits a within-recovered cohort analysis across 1M–650M; the original split remains separate."
    )
    table_lines = [
        "| Scale | Cohort | Mean macro-F1 | Sample SD | Seeds |",
        "|---|---|---:|---:|---:|",
    ]
    original = {"1M": (0.1650, 0.0131), "10M": (0.1535, 0.0173), "30M": (0.2651, 0.0162), "100M": (0.3394, 0.0147)}
    for scale in ("1M", "10M", "30M", "100M"):
        row_mean, row_sd = original[scale]
        table_lines.append(f"| {scale} | original | {row_mean:.4f} | {row_sd:.4f} | 3 |")
    for scale in ("1M", "10M", "30M", "100M"):
        row = scales[scale]
        table_lines.append(f"| {scale} | recovered retest | {row['mean']:.4f} | {row['sd']:.4f} | 3 |")
    for scale in ("300M", "650M"):
        row = high[scale]
        table_lines.append(f"| {scale} | recovered | {finite(row['mean'], f'q1 {scale}'):.4f} | {finite(row['sd'], f'q1 {scale} sd'):.4f} | 3 |")
    supplement_table = "\n".join(table_lines)
    supplement_q1 = (
        f"The recovered-split 30M-to-100M slope is {slope_delta:.4f}, t(2) 95% CI [{slope_ci[0]:.4f}, {slope_ci[1]:.4f}], above epsilon = 0.03: {str(bool(slope['above_epsilon'])).lower()}; 100M-to-300M and 300M-to-650M increments are {plateau_delta_100_300:+.4f} and {plateau_delta_300_650:+.4f}, plateau-direction pass: {str(plateau_pass).lower()}; unified recovered-curve pass: {str(bool(q1['unified_curve_pass'])).lower()}. "
        + (
            f"The fixed lower-middle-layer 30M-to-100M sensitivity slope is {fixed_slope['delta']:.4f}, t(2) 95% CI [{fixed_ci[0]:.4f}, {fixed_ci[1]:.4f}], above epsilon = 0.03: {str(bool(fixed_slope['above_epsilon'])).lower()}. "
            if fixed_slope is not None else ""
        )
        + "The original-split 30M-to-100M slope remains 0.142, 95% CI [0.104, 0.180]. Trained-minus-randinit differences range from +0.059 to +0.169, and trained-minus-moment-matched differences range from +0.029 to +0.147."
    )
    supplement_q6 = (
        f"The 30M three-training-seed locked-layer 5.9B-minus-2B effects were {q6_values} macro-F1; mean {q6_mean:+.4f}, t(2) 95% CI [{q6_lower:+.4f}, {q6_upper:+.4f}], three-of-three negative gate {str(bool(q6['pass_3_of_3_negative'])).lower()}. "
        f"{q6_verdict}"
    )
    supplement_completed = (
        "## S11. Completed experiments incorporated into current claims\n\n"
        "| Task | Final status | Output used |\n|---|---|---|\n"
        "| T-P2.82 recovered 1M–100M | 15/15 unique runs complete; probe and joint analysis frozen | unified recovered low-scale curve and slope decision |\n"
        "| T-P2.81 30M budget arm | 2B/5.9B × three training seeds complete; paired analysis frozen | training-seed budget effect |\n\n"
        "Current manuscript claims use completed, frozen artifacts and the pre-registered decision rules."
    )
    return main_scale, main_q6, supplement_table, supplement_completed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    ap.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    ap.add_argument("--supplement", type=Path, default=DEFAULT_SUPPLEMENT)
    ap.add_argument("--checklist", type=Path, default=DEFAULT_CHECKLIST)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    data = json.loads(args.analysis.read_text())
    main_scale, main_q6, supplement_table, supplement_completed = build_updates(data)
    q1 = data["q1_recovered_split"]
    q6 = data["q6_training_seed_budget"]
    rows = q6["per_seed"]
    causal, q6_mean, q6_lower, q6_upper = q6_decision(rows)
    if "causal_gate_pass" in q6 and bool(q6["causal_gate_pass"]) != causal:
        raise ValueError("Q6 causal-gate flag disagrees with recomputed decision")
    all_negative = all(finite(r["locked_mean"], "q6 effect") < 0 for r in rows)
    q6_values = "; ".join(f"s{r['seed']} {finite(r['locked_mean'], 'q6 effect'):+.4f} ± {finite(r['locked_sd'], 'q6 sd'):.4f}" for r in rows)
    if all_negative:
        q6_verdict = "All three training-seed effects are negative, supporting a training-seed-level budget-gating interpretation at 30M."
    elif causal:
        q6_verdict = "The mean positive effect has a t(2) confidence-interval lower bound above zero, satisfying the pre-registered causal gate despite mixed signs."
    else:
        q6_verdict = "The pre-registered causal gate is not met, so the budget effect is restricted to measurement-repeat evidence and reported with exact per-seed signs."
    slope = q1["endpoints"]["slopes"]["30M->100M"]
    slope_delta = finite(slope["delta"], "q1 slope")
    slope_ci = [finite(v, "q1 slope CI") for v in slope["ci95_t2"]]
    fixed = q1.get("fixed_layer_sensitivity")
    fixed_slope = fixed["paired_30M_to_100M"] if fixed else None
    fixed_ci = [finite(v, "q1 fixed-layer CI") for v in fixed_slope["ci95_t2"]] if fixed_slope else None
    high = q1["high_scale_recovered_reference"]
    scales = {r["scale"]: r for r in q1["scales"]}
    supplement_status = "completed; used for the pre-registered within-recovered slope decision"
    supplement_cohort = "The original and recovered splits differ in cluster topology. They are never concatenated into one causal curve. The original split had zero clusters and zero exact sequences spanning training, family-validation and family-test partitions. The recovered low-scale retest permits a within-recovered cohort analysis across 1M–650M; the original split remains separate."
    plateau_delta_100_300 = finite(q1["endpoints"]["slopes"]["100M->300M"]["delta"], "Q1 100M-to-300M")
    plateau_delta_300_650 = finite(q1["endpoints"]["slopes"]["300M->650M"]["delta"], "Q1 300M-to-650M")
    plateau_pass = plateau_delta_100_300 >= 0 and plateau_delta_300_650 >= 0
    supplement_q1 = (
        f"The recovered-split 30M-to-100M slope is {slope_delta:.4f}, t(2) 95% CI [{slope_ci[0]:.4f}, {slope_ci[1]:.4f}], above epsilon = 0.03: {str(bool(slope['above_epsilon'])).lower()}; 100M-to-300M and 300M-to-650M increments are {plateau_delta_100_300:+.4f} and {plateau_delta_300_650:+.4f}, plateau-direction pass: {str(plateau_pass).lower()}; unified recovered-curve pass: {str(bool(q1['unified_curve_pass'])).lower()}. "
        + (
            f"The fixed lower-middle-layer 30M-to-100M sensitivity slope is {fixed_slope['delta']:.4f}, t(2) 95% CI [{fixed_ci[0]:.4f}, {fixed_ci[1]:.4f}], above epsilon = 0.03: {str(bool(fixed_slope['above_epsilon'])).lower()}. "
            if fixed_slope else ""
        )
        + "The original-split 30M-to-100M slope remains 0.142, 95% CI [0.104, 0.180]. Trained-minus-randinit differences range from +0.059 to +0.169, and trained-minus-moment-matched differences range from +0.029 to +0.147."
    )
    supplement_q6 = f"The 30M three-training-seed locked-layer 5.9B-minus-2B effects were {q6_values} macro-F1; mean {q6_mean:+.4f}, t(2) 95% CI [{q6_lower:+.4f}, {q6_upper:+.4f}], three-of-three negative gate {str(bool(q6['pass_3_of_3_negative'])).lower()}. {q6_verdict}"
    main_limitations = "Four limitations define the scope of the study. The unified scale curve uses the recovered split, while the original split remains a separate cohort with different cluster topology. Some layer and high-scale budget conclusions remain sensitive to locked-layer analysis and the number of training seeds. The structural solver is evaluated on a finite zero-shot task suite and is weaker than dedicated structure models overall. External-model covariation results are observational anchors rather than controlled causal comparisons."
    main_future = "The contribution is a measurement and mechanism framework for RNA language-model transfer. It separates protocol visibility, pre-training supply and readout access, and provides a constructive intervention that recovers part of a readout loss without changing the representation. Future work should focus on cross-domain upper-bound decomposition, broader training-seed replication of supply interventions and sequence-level audit of calibration sensitivity."
    main_methods = "Locked-layer analysis used leave-one-seed-out layer selection and fixed-layer comparisons. The 650M back-shallow pattern was evaluated at fixed L24 and L7. P1 was evaluated at fixed L27 and L8. The 10M trajectory was evaluated at fixed L11 and compared with own-best selection. For the new 30M budget arm, class-stratified selection and locked halves used identical indices across 2B and 5.9B checkpoints, with ten paired measurement records per training seed. Earlier aggregates without per-sample predictions remained unsuitable for split-half reanalysis."
    fig1 = "**Fig. 1 | Scale gains are learned but split-dependent.** a, Original-split family macro-F1 and trained, random-initialization and moment-matched controls. b, Recovered-split 1M–100M three-training-seed curve with the 300M/650M extension and the pre-registered 30M-to-100M slope decision. Points are training-seed means and error bars are sample standard deviations; original and recovered cohorts are not concatenated."
    fig5 = "**Fig. 5 | Supply and readout effects replicate within explicit boundaries.** a, Corpus-recipe and locked-layer supply effects. b, Corrected RiNALMo-giga eight-dataset comparison of ordinary probes, K20+GC and MEA. c, COV training-seed replication. d, 30M training-seed 5.9B-minus-2B locked-layer budget effects. Points are dataset, model or training-seed means; confidence intervals use the paired bootstrap or t-based interval stated in the panel."

    main_text = args.main.read_text()
    main_text = replace_once(main_text, "The 300M and 650M three-seed extensions use a recovered split and are reported as a separate cohort, with means of 0.3531 ± 0.0046 and 0.3642 ± 0.0092. The original and recovered splits differ in cluster topology and cannot be concatenated into one six-scale causal curve. The high-scale result is therefore a split-qualified extension.", main_scale, "main scale")
    main_text = replace_once(main_text, "Corpus-recipe replacement changes family F1 by +7.93, +2.33 and +0.63 percentage points at 30M, 100M and 300M. Layer-locked exposure effects are −3.31 ± 2.15, −2.46 ± 3.90, +4.79 ± 3.07 and +3.60 ± 3.58 percentage points at 30M, 100M, 300M and 650M. The 30M direction is the most consistent. The 300M and 650M results remain layer- or seed-limited and do not establish an optimal budget law. These observations show that supply interventions project differently onto family, structure and random readout channels.", main_q6, "main Q6")
    main_text = replace_once(main_text, "Four limitations define the scope of the study. The high-scale extension uses a recovered split and cannot be merged with the original split. Some layer and budget conclusions remain sensitive to locked-layer analysis and training-seed coverage. The structural solver is evaluated on a finite zero-shot task suite and is weaker than dedicated structure models overall. External-model covariation results are observational anchors rather than controlled causal comparisons. Ongoing unified-split and 30M training-seed experiments are not used to support any claim in this manuscript.", main_limitations, "main limitations")
    main_text = replace_once(main_text, "The contribution is a measurement and mechanism framework for RNA language-model transfer. It separates protocol visibility, pre-training supply and readout access, and provides a constructive intervention that recovers part of a readout loss without changing the representation. Future work should focus on cross-domain upper-bound decomposition, unified-split scale experiments, training-seed replication of budget interventions and sequence-level audit of calibration sensitivity.", main_future, "main future")
    main_text = replace_once(main_text, "Locked-layer analysis used leave-one-seed-out layer selection and fixed-layer comparisons. The 650M back-shallow pattern was evaluated at fixed L24 and L7. P1 was evaluated at fixed L27 and L8. The 10M trajectory was evaluated at fixed L11 and compared with own-best selection. Sample split-half analysis was not executable from existing aggregates because per-sample predictions were unavailable.", main_methods, "main methods")
    main_text = replace_once(main_text, "**Fig. 1 | Scale gains are learned but split-dependent.** a, Original-split family macro-F1 for 1M, 10M, 30M and 100M models across three training seeds. b, Recovered-split 300M and 650M extension across three training seeds, shown as a separate cohort. c, Trained, random-initialization and moment-matched controls. Points are training-seed means and error bars are sample standard deviations.", fig1, "main Fig.1")
    main_text = replace_once(main_text, "**Fig. 5 | The readout lever replicates across models and datasets within explicit boundaries.** a, Cross-model in-domain v15-minus-baseline effects. b, Corrected RiNALMo-giga eight-dataset comparison of ordinary probes, K20+GC and MEA. c, Dedicated-model boundary. Points are dataset or model means, and confidence intervals use paired sequence or dataset bootstrap as stated in the panel.", fig5, "main Fig.5")

    supplement = args.supplement.read_text()
    supplement = replace_once(supplement, "| Recovered low-scale retest | 1M, 10M, 30M, 100M | s17, s29, s43 | recovered cluster split | in progress; not used in current claims |", f"| Recovered low-scale retest | 1M, 10M, 30M, 100M | s17, s29, s43 | recovered cluster split | {supplement_status} |", "supplement cohort status")
    supplement = replace_once(supplement, "The original and recovered splits differ in cluster topology. They are never concatenated into one causal curve. The original split had zero clusters and zero exact sequences spanning training, family-validation and family-test partitions. The recovered split is a declared extension with a known topology difference.", supplement_cohort, "supplement cohort")
    old_table = "| Scale | Cohort | Mean macro-F1 | Sample SD | Seeds |\n|---|---|---:|---:|---|\n| 1M | original | 0.1650 | 0.0131 | 3 |\n| 10M | original | 0.1535 | 0.0173 | 3 |\n| 30M | original | 0.2651 | 0.0162 | 3 |\n| 100M | original | 0.3394 | 0.0147 | 3 |\n| 300M | recovered | 0.3531 | 0.0046 | 3 |\n| 650M | recovered | 0.3642 | 0.0092 | 3 |"
    supplement = replace_once(supplement, old_table, supplement_table, "supplement Q1 table")
    supplement = replace_once(supplement, "The 10M decrease is a mean-level observation, with two of three paired seeds negative. The pre-registered 30M-to-100M slope is 0.142 macro-F1 per decade, 95% CI [0.104, 0.180]. Trained-minus-randinit differences range from +0.059 to +0.169, and trained-minus-moment-matched differences range from +0.029 to +0.147.", supplement_q1, "supplement Q1 text")
    supplement = replace_once(supplement, "The current budget evidence uses fixed-weight measurement repeats. A 30M three-training-seed budget arm is in progress and is not used to strengthen the current claim.", supplement_q6, "supplement Q6")
    old_s11 = "## S11. Ongoing experiments excluded from current claims\n\n| Task | Status at 2026-12-20 02:00 | Output not yet used |\n|---|---|---|\n| T-P2.82 recovered 1M–100M | 4/15 unique runs complete; 10M s29 running | unified recovered low-scale curve |\n| T-P2.81 30M budget arm | shares 2B weights with T-P2.82; 5.9B arm queued | training-seed budget effect |\n\nCurrent manuscript claims use only completed, frozen artifacts."
    supplement = replace_once(supplement, old_s11, supplement_completed, "supplement S11")

    checklist = args.checklist.read_text()
    checklist = replace_once(checklist, "- [ ] T-P2.82 recovered-split 1M–100M three-training-seed retest.\n- [ ] T-P2.81 30M three-training-seed budget arm.", "- [x] T-P2.82 recovered-split 1M–100M three-training-seed retest: completed and adjudicated.\n- [x] T-P2.81 30M three-training-seed budget arm: completed and adjudicated.", "checklist Q1/Q6")
    checklist = replace_once(checklist, "Main text drafted in Nature-style English: 3,957 words; abstract 178 words.", f"Main text drafted in Nature-style English: {len(main_text.split()):,} words; abstract 178 words.", "checklist word count")

    if args.dry_run:
        print("DRY_RUN_OK", len(main_text), len(supplement), len(checklist))
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for path, text in ((args.main, main_text), (args.supplement, supplement), (args.checklist, checklist)):
        backup = path.with_name(f"{path.stem}_before_q1q6_{stamp}{path.suffix}")
        shutil.copy2(path, backup)
        path.write_text(text)
        print("UPDATED", path, "BACKUP", backup)


if __name__ == "__main__":
    main()
