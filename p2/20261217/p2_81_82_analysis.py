from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#0F4D92"; TEAL = "#42949E"; RED = "#B64342"; GREY = "#767676"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q6", type=Path, required=True)
    ap.add_argument("--q1", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    q6 = json.loads(args.q6.read_text())
    q1 = json.loads(args.q1.read_text())
    seeds = ["17", "29", "43"]
    q6_rows = []
    for seed in seeds:
        arm = q6["arms"][f"30M_s{seed}"]
        locked = arm["locked_layer_effect"]
        q6_rows.append({"seed": seed, "locked_mean": locked["mean"], "locked_sd": locked["sd"],
                        "n_positive": locked["n_positive"], "n_pairs": locked["n_pairs"],
                        "best_full_mean": arm["best_full_effect"]["mean"]})
    deltas = [r["locked_mean"] for r in q6_rows]
    q6_mean = float(np.mean(deltas))
    q6_sd = float(np.std(deltas, ddof=1))
    q6_half = 4.302652729696275 * q6_sd / np.sqrt(len(deltas))
    q6_ci = [q6_mean - q6_half, q6_mean + q6_half]
    q6_summary = {"per_seed": q6_rows, "mean": q6_mean, "sd": q6_sd,
                  "mean_ci95_t2": q6_ci,
                  "n_negative": sum(d < 0 for d in deltas), "n_positive": sum(d > 0 for d in deltas),
                  "pass_3_of_3_negative": all(d < 0 for d in deltas),
                  "causal_gate_pass": bool(all(d < 0 for d in deltas) or (q6_mean > 0 and q6_ci[0] > 0))}
    scales = ["1M", "10M", "30M", "100M"]
    q1_rows = []
    for scale in scales:
        r = q1[scale]
        q1_rows.append({"scale": scale, "mean": r["mean"], "sd": r["sd"],
                        "fixed_mean": r.get("fixed_layer", {}).get("mean"),
                        "per_seed": {s: r["per_seed"][f"s{s}"]["f1"] for s in seeds}})
    high = q1["high_scale_recovered_reference"]
    endpoints = q1["endpoints"]
    plateau_pass = bool(endpoints.get("plateau_direction_pass", all(
        endpoints["slopes"][key]["delta"] >= 0 for key in ("100M->300M", "300M->650M")
    )))
    unified_pass = bool(endpoints.get("unified_curve_pass", endpoints["slopes"]["30M->100M"]["above_epsilon"] and plateau_pass))
    q1_summary = {"scales": q1_rows, "high_scale_reference": high,
                  "high_scale_recovered_reference": high, "endpoints": endpoints,
                  "plateau_direction_pass": plateau_pass, "unified_curve_pass": unified_pass,
                  "fixed_layer_sensitivity": q1.get("fixed_layer_sensitivity")}
    result = {"q6_training_seed_budget": q6_summary, "q1_recovered_split": q1_summary}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=1) + "\n")
    with (args.out / "numbers.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["task", "item", "value"])
        for r in q6_rows:
            writer.writerow(["Q6", f"s{r['seed']}_locked_effect", r["locked_mean"]])
        writer.writerow(["Q6", "mean_effect", q6_summary["mean"]])
        writer.writerow(["Q6", "pass_3_of_3_negative", q6_summary["pass_3_of_3_negative"]])
        for r in q1_rows:
            writer.writerow(["Q1", f"{r['scale']}_mean", r["mean"]])
            writer.writerow(["Q1", f"{r['scale']}_sd", r["sd"]])
        writer.writerow(["Q1", "100M_to_300M_delta", q1["endpoints"]["slopes"]["100M->300M"]["delta"]])
        writer.writerow(["Q1", "300M_to_650M_delta", q1["endpoints"]["slopes"]["300M->650M"]["delta"]])
        writer.writerow(["Q1", "plateau_direction_pass", q1_summary["plateau_direction_pass"]])
        writer.writerow(["Q1", "unified_curve_pass", q1_summary["unified_curve_pass"]])
        fixed = q1_summary["fixed_layer_sensitivity"]
        if fixed:
            writer.writerow(["Q1", "fixed_layer_30M_to_100M_slope", fixed["paired_30M_to_100M"]["delta"]])
            writer.writerow(["Q1", "fixed_layer_30M_to_100M_ci_lower", fixed["paired_30M_to_100M"]["ci95_t2"][0]])
            writer.writerow(["Q1", "fixed_layer_30M_to_100M_above_epsilon", fixed["paired_30M_to_100M"]["above_epsilon"]])
    lines = ["# T-P2.81/82 joint analysis", "", "## Q6 30M training-seed budget arm", "",
             "| Seed | Locked 5.9B−2B | SD across 10 pairs | Positive pairs | Best-full effect |", "|---|---:|---:|---:|---:|"]
    for r in q6_rows:
        lines.append(f"| s{r['seed']} | {r['locked_mean']:+.4f} | {r['locked_sd']:.4f} | {r['n_positive']}/{r['n_pairs']} | {r['best_full_mean']:+.4f} |")
    lines += ["", f"Mean locked effect {q6_summary['mean']:+.4f} ± {q6_summary['sd']:.4f}; t(2) 95% CI [{q6_summary['mean_ci95_t2'][0]:+.4f},{q6_summary['mean_ci95_t2'][1]:+.4f}]; 3/3 negative={q6_summary['pass_3_of_3_negative']}; causal gate={q6_summary['causal_gate_pass']}.", "",
              "## Q1 recovered-split 1M–100M", "", "| Scale | Mean F1 | SD |", "|---|---:|---:|"]
    for r in q1_rows:
        lines.append(f"| {r['scale']} | {r['mean']:.4f} | {r['sd']:.4f} |")
    slope = q1["endpoints"]["slopes"]["30M->100M"]
    lines += ["", f"30M→100M slope {slope['delta']:.4f}, t(2) 95% CI [{slope['ci95_t2'][0]:.4f},{slope['ci95_t2'][1]:.4f}], above ε=0.03={slope['above_epsilon']}.",
              f"100M→300M delta {q1['endpoints']['slopes']['100M->300M']['delta']:+.4f}; 300M→650M delta {q1['endpoints']['slopes']['300M->650M']['delta']:+.4f}; plateau direction pass={q1_summary['plateau_direction_pass']}.",
              f"Unified recovered-split curve pass={q1_summary['unified_curve_pass']}."]
    fixed = q1_summary["fixed_layer_sensitivity"]
    if fixed:
        fixed_slope = fixed["paired_30M_to_100M"]
        lines.append(f"Fixed lower-middle-layer 30M→100M slope {fixed_slope['delta']:.4f}, t(2) 95% CI [{fixed_slope['ci95_t2'][0]:.4f},{fixed_slope['ci95_t2'][1]:.4f}], above ε=0.03={fixed_slope['above_epsilon']}.")
    (args.out / "report.md").write_text("\n".join(lines) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(3); vals = [r["locked_mean"] for r in q6_rows]; sds = [r["locked_sd"] for r in q6_rows]
    ax.bar(x, vals, color=[TEAL, TEAL, TEAL], edgecolor="white", linewidth=0.7)
    ax.errorbar(x, vals, yerr=sds, fmt="none", ecolor="#272727", capsize=4)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xticks(x, [f"s{s}" for s in seeds]); ax.set_ylabel("locked 5.9B−2B family macro-F1")
    ax.set_title("Q6 30M training-seed budget effects", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(args.out / "fig_q6_training_seed_budget.png", dpi=300, bbox_inches="tight"); fig.savefig(args.out / "fig_q6_training_seed_budget.pdf", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = scales + ["300M", "650M"]
    means = [r["mean"] for r in q1_rows] + [high["300M"]["mean"], high["650M"]["mean"]]
    sds = [r["sd"] for r in q1_rows] + [high["300M"]["sd"], high["650M"]["sd"]]
    x = np.arange(len(labels))
    ax.errorbar(x, means, yerr=sds, fmt="o", color=BLUE, capsize=4, linewidth=1.4)
    ax.plot(x[:4], means[:4], color=BLUE, linewidth=1.4, label="pre-registered test-selected")
    ax.plot(x[3:], means[3:], color=TEAL, linewidth=1.4, linestyle="--", label="300M/650M extension")
    fixed_means = [r["fixed_mean"] for r in q1_rows]
    if all(value is not None for value in fixed_means):
        ax.scatter(x[:4], fixed_means, marker="s", facecolors="none", edgecolors=RED, s=42, linewidths=1.3, label="fixed lower-middle layer")
    ax.set_xticks(x, labels); ax.set_ylabel("family macro-F1")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("Q1 recovered-split scaling cohort", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(args.out / "fig_q1_recovered_split.png", dpi=300, bbox_inches="tight"); fig.savefig(args.out / "fig_q1_recovered_split.pdf", bbox_inches="tight"); plt.close(fig)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
