from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATASETS = ["archiveii", "testsetb", "rfam_temporal", "bprna_ts0", "pdb_ts1", "pdb_ts2", "pdb_ts3", "pdb_ts_hard"]
MODELS = ["RiNALMo-micro", "RiNALMo-mega", "RiNALMo-giga", "NucleicBERT"]
PROBES = ["S2_bilinear_DP", "naive_pair_MLP"]
ARMS = ["K20+GC+MEA", "K20+GC", "K10+GC"]


def bootstrap_ci(values: list[float], seed: int, draws: int = 2000) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    return [float(np.quantile(arr[idx].mean(axis=1), 0.025)), float(np.quantile(arr[idx].mean(axis=1), 0.975))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    giga = json.loads((args.root / "RiNALMo-giga/summary.json").read_text())["datasets"]
    cross = json.loads((args.root / "crossmodel_test150/summary.json").read_text())["models"]
    result = {"giga": {arm: {} for arm in ARMS}, "crossmodel": {}, "pass": {}}
    for arm in ARMS:
        for probe in PROBES:
            deltas = [giga[d][arm][probe]["delta"] for d in DATASETS]
            ci = bootstrap_ci(deltas, 7801 + PROBES.index(probe))
            wins = int(sum(x > 0 for x in deltas))
            result["giga"][arm][probe] = {"per_dataset_delta": dict(zip(DATASETS, deltas)),
                                           "wins": wins, "macro_delta": float(np.mean(deltas)),
                                           "macro_ci95": ci, "pass": bool(wins >= 7 and ci[0] > 0)}
    for probe in PROBES:
        per_model = {}
        for model in MODELS:
            c = cross[model]["v10_frozen"][probe]
            per_model[model] = {"delta": c["delta"], "ci95": c["ci95"], "pass": bool(c["ci95"][0] > 0)}
        result["crossmodel"][probe] = {"per_model": per_model,
                                        "n_pass": sum(v["pass"] for v in per_model.values()),
                                        "pass": all(v["pass"] for v in per_model.values())}
    result["pass"]["giga_primary_all"] = all(result["giga"]["K20+GC+MEA"][p]["pass"] for p in PROBES)
    result["pass"]["giga_secondary_K20_all"] = all(result["giga"]["K20+GC"][p]["pass"] for p in PROBES)
    result["pass"]["giga_secondary_K10_all"] = all(result["giga"]["K10+GC"][p]["pass"] for p in PROBES)
    result["pass"]["crossmodel_all"] = all(result["crossmodel"][p]["pass"] for p in PROBES)
    result["pass"]["overall_primary"] = result["pass"]["giga_primary_all"] and result["pass"]["crossmodel_all"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=1) + "\n")
    with (args.out / "numbers.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["scope", "arm", "probe", "item", "value"])
        for arm in ARMS:
            for probe in PROBES:
                r = result["giga"][arm][probe]
                writer.writerow(["giga", arm, probe, "wins", r["wins"]])
                writer.writerow(["giga", arm, probe, "macro_delta", r["macro_delta"]])
                writer.writerow(["giga", arm, probe, "macro_ci_low", r["macro_ci95"][0]])
                writer.writerow(["giga", arm, probe, "macro_ci_high", r["macro_ci95"][1]])
        for probe in PROBES:
            writer.writerow(["crossmodel", "v10_frozen", probe, "n_pass", result["crossmodel"][probe]["n_pass"]])
    lines = ["# T-P2.78 ordinary probes vs solvers", "", "Primary arm is K20+GC+MEA; K20+GC and K10+GC are pre-specified secondary arms.", ""]
    for arm in ARMS:
        lines += [f"## Giga {arm} vs ordinary probes", "", "| Probe | Wins/8 | Macro Δ | 95% CI | Pass |", "|---|---:|---:|---|---|"]
        for probe in PROBES:
            r = result["giga"][arm][probe]
            lines.append(f"| {probe} | {r['wins']}/8 | {r['macro_delta']:+.4f} | [{r['macro_ci95'][0]:+.4f},{r['macro_ci95'][1]:+.4f}] | {r['pass']} |")
        lines.append("")
    lines += ["## Cross-model v10_frozen vs ordinary probes", "", "| Probe | Models passing | Pass |", "|---|---:|---|"]
    for probe in PROBES:
        r = result["crossmodel"][probe]
        lines.append(f"| {probe} | {r['n_pass']}/4 | {r['pass']} |")
    lines += ["", f"Overall primary pass: {result['pass']['overall_primary']}"]
    (args.out / "report.md").write_text("\n".join(lines) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3), sharey=True)
    for ax, arm in zip(axes, ["K20+GC+MEA", "K20+GC"]):
        x = np.arange(len(DATASETS)); width = 0.36
        for j, (probe, color) in enumerate(zip(PROBES, ["#0F4D92", "#42949E"])):
            vals = [giga[d][arm][probe]["delta"] for d in DATASETS]
            lows = [giga[d][arm][probe]["ci95"][0] for d in DATASETS]
            highs = [giga[d][arm][probe]["ci95"][1] for d in DATASETS]
            yerr = np.array([[v - lo for v, lo in zip(vals, lows)], [hi - v for v, hi in zip(vals, highs)]])
            ax.bar(x + (j - 0.5) * width, vals, width, color=color, edgecolor="white", linewidth=0.6,
                   label=probe, yerr=yerr, capsize=2)
        ax.axhline(0, color="#767676", linewidth=0.8)
        ax.set_xticks(x, DATASETS, rotation=25, ha="right")
        ax.set_title(arm, loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("solver − ordinary probe pair-F1")
    fig.suptitle("Fixed giga: primary MEA arm fails; secondary K20+GC exceeds both ordinary probes", x=0.06, ha="left", fontsize=13, fontweight="bold", color="#0F4D92")
    fig.tight_layout()
    fig.savefig(args.out / "probe_solver_delta.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out / "probe_solver_delta.pdf", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(result["pass"], indent=1))


if __name__ == "__main__":
    main()
