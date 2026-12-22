"""Draw the scale and depth comparisons in Figures 1 and 3 from archived measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DATA = HERE.parent
SIZES = [1, 10, 30, 100, 300, 650]
BLUE, TEAL, RUST, SLATE = "#24638D", "#007A67", "#A4522A", "#535577"
DARK = "#203947"


def panels(titles):
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 5.65), layout="constrained")
    fig.get_layout_engine().set(w_pad=.09, h_pad=.09, wspace=.06, hspace=.10)
    for letter, title, ax in zip("abcd", titles, axes.flat):
        ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold",
                     fontsize=11.1, color=DARK, pad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#82919A")
        ax.tick_params(colors=DARK, labelsize=8.8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8EA", lw=.65)
    return fig, axes.flat


def save(fig, stem):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"{stem}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def scale_comparison():
    fig, (types, gain, pairs, controls) = panels([
        "RNA type on the recovered split", "100M minus 10M in RNA type",
        "Partner ranking on 31 new families", "Initialization on the original split",
    ])
    probes = pd.read_csv(DATA / "family/probe/readout_sensitivity.csv")
    probes = probes.loc[probes.split.eq("family")].set_index(["arm", "scale_M"])
    for recipe, label, color, marker, line in [
        ("minibatch", "Mini-batch", BLUE, "o", "-"),
        ("fullbatch", "Full batch", TEAL, "s", "--"),
    ]:
        values = probes.loc["none_" + recipe, "last"].loc[SIZES]
        types.plot(range(len(SIZES)), values, label=label, color=color,
                   marker=marker, linestyle=line, markersize=5, lw=1.5)
        for i, weight in enumerate(["none", "cap10"]):
            cells = probes.loc[weight + "_" + recipe, "last"]
            delta = cells.loc[100] - cells.loc[10]
            y = i + (-.13 if recipe == "minibatch" else .13)
            gain.plot(delta, y, marker=marker, color=color, markersize=6)
            gain.annotate(f"{delta:+.4f}", (delta, y), xytext=(5, 0),
                          textcoords="offset points", va="center", fontsize=8, color=color)
    types.set(xticks=range(6), xticklabels=SIZES, xlabel="Encoder size (M parameters)",
              ylabel="Final-layer macro F1", ylim=(.04, .205))
    types.legend(loc="lower right", fontsize=8, frameon=False)
    gain.axvline(0, lw=.8, color="#89969C")
    gain.set(yticks=[0, 1], yticklabels=["Unweighted", "Cap at 10"],
             xlim=(-.005, .112), ylim=(1.43, -.43), xlabel="Difference in final-layer macro F1")

    table = pd.read_csv(DATA / "data/p2_94_scale_ap.csv")
    ranking = table.pivot(index="scale", columns="arm", values="AP")
    observed = [f"{size}M" for size in SIZES]
    for arm, label, color, marker, line in [
        ("bilinear", "Bilinear", SLATE, "x", ":"),
        ("mined", "Mined", BLUE, "o", "-"),
        ("pool", "Equal pool", TEAL, "s", "--"),
        ("fullpool", "Full pool", RUST, "^", "-."),
    ]:
        pairs.plot(range(6), ranking.loc[observed, arm], label=label, color=color,
                   marker=marker, linestyle=line, markersize=4.8, lw=1.3)
    pairs.set(xticks=range(6), xticklabels=SIZES, xlim=(-.3, 5.3),
              xlabel="Encoder size (M parameters)", ylabel="Family-mean AP at 2B")
    pairs.margins(y=.16)
    pairs.legend(loc="upper left", frameon=False, fontsize=7.8, ncols=2, columnspacing=.8)

    contrasts = pd.read_csv(DATA / "family/family_controls.csv")
    contrasts = contrasts.loc[contrasts.seed.eq(17)].set_index(["trained_minus", "scale_M"])
    for arm, label, color, marker, line in [
        ("rand", "Trained − random", BLUE, "o", "-"),
        ("mom", "Trained − moment-matched", RUST, "^", "--"),
    ]:
        values = contrasts.loc[arm, "last10"].loc[SIZES]
        controls.plot(range(6), values, label=label, color=color, marker=marker,
                      linestyle=line, markersize=4.8, lw=1.35)
    controls.axhline(0, lw=.85, color="#89969C")
    controls.set(xticks=range(6), xticklabels=SIZES, xlabel="Encoder size (M parameters)",
                 ylabel="Difference in final-layer macro F1", ylim=(-.033, .207))
    controls.legend(loc="upper left", frameon=False, fontsize=7.8)
    save(fig, "Fig1_transfer")


def organization():
    fig, (response, matched, medium, large) = panels([
        "Partner perturbations at 650M", "Trained minus random",
        "Type probes by layer at 300M", "Type probes by layer at 650M",
    ])
    runs = pd.read_csv(DATA / "cov/cov_seed_summary.csv").sort_values("training_seed")
    for i, row in runs.reset_index(drop=True).iterrows():
        values = row.filter(like="measurement_").to_numpy(dtype=float)
        response.scatter(i + np.linspace(-.16, .16, len(values)), values, s=24,
                         color=BLUE, edgecolor="white", linewidth=.5, zorder=3)
        response.hlines(row["mean"], i-.26, i+.26, lw=1.8, color=DARK)
    response.set(xticks=range(len(runs)), xticklabels=runs.training_seed,
                 xlabel="Encoder seed", ylabel="Partner − control response",
                 xlim=(-.48, 2.48), ylim=(0, .12), yticks=[0, .03, .06, .09, .12])

    sensitivity = pd.read_csv(DATA / "cov/cov_sensitivity.csv").set_index("subset")
    rows = [
        ("all", "All"), ("same_base", "Same base"), ("same_base_within10", "Same base, Δd ≤ 10"),
        ("same_base_within5", "Same base, Δd ≤ 5"), ("same_base_exact_distance", "Same base, Δd = 0"),
    ]
    labels = []
    for i, (key, label) in enumerate(rows):
        estimate = sensitivity.loc[key]
        value = estimate.paired_diff
        matched.errorbar(value, i, xerr=[[value-estimate.lo95], [estimate.hi95-value]],
                         fmt="o", color=BLUE if i == 0 else TEAL, capsize=2.5, ms=4.5, lw=1.2)
        labels.append(f"{label} ({int(estimate.unique_sample_ids)})")
    matched.axvline(0, color="#89969C", lw=.85)
    matched.set(yticks=range(len(rows)), yticklabels=labels, ylim=(4.68, -.68),
                xlabel="Paired response difference", xlim=(-.005, .145))

    with (DATA / "data/p2_33_depth_profiles.json").open() as stream:
        profiles = json.load(stream)["per_run"]
    for ax, size in [(medium, "300M"), (large, "650M")]:
        for seed, color, marker, line in [(17, BLUE, "o", "-"), (29, TEAL, "s", "--"),
                                          (43, RUST, "^", "-.")]:
            run = profiles[f"{size}_s{seed}"]
            scores = pd.DataFrame(run["layers"]).set_index("layer").f1
            ax.plot(scores.index, scores, color=color, linestyle=line, lw=1.35,
                    label=f"Seed {seed}")
            peak = run["best"]["layer"]
            ax.plot(peak, scores.loc[peak], marker=marker, ms=6.2, color=color,
                    mec="white", mew=.55)
        last = len(scores) - 1
        ax.set(xlabel="Encoder layer (zero-based)", ylabel="Family-test macro F1",
               ylim=(.075, .395), xlim=(-.45, last+.45), xticks=[0, 5, 10, 15, 20, last])
        ax.legend(loc="lower right", frameon=False, fontsize=7.8, ncols=3,
                  handlelength=1.55, columnspacing=.6)
    save(fig, "Fig3_organization")


if __name__ == "__main__":
    with plt.rc_context({"font.size": 9, "axes.labelcolor": DARK, "pdf.fonttype": 42,
                         "svg.fonttype": "none"}):
        scale_comparison()
        organization()
