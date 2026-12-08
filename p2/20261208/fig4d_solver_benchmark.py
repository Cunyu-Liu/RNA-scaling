#!/usr/bin/env /usr/bin/python3
# Fig.4d (benchmark) — P2.28 unified solver benchmark, pair-F1 on bpRNA test150.
# Consumes results/P2_28_solver_benchmark/summary.json (produced by p2_28_solver_benchmark.py).
# Fail-closed: refuses missing/smoke/tampered summaries; never plots position-level
# metrics on the pair-F1 axis; S0 and Oracle are shown outside the deployable ranking.
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
BLUE = "#0F4D92"; RED = "#B64342"; GREEN = "#42949E"; GREY = "#767676"; ORANGE = "#E0A458"; PURPLE = "#7A3E9D"

S0 = "S0_linear_position_probe"
# Deployable arms grouped by the component they vary; v3_full is the ablation reference.
GROUPS = [
    ("Information access", ["v3_minus_multilayer_L15", "v3_minus_distance", "v2_xattn_hardcomp_DP"]),
    ("Global consistency", ["S1_bilinear_greedy", "S2_bilinear_DP", "v3_minus_softcomp", "v3_full"]),
    ("Decision calibration", ["v3_minus_threshold0", "v7_jointmlp_armB_frozen", "v8_calibrated_frozen"]),
]
FROZEN = {"v7_jointmlp_armB_frozen", "v8_calibrated_frozen"}
DEPLOYABLE = [name for _, names in GROUPS for name in names]
ARM_ORDER = [S0] + DEPLOYABLE
LABELS = {
    S0: "S0 linear\nprobe",
    "v3_minus_multilayer_L15": "v3 − layers\n(L15 only)",
    "v3_minus_distance": "v3 − distance",
    "v2_xattn_hardcomp_DP": "v2 xattn\n+hard comp",
    "S1_bilinear_greedy": "S1 bilinear\n+greedy",
    "S2_bilinear_DP": "S2 bilinear\n+DP",
    "v3_minus_softcomp": "v3 − softcomp\n(≡ S2)",
    "v3_full": "v3 FULL\n(reference)",
    "v3_minus_threshold0": "v3 − val-thr\n(thr=0)",
    "v7_jointmlp_armB_frozen": "v7 JointMLP\narmB · frozen",
    "v8_calibrated_frozen": "v8 calibrated\nK=10 · frozen",
}
COLORS = {
    S0: GREY,
    "v3_minus_multilayer_L15": GREEN, "v3_minus_distance": GREEN, "v2_xattn_hardcomp_DP": GREEN,
    "S1_bilinear_greedy": BLUE, "S2_bilinear_DP": BLUE, "v3_minus_softcomp": BLUE, "v3_full": RED,
    "v3_minus_threshold0": BLUE, "v7_jointmlp_armB_frozen": ORANGE, "v8_calibrated_frozen": PURPLE,
}


def _finite01(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0


def load_summary(path: Path) -> dict:
    if not path.exists():
        raise RuntimeError(f"fail-closed: summary not found: {path}")
    d = json.loads(path.read_text())
    if "P2.28" not in str(d.get("protocol", "")):
        raise RuntimeError("fail-closed: summary is not a P2.28 protocol summary")
    if d.get("smoke") is not False:
        raise RuntimeError("fail-closed: smoke summary refused; only the real GPU run may be plotted")
    gates = d.get("gates", {})
    for key in ("validation_only_selection", "freeze_before_test", "test_evaluated_once"):
        if gates.get(key) is not True:
            raise RuntimeError(f"fail-closed: gate {key} is not True")
    split = d.get("split", {})
    if (split.get("n_train"), split.get("n_val"), split.get("n_test")) != (900, 100, 150):
        raise RuntimeError(f"fail-closed: unexpected split sizes: {split}")
    arms = d.get("arms", {})
    for name in ARM_ORDER:
        if name not in arms:
            raise RuntimeError(f"fail-closed: missing arm {name}")
        arm = arms[name]
        want_cat = "constructive_lower_bound" if name == S0 else "deployable"
        if arm.get("category") != want_cat or arm.get("deployable") != (name != S0):
            raise RuntimeError(f"fail-closed: arm {name} category/deployable mismatch")
        t = arm.get("test150", {})
        if not _finite01(t.get("f1")):
            raise RuntimeError(f"fail-closed: arm {name} test150 pair-F1 missing or out of [0,1]")
        ci = t.get("f1_ci95")
        if not (isinstance(ci, list) and len(ci) == 2 and all(_finite01(v) for v in ci) and ci[0] <= ci[1]):
            raise RuntimeError(f"fail-closed: arm {name} f1_ci95 malformed: {ci}")
        if name in FROZEN and not str(arm.get("decision", {}).get("selected_on", "")).startswith("frozen"):
            raise RuntimeError(f"fail-closed: {name} is not marked frozen in decision.selected_on")
    oracle = d.get("oracle_by_construction", {})
    if oracle.get("pair_f1") != 1.0:
        raise RuntimeError("fail-closed: oracle_by_construction.pair_f1 must be exactly 1.0")
    ranking = d.get("deployable_ranking")
    if not isinstance(ranking, list) or sorted(ranking) != sorted(DEPLOYABLE):
        raise RuntimeError("fail-closed: deployable_ranking does not cover exactly the deployable arms")
    rep = d.get("v7_reproduction")
    if rep is not None and abs(float(rep.get("delta", math.inf))) > 0.01:
        raise RuntimeError("fail-closed: v7 reproduction delta exceeds 0.01")
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description="P2.28 unified solver benchmark figure (pair-F1, test150)")
    parser.add_argument("--summary", type=Path, required=True, help="path to P2_28_solver_benchmark/summary.json")
    parser.add_argument("--outdir", type=Path, default=ROOT / "figs_v6")
    args = parser.parse_args()
    d = load_summary(args.summary)
    args.outdir.mkdir(parents=True, exist_ok=True)

    arms = d["arms"]
    ranking = d["deployable_ranking"]
    rank_of = {name: i + 1 for i, name in enumerate(ranking)}
    f1 = {name: float(arms[name]["test150"]["f1"]) for name in ARM_ORDER}
    ci = {name: [float(v) for v in arms[name]["test150"]["f1_ci95"]] for name in ARM_ORDER}

    # x layout: S0 | gap | group1 | gap | group2 | gap | group3 | gap | Oracle
    xs = {S0: 0.0}
    spans = []
    x = 2.0
    for gname, names in GROUPS:
        ordered = sorted(names, key=lambda n: f1[n], reverse=True)
        start = x
        for name in ordered:
            xs[name] = x
            x += 1.0
        spans.append((gname, start, x - 1.0, ordered))
        x += 1.0
    x_oracle = x
    xlim_right = x_oracle + 0.8

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(13.0, 5.2))

    def bar(name, xpos, hatch=None, face=None, edge=None):
        lo, hi = ci[name]
        ax.bar(xpos, f1[name], width=0.62, color=face or COLORS[name], hatch=hatch,
               edgecolor=edge or "white", linewidth=0.6, zorder=3)
        ax.errorbar(xpos, f1[name], yerr=[[f1[name] - lo], [hi - f1[name]]],
                    fmt="none", ecolor="#333333", elinewidth=1.1, capsize=3, zorder=4)
        ax.text(xpos, hi + 0.015, f"{f1[name]:.3f}", ha="center", fontsize=9, fontweight="bold")

    bar(S0, xs[S0], hatch="//", face="#D9D9D9", edge=GREY)
    ax.text(xs[S0], ci[S0][1] + 0.062, "not ranked", ha="center", fontsize=7, color=GREY, style="italic")
    for gname, start, end, ordered in spans:
        for name in ordered:
            bar(name, xs[name])
            ax.text(xs[name], ci[name][1] + 0.062, f"#{rank_of[name]}", ha="center", fontsize=7, color=GREY)
        ax.text((start + end) / 2, 1.145, gname, ha="center", fontsize=9.5, fontweight="bold")
        ax.plot([start - 0.42, end + 0.42], [1.125, 1.125], color="#999999", lw=0.9, clip_on=False)
    for sep in [1.0] + [end + 1.0 for _, _, end, _ in spans[:-1]] + [x_oracle - 1.0]:
        ax.axvline(sep, color="#BBBBBB", ls=":", lw=0.9, zorder=1)

    oracle = float(d["oracle_by_construction"]["pair_f1"])
    ax.bar(x_oracle, oracle, width=0.62, color="white", hatch="xx", edgecolor=GREY, linewidth=0.9, zorder=3)
    ax.text(x_oracle, oracle + 0.015, "1.000", ha="center", fontsize=9, fontweight="bold", color=GREY)
    ax.text(x_oracle, oracle + 0.062, "by construction\nnot ranked", ha="center", fontsize=7, color=GREY, style="italic")

    ax.set_xticks([xs[n] for n in ARM_ORDER] + [x_oracle],
                  [LABELS[n] for n in ARM_ORDER] + ["Oracle\npred = true"], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.8, xlim_right)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("pair-level F1 (bpRNA test150)")
    model = d.get("representation", {}).get("model", "frozen encoder")
    ax.set_title(f"P2.28 unified solver benchmark: components under one frozen protocol ({model})",
                 loc="left", fontweight="bold")
    caption = (
        "Same seed-17 900/100 split, init seed 2801 and 3-epoch budget for all newly trained arms; epochs and thresholds selected on validation (n=100) only;\n"
        "every arm frozen before a single test150 evaluation (no test-time tuning). Error bars: sequence-bootstrap 95% CI (2000 draws). #k = deployable rank by test150 pair-F1.\n"
        "S0 enumerates all legal pairs between predicted paired positions (crossings allowed): a constructive lower bound, not a deployable predictor. Oracle = 1 by construction.\n"
        "v7/v8 are frozen arms imported from P2.24/P2.26 (no retraining or reselection). S2 and v3 − soft comp are identical by construction. Bars are grouped by the component varied;\n"
        "v3 FULL is the ablation reference. This axis is pair-level F1 only; position-level metrics (e.g. paired-position F1) are a different quantity and are not shown here."
    )
    fig.text(0.01, -0.085, caption, fontsize=7.3, color="#444444", va="top", ha="left")
    fig.tight_layout()
    fig.savefig(args.outdir / "fig4d_solver_benchmark.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.outdir / "fig4d_solver_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)

    group_of = {name: gname for gname, names in GROUPS for name in names}
    csv_path = args.outdir / "fig4d_solver_benchmark_numbers.csv"
    with csv_path.open("w") as handle:
        handle.write("arm,group,category,rank,pair_f1_test150,ci95_lo,ci95_hi\n")
        for name in ARM_ORDER:
            lo, hi = ci[name]
            handle.write(f"{name},{group_of.get(name, 'constructive_lower_bound')},{arms[name]['category']},"
                         f"{rank_of.get(name, '')},{f1[name]:.6f},{lo:.6f},{hi:.6f}\n")
        handle.write(f"ORACLE,by_construction,oracle,,{oracle:.6f},,\n")
    print("FIG4D_BENCHMARK_OK", json.dumps({
        "ranking": ranking,
        "top": {ranking[0]: round(f1[ranking[0]], 4)},
        "s0_lower_bound": round(f1[S0], 4),
        "out": str(args.outdir),
    }))


if __name__ == "__main__":
    main()