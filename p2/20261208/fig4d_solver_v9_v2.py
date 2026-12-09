#!/usr/bin/env /usr/bin/python3
# Fig.4d (solver v9 v2) — P2.27 v2 cross-fit listwise vs pointwise, bpRNA test150, 3 seeds.
# Consumes results/P2_27_solver_v9_v2/p2_27_v2_analysis.json (frozen-output independent
# analysis) plus the P2.28 summary.json v8 reference. Fail-closed: refuses missing /
# smoke / incomplete / internally inconsistent inputs and writes nothing on refusal.
# Left panel: per-seed test150 pair-F1 scatter + mean±SD (ddof=1) for both arms, with
# the v8 frozen reference line at 0.566825. Right panel: paired ΔF1 (listwise − v8)
# with the registered 2000-draw bootstrap 95% CI. The SOTA star is drawn only when the
# preregistered pass = true (and all ten gates PASS); pass = false plots the same data
# without any SOTA claim.
import argparse
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/Users/liucunyu/Documents/课题idea 数据 结论/浙江大学/RNA 相关模型/RNA_LM_迁移学习机理研究")
BLUE = "#0F4D92"; RED = "#B64342"; GREY = "#767676"; GOLD = "#E0A458"

SEEDS = [2701, 2702, 2703]
ARMS = ["pointwise_pool", "listwise_pool_v9"]
POINTWISE, LISTWISE = ARMS
METRICS = ("f1", "precision", "recall")
PAIRED_CI_SEEDS = {"listwise_minus_pointwise": 2791, "listwise_minus_v8": 2792}
GATE_NAMES = [
    "val_f1_listwise_ge_pointwise",
    "test_f1_listwise_ge_pointwise_plus_0.01",
    "test_f1_listwise_ge_v8_plus_0.01",
    "paired_ci_lp_lower_gt_0",
    "paired_ci_lv8_lower_gt_0",
    "precision_vs_pointwise",
    "precision_vs_v8",
    "recall_vs_pointwise",
    "recall_vs_v8",
    "seed_wins_ge_2of3",
]
V8_F1 = 0.566825
TOL = 1e-6
ARM_COLORS = {POINTWISE: BLUE, LISTWISE: RED}
ARM_LABELS = {POINTWISE: "pointwise\npool", LISTWISE: "listwise\npool v9"}


def _finite01(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0


def _close(a, b, label: str, tol: float = TOL) -> None:
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))
            and math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol):
        raise RuntimeError(f"fail-closed: {label}: {a} vs {b}")


def load_inputs(analysis_path: Path, p28_path: Path) -> tuple[dict, dict]:
    if not analysis_path.exists():
        raise RuntimeError(f"fail-closed: analysis not found: {analysis_path}")
    if not p28_path.exists():
        raise RuntimeError(f"fail-closed: P2.28 summary not found: {p28_path}")
    analysis = json.loads(analysis_path.read_text())
    p28 = json.loads(p28_path.read_text())
    if "P2.27-v2" not in str(analysis.get("protocol", "")):
        raise RuntimeError("fail-closed: analysis is not a P2.27-v2 protocol analysis")
    if analysis.get("smoke") is not False:
        raise RuntimeError("fail-closed: smoke analysis refused; only the real GPU run may be plotted")
    if analysis.get("split") != {"n_train": 900, "n_val": 100, "n_test": 150}:
        raise RuntimeError(f"fail-closed: analysis split must be 900/100/test150: {analysis.get('split')}")

    expected_seeds = {str(s) for s in SEEDS}
    per_seed = analysis.get("per_seed", {})
    if set(per_seed) != expected_seeds:
        raise RuntimeError("fail-closed: 3 seeds {2701,2702,2703} must be complete in analysis per_seed")
    for seed in SEEDS:
        for arm in ARMS:
            block = per_seed[str(seed)].get(arm)
            if not isinstance(block, dict) or not isinstance(block.get("test150"), dict):
                raise RuntimeError(f"fail-closed: per_seed block missing for seed{seed} {arm}")
            for k in METRICS:
                if not _finite01(block["test150"].get(k)):
                    raise RuntimeError(f"fail-closed: seed{seed} {arm} test150 {k} missing or out of [0,1]")

    agg = analysis.get("aggregate", {}).get("test150", {})
    for arm in ARMS:
        if arm not in agg:
            raise RuntimeError(f"fail-closed: aggregate test150 missing arm {arm}")
        for k in METRICS:
            entry = agg[arm].get(k)
            if not isinstance(entry, dict):
                raise RuntimeError(f"fail-closed: aggregate test150 {arm} {k} malformed")
            vals = [per_seed[str(seed)][arm]["test150"][k] for seed in SEEDS]
            _close(entry.get("mean"), statistics.mean(vals), f"aggregate test150 {arm} {k} mean vs per_seed recompute")
            _close(entry.get("sd"), statistics.stdev(vals), f"aggregate test150 {arm} {k} sd vs per_seed recompute (ddof=1)")
            reported = entry.get("per_seed")
            if not isinstance(reported, list) or len(reported) != len(SEEDS):
                raise RuntimeError(f"fail-closed: aggregate test150 {arm} {k} per_seed must cover 3 seeds")
            for seed, value in zip(SEEDS, reported):
                _close(value, per_seed[str(seed)][arm]["test150"][k],
                       f"aggregate per_seed test150 {arm} {k} seed{seed} mismatch")

    paired = analysis.get("paired_bootstrap_test150", {})
    if paired.get("draws") != 2000 or paired.get("seeds") != PAIRED_CI_SEEDS:
        raise RuntimeError("fail-closed: paired bootstrap must register 2000 draws and seeds " + json.dumps(PAIRED_CI_SEEDS))
    lv8 = paired.get("listwise_minus_v8")
    if not isinstance(lv8, dict) or not isinstance(lv8.get("mean_delta"), (int, float)) or not math.isfinite(lv8["mean_delta"]):
        raise RuntimeError("fail-closed: paired listwise_minus_v8 mean_delta missing or non-finite")
    ci = lv8.get("ci95")
    if not (isinstance(ci, list) and len(ci) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in ci) and ci[0] <= ci[1]):
        raise RuntimeError(f"fail-closed: paired listwise_minus_v8 ci95 malformed: {ci}")

    v8 = analysis.get("v8_reference", {})
    if abs(float(v8.get("f1", math.nan)) - V8_F1) > 5e-7:
        raise RuntimeError(f"fail-closed: v8 reference F1 {v8.get('f1')} != preregistered {V8_F1}")
    if "P2_28_solver_benchmark" not in str(v8.get("source", "")):
        raise RuntimeError("fail-closed: v8 reference must come from P2_28_solver_benchmark")
    p28_block = p28.get("arms", {}).get("v8_calibrated_frozen", {}).get("test150", {})
    if abs(float(p28_block.get("f1", math.nan)) - V8_F1) > 5e-7:
        raise RuntimeError(f"fail-closed: P2.28 v8 test150 F1 {p28_block.get('f1')} != {V8_F1}")
    for k in METRICS:
        _close(v8.get(k), p28_block.get(k), f"v8 reference {k} vs P2.28 summary mismatch")

    integrity = analysis.get("integrity_checks")
    if not isinstance(integrity, list) or not integrity or any(c.get("ok") is not True for c in integrity):
        raise RuntimeError("fail-closed: analysis integrity_checks must be non-empty and all ok")
    return analysis, p28_block


def sota_star_allowed(analysis: dict) -> bool:
    if analysis.get("pass") is not True:
        return False
    gates = analysis.get("gates")
    if not isinstance(gates, list) or {g.get("gate") for g in gates} != set(GATE_NAMES):
        return False
    return all(g.get("ok") is True for g in gates)


def make_figure(analysis: dict, v8_block: dict, outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    per_seed = analysis["per_seed"]
    agg = analysis["aggregate"]["test150"]
    lv8 = analysis["paired_bootstrap_test150"]["listwise_minus_v8"]
    v8_f1 = float(analysis["v8_reference"]["f1"])
    star = sota_star_allowed(analysis)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(10.6, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    jitter = [-0.07, 0.0, 0.07]
    for xi, arm in enumerate(ARMS):
        vals = [per_seed[str(seed)][arm]["test150"]["f1"] for seed in SEEDS]
        for seed, v, dx in zip(SEEDS, vals, jitter):
            axl.scatter(xi + dx, v, s=42, color=ARM_COLORS[arm], alpha=0.85,
                        edgecolor="white", linewidth=0.6, zorder=4)
            axl.annotate(str(seed), (xi + dx, v), textcoords="offset points",
                         xytext=(0, 7), ha="center", fontsize=6.5, color=GREY)
        mean, sd = agg[arm]["f1"]["mean"], agg[arm]["f1"]["sd"]
        axl.errorbar(xi, mean, yerr=sd, fmt="o", ms=7, color="black", mfc="white",
                     ecolor="#333333", elinewidth=1.3, capsize=5, zorder=5)
        axl.annotate(f"{mean:.4f}±{sd:.4f}", (xi, mean), textcoords="offset points",
                     xytext=(0, -18), ha="center", fontsize=8.5, fontweight="bold")
    axl.axhline(v8_f1, color=GOLD, ls="--", lw=1.3, zorder=2)
    axl.text(1.42, v8_f1, f"v8 frozen ref\n{v8_f1:.6f}", va="center", ha="left",
             fontsize=7.5, color="#8A6D3B")
    axl.set_xticks([0, 1], [ARM_LABELS[a] for a in ARMS])
    axl.set_xlim(-0.55, 1.95)
    lo = min([v8_f1] + [per_seed[str(s)][a]["test150"]["f1"] for s in SEEDS for a in ARMS])
    hi = max([v8_f1] + [per_seed[str(s)][a]["test150"]["f1"] for s in SEEDS for a in ARMS])
    pad = max(0.02, 0.18 * (hi - lo))
    axl.set_ylim(lo - pad, hi + pad)
    axl.set_ylabel("pair-level F1 (bpRNA test150)")
    axl.set_title("Per-seed test150 F1 + mean±SD (ddof=1)", loc="left", fontsize=10.5, fontweight="bold")

    mean_d, ci = float(lv8["mean_delta"]), [float(v) for v in lv8["ci95"]]
    axr.errorbar(0, mean_d, yerr=[[mean_d - ci[0]], [ci[1] - mean_d]], fmt="o", ms=8,
                 color=RED, ecolor="#333333", elinewidth=1.5, capsize=6, zorder=5)
    axr.axhline(0.0, color=GREY, ls=":", lw=1.2, zorder=2)
    axr.text(0.42, 0.0, "0 = v8 frozen\n(F1 0.566825)", va="center", ha="left", fontsize=7.5, color=GREY)
    axr.annotate(f"ΔF1 = {mean_d:+.4f}\n95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]\n2000 paired draws (seed 2792)",
                 (0, mean_d), textcoords="offset points", xytext=(14, -6),
                 ha="left", va="center", fontsize=8.5)
    if star:
        axr.plot(0, ci[1] + 0.006, marker="*", ms=17, color=GOLD, mec="#8A6D3B",
                 mew=0.7, ls="none", zorder=6)
        axr.annotate("SOTA (prereg pass)", (0, ci[1] + 0.006), textcoords="offset points",
                     xytext=(14, 0), ha="left", va="center", fontsize=8.5,
                     fontweight="bold", color="#8A6D3B")
    else:
        axr.text(0.0, ci[1] + 0.008, "prereg pass = false: no SOTA claim",
                 ha="center", fontsize=8, color=GREY, style="italic")
    span = max(abs(ci[0]), abs(ci[1]), abs(mean_d)) * 1.9 + 0.01
    axr.set_ylim(-span, span)
    axr.set_xlim(-0.5, 1.05)
    axr.set_xticks([0], ["listwise − v8\n(paired, seed-mean)"])
    axr.set_ylabel("paired ΔF1 (test150)")
    axr.set_title("Listwise vs v8: paired bootstrap 95% CI", loc="left", fontsize=10.5, fontweight="bold")

    fig.suptitle("P2.27 v2 solver · cross-fit listwise vs pointwise — bpRNA test150, 3 seeds (2701/2702/2703)",
                 fontweight="bold", fontsize=12)
    caption = (
        "Frozen RNA-Sc-650M_s17 four-layer mean representation; seed-17 split 900/100/test150; epochs and thresholds selected on validation only, each model frozen before a single test150 evaluation.\n"
        "Train-pool teachers rebuilt with 3-fold cross-fitting (each fold's teacher trained on the other 600 sequences only); val/test pools use the frozen full v7. Seeds 2701/2702/2703 strictly paired.\n"
        "Left: dots are per-seed test150 pair-F1; open circle with bars = mean±SD (ddof=1); dashed line = P2.28 v8_calibrated_frozen reference 0.566825. Right: seed-mean paired ΔF1 (listwise − v8),\n"
        "sequence-bootstrap 95% CI with 2000 draws (seed 2792). Gold star marks the preregistered SOTA claim and is drawn only when pass = true with all ten gates PASS; pass = false shows no star."
    )
    fig.text(0.01, -0.10, caption, fontsize=7.3, color="#444444", va="top", ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(outdir / "fig4d_solver_v9_v2.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / "fig4d_solver_v9_v2.pdf", bbox_inches="tight")
    plt.close(fig)

    csv_path = outdir / "fig4d_solver_v9_v2_numbers.csv"
    with csv_path.open("w") as handle:
        handle.write("arm,seed,test150_f1,test150_precision,test150_recall\n")
        for arm in ARMS:
            for seed in SEEDS:
                t = per_seed[str(seed)][arm]["test150"]
                handle.write(f"{arm},{seed},{t['f1']:.6f},{t['precision']:.6f},{t['recall']:.6f}\n")
        for arm in ARMS:
            e = agg[arm]["f1"]
            handle.write(f"{arm},mean±sd,{e['mean']:.6f},{e['sd']:.6f},\n")
        handle.write(f"v8_reference,frozen,{v8_f1:.6f},{float(v8_block['precision']):.6f},{float(v8_block['recall']):.6f}\n")
        handle.write(f"paired_listwise_minus_v8,seed_mean,{mean_d:.6f},{ci[0]:.6f},{ci[1]:.6f}\n")
    return {
        "sota_star": star,
        "pass": analysis.get("pass"),
        "test150_f1_mean_sd": {arm: {"mean": agg[arm]["f1"]["mean"], "sd": agg[arm]["f1"]["sd"]} for arm in ARMS},
        "paired_lv8": {"mean_delta": mean_d, "ci95": ci},
        "v8_reference_f1": v8_f1,
        "out": str(outdir),
    }


def build_fixture(root: Path) -> tuple[Path, Path]:
    """合成一份内部一致的 analysis + P2.28 v8 参照，仅供 --self-test；不写真实结果目录。"""
    root.mkdir(parents=True, exist_ok=True)
    v8 = {"f1": V8_F1, "precision": 0.548112, "recall": 0.631609}
    vals = {
        LISTWISE: {"f1": [0.6012, 0.5987, 0.6041], "precision": [0.580, 0.577, 0.583], "recall": [0.632, 0.629, 0.635]},
        POINTWISE: {"f1": [0.5523, 0.5498, 0.5551], "precision": [0.531, 0.529, 0.533], "recall": [0.582, 0.579, 0.585]},
    }
    per_seed = {str(seed): {arm: {"test150": {k: vals[arm][k][i] for k in METRICS}} for arm in ARMS}
                for i, seed in enumerate(SEEDS)}
    aggregate = {"test150": {arm: {k: {"mean": statistics.mean(vals[arm][k]),
                                       "sd": statistics.stdev(vals[arm][k]),
                                       "per_seed": vals[arm][k]} for k in METRICS} for arm in ARMS}}
    lw_mean = aggregate["test150"][LISTWISE]["f1"]["mean"]
    pw_mean = aggregate["test150"][POINTWISE]["f1"]["mean"]
    analysis = {
        "protocol": "P2.27-v2 frozen-output independent analysis; synthetic figure self-test fixture",
        "smoke": False,
        "split": {"n_train": 900, "n_val": 100, "n_test": 150},
        "integrity_checks": [{"name": "synthetic.fixture", "ok": True, "detail": ""}],
        "per_seed": per_seed, "aggregate": aggregate,
        "paired_bootstrap_test150": {
            "listwise_minus_pointwise": {"mean_delta": lw_mean - pw_mean, "ci95": [0.0312, 0.0671]},
            "listwise_minus_v8": {"mean_delta": lw_mean - V8_F1, "ci95": [0.0163, 0.0524]},
            "draws": 2000, "seeds": PAIRED_CI_SEEDS,
        },
        "v8_reference": {"source": "P2_28_solver_benchmark/predictions.jsonl (v8_calibrated_frozen)", **v8},
        "gates": [{"gate": name, "ok": True, "detail": "synthetic"} for name in GATE_NAMES],
        "pass": True,
    }
    apath = root / "p2_27_v2_analysis.json"
    ppath = root / "p2_28_summary.json"
    apath.write_text(json.dumps(analysis, indent=1))
    ppath.write_text(json.dumps({"arms": {"v8_calibrated_frozen": {"test150": v8}}}))
    return apath, ppath


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="fig4d_v9v2_selftest_") as tmp:
        root = Path(tmp)

        def expect_refusal(label: str, apath: Path, ppath: Path) -> None:
            outdir = root / f"out_{label}"
            try:
                analysis, v8_block = load_inputs(apath, ppath)
                make_figure(analysis, v8_block, outdir)
            except RuntimeError:
                if outdir.exists() and any(outdir.iterdir()):
                    raise RuntimeError(f"self-test gate failed: {label} wrote outputs despite refusal")
                print(f"SELF_TEST fail_closed {label} PASS", flush=True)
                return
            raise RuntimeError(f"self-test gate failed: {label} was not refused")

        def edit_json(path: Path, fn):
            doc = json.loads(path.read_text())
            fn(doc)
            path.write_text(json.dumps(doc, indent=1))

        apath, ppath = build_fixture(root / "ok")
        analysis, v8_block = load_inputs(apath, ppath)
        info = make_figure(analysis, v8_block, root / "out_pass_true")
        if info["sota_star"] is not True:
            raise RuntimeError("self-test: pass=true fixture must draw the SOTA star")
        for name in ("fig4d_solver_v9_v2.png", "fig4d_solver_v9_v2.pdf", "fig4d_solver_v9_v2_numbers.csv"):
            if not (root / "out_pass_true" / name).exists():
                raise RuntimeError(f"self-test: missing output {name}")
        print("SELF_TEST positive_pass_true_star PASS", flush=True)

        edit_json(apath, lambda d: d.__setitem__("pass", False))
        analysis, v8_block = load_inputs(apath, ppath)
        info = make_figure(analysis, v8_block, root / "out_pass_false")
        if info["sota_star"] is not False:
            raise RuntimeError("self-test: pass=false fixture must not draw the SOTA star")
        if not (root / "out_pass_false" / "fig4d_solver_v9_v2.png").exists():
            raise RuntimeError("self-test: pass=false must still plot the data without a star")
        print("SELF_TEST positive_pass_false_no_star PASS", flush=True)

        cases = {
            "missing_analysis": lambda a, p: a.unlink(),
            "missing_p28": lambda a, p: p.unlink(),
            "smoke_true": lambda a, p: edit_json(a, lambda d: d.__setitem__("smoke", True)),
            "seed_missing": lambda a, p: edit_json(a, lambda d: d["per_seed"].pop("2703")),
            "arm_missing": lambda a, p: edit_json(a, lambda d: d["per_seed"]["2701"].pop(LISTWISE)),
            "split_wrong": lambda a, p: edit_json(a, lambda d: d["split"].__setitem__("n_test", 100)),
            "aggregate_mean_tamper": lambda a, p: edit_json(a, lambda d: d["aggregate"]["test150"][LISTWISE]["f1"].__setitem__("mean", 0.7)),
            "aggregate_sd_tamper": lambda a, p: edit_json(a, lambda d: d["aggregate"]["test150"][POINTWISE]["f1"].__setitem__("sd", 0.0)),
            "draws_wrong": lambda a, p: edit_json(a, lambda d: d["paired_bootstrap_test150"].__setitem__("draws", 1000)),
            "ci_malformed": lambda a, p: edit_json(a, lambda d: d["paired_bootstrap_test150"]["listwise_minus_v8"].__setitem__("ci95", [0.05, 0.01])),
            "v8_wrong": lambda a, p: edit_json(a, lambda d: d["v8_reference"].__setitem__("f1", 0.5)),
            "v8_p28_mismatch": lambda a, p: edit_json(p, lambda d: d["arms"]["v8_calibrated_frozen"]["test150"].__setitem__("precision", 0.5)),
            "integrity_fail": lambda a, p: edit_json(a, lambda d: d["integrity_checks"][0].__setitem__("ok", False)),
            "f1_out_of_range": lambda a, p: edit_json(a, lambda d: d["per_seed"]["2702"][LISTWISE]["test150"].__setitem__("f1", 1.2)),
        }
        for label, mutate in cases.items():
            croot = root / label
            ca, cp = build_fixture(croot)
            mutate(ca, cp)
            expect_refusal(label, ca, cp)
    print("FIG4D_SOLVER_V9_V2_SELF_TEST_OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="P2.27 v2 cross-fit listwise solver figure (test150, 3 seeds; fail-closed)")
    parser.add_argument("--analysis", type=Path,
                        default=ROOT / "补证_P2_20261125/results/P2_27_solver_v9_v2/p2_27_v2_analysis.json")
    parser.add_argument("--p28-summary", type=Path,
                        default=ROOT / "补证_P2_20261125/results/P2_28_solver_benchmark/summary.json")
    parser.add_argument("--outdir", type=Path, default=ROOT / "figs_v6")
    parser.add_argument("--self-test", action="store_true", help="临时目录合成 analysis 正/负路径自检；不写真实结果目录")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        analysis, v8_block = load_inputs(args.analysis, args.p28_summary)
        info = make_figure(analysis, v8_block, args.outdir)
    except Exception as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(2)
    print("FIG4D_SOLVER_V9_V2_OK", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()