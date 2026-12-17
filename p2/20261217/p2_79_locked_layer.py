from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

EXPECTED = {
    "depth": "70e3785391bdfa3e49e0c63615f66f615c22ce06c4dfdbd56911e9cae459fa54",
    "probe": "a9bc5f93232ed51d094e66634e2609794e1221af6667d20beafc5a778e0e0315",
    "p1": "d3d42da799f9c6db772c7ab205d1f2315a1f9cebead45eaad8af07a33fd5daea",
    "verdict": "757b78ab77f2609ac294826b287d3bb6885fcb2a82e64de6d4a622800e460018",
}
SEEDS = ("s17", "s29", "s43")
GRID = np.linspace(0.0, 1.0, 200)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path, expected: str) -> dict:
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {path}: {actual}")
    return json.loads(path.read_text())


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def profile_arrays(run: dict) -> tuple[np.ndarray, np.ndarray]:
    layers = np.array([r["layer"] for r in run["layers"]], dtype=int)
    f1 = np.array([r["f1"] for r in run["layers"]], dtype=float)
    rel = layers / (len(layers) - 1)
    return rel, f1


def interp_profile(run: dict) -> np.ndarray:
    rel, f1 = profile_arrays(run)
    return np.interp(GRID, rel, f1)


def layer_value(run: dict, layer: int) -> float | None:
    for row in run["layers"]:
        if row["layer"] == layer:
            return float(row["f1"])
    return None


def nearest_layer(run: dict, rel_depth: float) -> int:
    rel, _ = profile_arrays(run)
    return int(np.abs(rel - rel_depth).argmin())


def mean_profile(runs: list[dict]) -> np.ndarray:
    return np.mean([interp_profile(r) for r in runs], axis=0)


def locked_analysis(runs: dict[str, dict]) -> dict:
    out = {"leave_one_seed_out": {}, "all_seed_mean_profile": {}}
    for target in SEEDS:
        others = [runs[s] for s in SEEDS if s != target]
        curve = mean_profile(others)
        rel = float(GRID[int(np.argmax(curve))])
        layer = nearest_layer(runs[target], rel)
        own_best = float(max(r["f1"] for r in runs[target]["layers"]))
        locked = layer_value(runs[target], layer)
        out["leave_one_seed_out"][target] = {
            "selected_rel_depth": rel,
            "locked_layer": layer,
            "locked_f1": locked,
            "own_best_f1": own_best,
            "transport_loss": own_best - locked,
        }
    curve = mean_profile([runs[s] for s in SEEDS])
    rel = float(GRID[int(np.argmax(curve))])
    layer = nearest_layer(runs[SEEDS[0]], rel)
    vals = [layer_value(runs[s], layer) for s in SEEDS]
    best_vals = [max(r["f1"] for r in runs[s]["layers"]) for s in SEEDS]
    out["all_seed_mean_profile"] = {
        "selected_rel_depth": rel,
        "locked_layer": layer,
        "locked_f1_mean": float(np.mean(vals)),
        "own_best_f1_mean": float(np.mean(best_vals)),
        "transport_loss_mean": float(np.mean(best_vals) - np.mean(vals)),
    }
    return out


def ledger_profiles(rows: list[dict]) -> dict[str, dict]:
    by_run: dict[str, list[dict]] = {}
    for row in rows:
        by_run.setdefault(row["run"], []).append(row)
    profiles = {}
    for run, rr in by_run.items():
        terminal_nt = max(int(r["ckpt_nt"]) for r in rr)
        fin = sorted((r for r in rr if int(r["ckpt_nt"]) == terminal_nt), key=lambda r: r["layer"])
        layers = [{"layer": int(r["layer"]), "f1": float(r["f1_macro"])} for r in fin]
        if not layers:
            continue
        best = max(layers, key=lambda r: r["f1"])
        profiles[run] = {
            "n_layers": len(layers),
            "layers": layers,
            "best": best,
            "rel_depth": best["layer"] / (len(layers) - 1),
            "terminal_nt": terminal_nt,
        }
    return profiles


def original_scale_lock(profiles: dict[str, dict], scale: str) -> dict:
    runs = {s: profiles[f"RNA-Sc-{scale}_{s}"] for s in SEEDS}
    return locked_analysis(runs)


def fixed_layer_table(runs: dict[str, dict], layers: tuple[int, ...]) -> dict:
    return {
        seed: {f"L{layer}": layer_value(run, layer) for layer in layers}
        for seed, run in runs.items()
    }


def p1_transport(full: dict, derna: dict) -> dict:
    full_layer = int(full["best"]["layer"])
    derna_layer = int(derna["best"]["layer"])
    full_at_full = float(full["best"]["f1"])
    derna_at_derna = float(derna["best"]["f1"])
    derna_at_full = layer_value(derna, full_layer)
    full_at_derna = layer_value(full, derna_layer)
    return {
        "full_best_layer": full_layer,
        "derna_best_layer": derna_layer,
        "full_best_f1": full_at_full,
        "derna_best_f1": derna_at_derna,
        "derna_at_full_layer": derna_at_full,
        "full_to_derna_transport_loss": derna_at_derna - derna_at_full,
        "full_at_derna_layer": full_at_derna,
        "derna_to_full_transport_loss": full_at_full - full_at_derna,
        "fixed_L8": {"full": layer_value(full, 8), "derna": layer_value(derna, 8)},
        "fixed_L27": {"full": layer_value(full, 27), "derna": layer_value(derna, 27)},
        "derna_L27_minus_L8": (
            layer_value(derna, 27) - layer_value(derna, 8)
            if layer_value(derna, 27) is not None else None
        ),
    }


def trajectory_lock(profiles: dict[str, dict]) -> dict:
    pattern = re.compile(r"RNA-Sc-10M_s17_ck(\d+)$")
    pts = []
    for run, prof in profiles.items():
        match = pattern.match(run)
        if match:
            pts.append((int(match.group(1)), run, prof))
    pts.sort()
    if not pts:
        raise RuntimeError("10M trajectory checkpoints missing")
    peak_nt, peak_run, peak_prof = max(pts, key=lambda x: x[2]["best"]["f1"])
    if peak_nt != 500038563 or abs(peak_prof["best"]["f1"] - 0.2549) > 1e-9:
        raise RuntimeError(f"10M peak anchor mismatch: {peak_nt} {peak_prof['best']}")
    locked_layer = int(peak_prof["best"]["layer"])
    if locked_layer != 11:
        raise RuntimeError(f"10M peak layer mismatch: {locked_layer}")
    rows = []
    for nt, run, prof in pts:
        rows.append({
            "nt": nt,
            "run": run,
            "own_best_layer": int(prof["best"]["layer"]),
            "own_best_f1": float(prof["best"]["f1"]),
            "locked_L11_f1": layer_value(prof, locked_layer),
            "fixed_L1_f1": layer_value(prof, 1),
            "fixed_L16_f1": layer_value(prof, 16),
        })
    peak = next(r for r in rows if r["nt"] == peak_nt)
    terminal = rows[-1]
    if terminal["nt"] != 1900171155 or abs(terminal["own_best_f1"] - 0.1731) > 1e-9:
        raise RuntimeError(f"10M terminal anchor mismatch: {terminal}")
    return {
        "peak_nt": peak_nt,
        "terminal_nt": terminal["nt"],
        "locked_layer": locked_layer,
        "own_best_peak_to_terminal": terminal["own_best_f1"] - peak["own_best_f1"],
        "locked_peak_to_terminal": terminal["locked_L11_f1"] - peak["locked_L11_f1"],
        "fixed_L1_peak_to_terminal": terminal["fixed_L1_f1"] - peak["fixed_L1_f1"],
        "fixed_L16_peak_to_terminal": terminal["fixed_L16_f1"] - peak["fixed_L16_f1"],
        "rows": rows,
    }


def flatten_numbers(summary: dict) -> list[dict]:
    rows = []

    def add(section, item, value, unit="", note=""):
        rows.append({"section": section, "item": item, "value": value, "unit": unit, "note": note})

    for scale, block in summary["recovered_cross_seed_lock"].items():
        for seed, r in block["leave_one_seed_out"].items():
            for key, value in r.items():
                add("recovered_loso", f"{scale}_{seed}_{key}", value)
        for key, value in block["all_seed_mean_profile"].items():
            add("recovered_mean_lock", f"{scale}_{key}", value)
    for scale, vals in summary["recovered_fixed_layers"].items():
        for seed, layers in vals.items():
            for layer, value in layers.items():
                add("recovered_fixed", f"{scale}_{seed}_{layer}", "NA" if value is None else value)
    for scale, block in summary["original_scale_lock"].items():
        for seed, r in block["leave_one_seed_out"].items():
            for key, value in r.items():
                add("original_loso", f"{scale}_{seed}_{key}", value)
    for scale, r in summary["p1_transport"].items():
        for key, value in r.items():
            if isinstance(value, dict):
                for arm, v in value.items():
                    add("p1_transport", f"{scale}_{key}_{arm}", "NA" if v is None else v)
            else:
                add("p1_transport", f"{scale}_{key}", "NA" if value is None else value)
    traj = summary["trajectory_10M"]
    for key, value in traj.items():
        if key != "rows":
            add("trajectory_10M", key, value)
    for row in traj["rows"]:
        for key, value in row.items():
            add("trajectory_10M_rows", f"nt{row['nt']}_{key}", value)
    return rows


def make_report(summary: dict) -> str:
    lines = [
        "# T-P2.79 locked-layer reanalysis",
        "",
        "All values are family macro-F1 on the existing aggregate layer profiles. Original-split and recovered-split cohorts are kept separate.",
        "",
        "## A. Recovered 300M/650M cross-seed lock",
        "",
        "| Scale | Target seed | Locked layer | Locked F1 | Own best | Transport loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scale, block in summary["recovered_cross_seed_lock"].items():
        for seed, r in block["leave_one_seed_out"].items():
            lines.append(f"| {scale} | {seed} | L{r['locked_layer']} | {r['locked_f1']:.4f} | {r['own_best_f1']:.4f} | {r['transport_loss']:+.4f} |")
    lines += [
        "",
        "## B. Fixed-layer controls",
        "",
        "| Scale | Seed | L7 | L24 | L27 |",
        "|---|---|---:|---:|---:|",
    ]
    for scale, vals in summary["recovered_fixed_layers"].items():
        for seed, layers in vals.items():
            cells = ["NA" if layers[f"L{x}"] is None else f"{layers[f'L{x}']:.4f}" for x in (7, 24, 27)]
            lines.append(f"| {scale} | {seed} | " + " | ".join(cells) + " |")
    orig = summary["original_650M_fixed"]
    lines += [
        "",
        f"Original-split 650M s17: L8={orig['L8']:.4f}, L27={orig['L27']:.4f}, L8−L27={orig['L8_minus_L27']:+.4f}.",
        "",
        "## C. Original-split scale lock",
        "",
        "| Scale | Seed | Locked layer | Locked F1 | Own best | Transport loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scale, block in summary["original_scale_lock"].items():
        for seed, r in block["leave_one_seed_out"].items():
            lines.append(f"| {scale} | {seed} | L{r['locked_layer']} | {r['locked_f1']:.4f} | {r['own_best_f1']:.4f} | {r['transport_loss']:+.4f} |")
    lines += [
        "",
        "Original-split 300M/650M have only s17, so no cross-seed lock is reported for them.",
        "",
        "## D. P1 cross-task transport",
        "",
        "| Scale | Full best | de-rRNA best | de-rRNA at full layer | Full→de-rRNA loss | de-rRNA L27−L8 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scale, r in summary["p1_transport"].items():
        l27_l8 = "NA" if r["derna_L27_minus_L8"] is None else f"{r['derna_L27_minus_L8']:+.4f}"
        lines.append(f"| {scale} | L{r['full_best_layer']} ({r['full_best_f1']:.4f}) | L{r['derna_best_layer']} ({r['derna_best_f1']:.4f}) | {r['derna_at_full_layer']:.4f} | {r['full_to_derna_transport_loss']:+.4f} | {l27_l8} |")
    lines += [
        "",
        "## E. 10M temporal lock",
        "",
        f"Peak-selected layer: L{summary['trajectory_10M']['locked_layer']}. Own-best peak→terminal: {summary['trajectory_10M']['own_best_peak_to_terminal']:+.4f}; locked-L11 peak→terminal: {summary['trajectory_10M']['locked_peak_to_terminal']:+.4f}.",
        "",
        "## F. Decision-rule readout",
        "",
    ]
    for key, value in summary["decision_readout"].items():
        lines.append(f"- {key}: {value}")
    lines += [
        "",
        "Sample split-half locked-layer evaluation is not executable from the existing aggregate profiles because per-sample predictions are unavailable.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--p1", type=Path, required=True)
    parser.add_argument("--verdict", type=Path, required=True)
    parser.add_argument("--depth-provenance", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        raise RuntimeError(f"output exists: {args.out}; use --force for an explicit rerun")

    depth = load_json(args.depth, EXPECTED["depth"])
    p1 = load_json(args.p1, EXPECTED["p1"])
    verdict = load_json(args.verdict, EXPECTED["verdict"])
    depth_prov = load_json(args.depth_provenance, "b2013c2f8966101c196b52e14ca2f0e6941ec26a76b813f7cca8434786f0e220")
    if depth_prov.get("status") != "validated":
        raise RuntimeError("P2.33 provenance is not validated")
    if set(depth_prov.get("p218_consistency", {})) != {f"{s}_{seed}" for s in ("300M", "650M") for seed in SEEDS}:
        raise RuntimeError("P2.33 run coverage incomplete")
    if not all(v.get("match") for v in depth_prov["p218_consistency"].values()):
        raise RuntimeError("P2.18 consistency gate failed")
    if sha256(args.probe) != EXPECTED["probe"]:
        raise RuntimeError("probe ledger SHA256 mismatch")
    rows = [json.loads(line) for line in args.probe.read_text().splitlines() if line.strip()]
    profiles = ledger_profiles(rows)

    for scale, block in verdict["five_scale_table"].items():
        for anchor in block["runs"]:
            prof = profiles[anchor["run"]]
            if prof["best"]["layer"] != anchor["best_layer"] or abs(prof["best"]["f1"] - anchor["f1"]) > 1e-9:
                raise RuntimeError(f"scale anchor mismatch: {anchor['run']}")
    p1_anchors = {"100M": (16, 0.3192), "300M": (18, 0.4026), "650M": (27, 0.4585)}
    for scale, (layer, f1) in p1_anchors.items():
        if p1[scale]["best"]["layer"] != layer or abs(p1[scale]["best"]["f1"] - f1) > 1e-9:
            raise RuntimeError(f"P1 anchor mismatch: {scale}")

    recovered_runs = {
        scale: {seed: depth["per_run"][f"{scale}_{seed}"] for seed in SEEDS}
        for scale in ("300M", "650M")
    }
    summary = {
        "task": "T-P2.79",
        "status": "completed",
        "cohorts_kept_separate": True,
        "recovered_cross_seed_lock": {scale: locked_analysis(runs) for scale, runs in recovered_runs.items()},
        "recovered_fixed_layers": {scale: fixed_layer_table(runs, (7, 24, 27)) for scale, runs in recovered_runs.items()},
        "original_650M_fixed": {
            "L8": layer_value(profiles["RNA-Sc-650M_s17"], 8),
            "L27": layer_value(profiles["RNA-Sc-650M_s17"], 27),
        },
        "original_scale_lock": {scale: original_scale_lock(profiles, scale) for scale in ("1M", "10M", "30M", "100M")},
        "p1_transport": {
            scale: p1_transport(
                profiles[f"RNA-Sc-{scale}_s17"],
                {"layers": p1[scale]["all_layers"], "best": p1[scale]["best"]},
            )
            for scale in ("100M", "300M", "650M")
        },
        "trajectory_10M": trajectory_lock(profiles),
        "sample_split_half": {
            "status": "NOT_EXECUTABLE_FROM_EXISTING_AGGREGATES",
            "reason": "per-sample predictions are unavailable",
        },
    }
    summary["original_650M_fixed"]["L8_minus_L27"] = summary["original_650M_fixed"]["L8"] - summary["original_650M_fixed"]["L27"]
    traj = summary["trajectory_10M"]
    p1_650 = summary["p1_transport"]["650M"]
    fixed_650 = summary["recovered_fixed_layers"]["650M"]
    deep_minus_shallow = [
        fixed_650[seed]["L24"] - fixed_650[seed]["L7"] for seed in SEEDS
    ]
    summary["decision_readout"] = {
        "recovered_650M_L24_minus_L7_per_seed": deep_minus_shallow,
        "recovered_650M_deep_positive_seeds": int(sum(v > 0 for v in deep_minus_shallow)),
        "original_650M_shallow_endpoint_preserved_at_fixed_L8_vs_L27": summary["original_650M_fixed"]["L8_minus_L27"] > 0,
        "p1_650_deep_shift_preserved_at_fixed_L27_vs_L8": p1_650["derna_L27_minus_L8"] > 0,
        "trajectory_10M_erosion_preserved_at_locked_L11": traj["locked_peak_to_terminal"] < 0,
        "main_paper_downgrade_requires_user_review": True,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / "summary.json", summary)
    (args.out / "report.md").write_text(make_report(summary))
    numbers = flatten_numbers(summary)
    with (args.out / "numbers.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["section", "item", "value", "unit", "note"])
        writer.writeheader()
        writer.writerows(numbers)
    provenance = {
        "task": "T-P2.79",
        "status": "validated",
        "created_unix": time.time(),
        "script_sha256": sha256(Path(__file__)),
        "inputs": {
            "depth": {"path": str(args.depth), "sha256": sha256(args.depth)},
            "depth_provenance": {"path": str(args.depth_provenance), "sha256": sha256(args.depth_provenance)},
            "probe": {"path": str(args.probe), "sha256": sha256(args.probe)},
            "p1": {"path": str(args.p1), "sha256": sha256(args.p1)},
            "verdict": {"path": str(args.verdict), "sha256": sha256(args.verdict)},
        },
        "prereg": {"path": str(args.prereg), "sha256": sha256(args.prereg)},
        "assertions": {
            "source_hashes": True,
            "p233_p218_consistency": True,
            "scale_anchors": True,
            "p1_anchors": True,
            "trajectory_anchors": True,
        },
    }
    atomic_json(args.out / "provenance.json", provenance)
    print(json.dumps(summary["decision_readout"], ensure_ascii=False, indent=2))
    print("P2_79_DONE", args.out)


if __name__ == "__main__":
    main()
