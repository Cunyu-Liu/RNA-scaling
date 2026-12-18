from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.summary.read_text())
    ref = data["reference_s17"]
    rows = []
    for seed in ["29", "43"]:
        r = data["training_seeds"][seed]
        rows.append({"train_seed": seed, "mean": r["mean"], "sd": r["sd"],
                     "ci_low": r["ci95_t4"][0], "ci_high": r["ci95_t4"][1],
                     "positive_count": r["positive_count"], "within_s17_pm_2sd": r["within_s17_mean_pm_2sd"],
                     "pass": r["pass"]})
    result = {"reference_s17": {"mean": ref["trained_mean"], "sd": ref["trained_sd"]},
              "training_seeds": rows, "training_seed_robust": data["training_seed_robust"],
              "randinit": data["randinit"]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cov_training_seed_analysis.json").write_text(json.dumps(result, indent=1) + "\n")
    with (args.out / "cov_training_seed_numbers.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ["# T-P2.80 COV training-seed replication", "",
             f"s17 reference: {ref['trained_mean']:.6f} ± {ref['trained_sd']:.6f} (5 measurement seeds).", "",
             "| Train seed | Mean | SD | t(4) 95% CI | Positive | Within s17 ±2SD | Pass |",
             "|---|---:|---:|---|---:|---|---|"]
    for r in rows:
        lines.append(f"| s{r['train_seed']} | {r['mean']:.6f} | {r['sd']:.6f} | [{r['ci_low']:.6f},{r['ci_high']:.6f}] | {r['positive_count']}/5 | {r['within_s17_pm_2sd']} | {r['pass']} |")
    lines += ["", f"Training-seed robust: {data['training_seed_robust']}",
              f"Randinit mean/max: {data['randinit']['mean']:.8f}/{data['randinit']['max']:.8f}."]
    (args.out / "cov_training_seed_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
