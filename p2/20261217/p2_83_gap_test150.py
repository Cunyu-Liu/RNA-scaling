from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED = {
    "p58": "68bebab58294c91c91feb029ee696be48a1896f210812cf6819d878d42b9e91b",
    "p45": "eaeb07ed2fbae838fa9aef88b6105e70eb2ae2b14eedc82de07ddb458a5c5ebf",
    "p25": "0ef56046efee03f62da22b51a101ffaa62915756bb77b58937bdc537120de0b5",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path, expected: str) -> list[dict]:
    if sha256(path) != expected:
        raise RuntimeError(f"hash mismatch: {path}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def f1(pred: set[tuple[int, int]], true: set[tuple[int, int]]) -> float:
    tp = len(pred & true)
    denom = len(pred) + len(true)
    return 2 * tp / denom if denom else 0.0


def decompose(p58: list[dict], p45: list[dict]) -> dict:
    stack = {(r["seed"], r["index"]): r for r in p58 if r["arm"] == "FT20Fstack"}
    no_stack = {(r["seed"], r["index"]): r for r in p45 if r["arm"] == "FT20F"}
    if len(stack) != 450 or len(no_stack) != 450 or set(stack) != set(no_stack):
        raise RuntimeError("P2.45/P2.58 coverage mismatch")
    rows = []
    for key in sorted(stack):
        a, b = stack[key], no_stack[key]
        if a["true"] != b["true"] or a["candidate"] != b["candidate"]:
            raise RuntimeError(f"prediction alignment mismatch: {key}")
        true = {tuple(p) for p in a["true"]}
        eligible = {p for p in true if p[1] - p[0] >= 4}
        candidate = {tuple(p) for p in a["candidate"]}
        coracle = eligible & candidate
        elig_f1 = f1(eligible, true)
        coracle_f1 = f1(coracle, true)
        ns_f1 = float(b["f1"])
        st_f1 = float(a["f1"])
        rows.append({"seed": key[0], "index": key[1], "eligible_oracle_f1": elig_f1,
                     "candidate_oracle_f1": coracle_f1, "no_stack_f1": ns_f1,
                     "stacked_f1": st_f1, "candidate_recall_loss": elig_f1 - coracle_f1,
                     "scoring_basic_decode_loss": coracle_f1 - ns_f1,
                     "global_decode_loss": ns_f1 - st_f1,
                     "eligible_oracle_gap": elig_f1 - st_f1,
                     "perfect_f1_gap": 1.0 - st_f1})
    keys = ["eligible_oracle_f1", "candidate_oracle_f1", "no_stack_f1", "stacked_f1",
            "candidate_recall_loss", "scoring_basic_decode_loss", "global_decode_loss",
            "eligible_oracle_gap", "perfect_f1_gap"]
    per_seed = {}
    for seed in [2701, 2702, 2703]:
        rr = [r for r in rows if r["seed"] == seed]
        per_seed[str(seed)] = {k: float(np.mean([r[k] for r in rr])) for k in keys}
    overall = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    if abs(overall["stacked_f1"] - 0.6640884470122043) > 1e-9:
        raise RuntimeError(f"v16 reproduction failed: {overall['stacked_f1']}")
    gap = overall["eligible_oracle_gap"]
    overall["shares_of_eligible_oracle_gap"] = {
        "candidate_recall": overall["candidate_recall_loss"] / gap,
        "scoring_basic_decode": overall["scoring_basic_decode_loss"] / gap,
        "global_decode": overall["global_decode_loss"] / gap,
    }
    overall["decision"] = {
        "scoring_priority": bool(overall["shares_of_eligible_oracle_gap"]["scoring_basic_decode"] >= 0.70),
        "recall_parallel_priority": bool(overall["shares_of_eligible_oracle_gap"]["candidate_recall"] >= 0.20),
        "global_decoder_gain": overall["global_decode_loss"] < 0,
    }
    return {"per_seed": per_seed, "overall": overall, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p58", type=Path, required=True)
    ap.add_argument("--p45", type=Path, required=True)
    ap.add_argument("--p25", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    p58 = load_rows(args.p58, EXPECTED["p58"])
    p45 = load_rows(args.p45, EXPECTED["p45"])
    p25 = json.loads(args.p25.read_text())
    if sha256(args.p25) != EXPECTED["p25"]:
        raise RuntimeError("P2.25 hash mismatch")
    result = decompose(p58, p45)
    result["task"] = "T-P2.83 stage-1 test150 gap decomposition"
    result["p25_reference"] = {r["K"]: {"recall": r["candidate_recall_eligible"], "oracle": r["candidate_set_oracle_f1_eligible"]} for r in p25["results"]}
    result["input_sha256"] = EXPECTED
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    with (args.out / "numbers.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["metric", "value"])
        for key, value in result["overall"].items():
            if isinstance(value, (int, float)):
                writer.writerow([key, value])
    o = result["overall"]
    report = f"""# T-P2.83 test150 selection-gap decomposition

| Quantity | Value |
|---|---:|
| Eligible oracle F1 | {o['eligible_oracle_f1']:.4f} |
| K20 candidate oracle F1 | {o['candidate_oracle_f1']:.4f} |
| No-stack FT20F F1 | {o['no_stack_f1']:.4f} |
| Stacked v16 F1 | {o['stacked_f1']:.4f} |
| Candidate-recall loss | {o['candidate_recall_loss']:.4f} |
| Scoring/basic-decoding loss | {o['scoring_basic_decode_loss']:.4f} |
| Global-decoding loss (negative = gain) | {o['global_decode_loss']:.4f} |
| Eligible-oracle gap | {o['eligible_oracle_gap']:.4f} |
| Perfect-F1 gap | {o['perfect_f1_gap']:.4f} |

Shares of the eligible-oracle gap: candidate recall {o['shares_of_eligible_oracle_gap']['candidate_recall']:.1%}, scoring/basic decoding {o['shares_of_eligible_oracle_gap']['scoring_basic_decode']:.1%}, global decoding {o['shares_of_eligible_oracle_gap']['global_decode']:.1%}.

Decision: scoring/basic decoding is the dominant loss; candidate recall is secondary; GC stacking provides a small gain over no-stack decoding. Prioritize hard-negative/listwise/pairwise readout training and iterative rescoring.
"""
    (args.out / "report.md").write_text(report)
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
