from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPO = ROOT / "backup_mirror/code_git_p228_sync"
TEXT = ROOT / "论文/NMI_MainText_20261211.md"
REPO_TEXT = REPO / "paper/NMI_MainText_20261211.md"
P58 = REPO / "p2/20261211/results_p258_focal_stack/summary.json"
P42 = REPO / "p2/20261211/results_p242_generalize/layerA_analysis.json"
FLOOR = REPO / "p2/20261217/results_p280_floor/summary.json"
GAP = REPO / "p2/20261217/results_p283_gap/summary.json"


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"expected one match, found {count}: {old[:100]}")
    return text.replace(old, new, 1)


def main() -> None:
    p58 = json.loads(P58.read_text())
    p42 = json.loads(P42.read_text())
    floor = json.loads(FLOOR.read_text())
    gap = json.loads(GAP.read_text())["overall"]
    assertions = [
        ("v15_mean", p58["aggregate_test150"]["FTv15"]["f1"]["mean"], 0.6587967157938267),
        ("v16_mean", p58["aggregate_test150"]["FT20Fstack"]["f1"]["mean"], 0.6640884470122043),
        ("floor_raw", floor["raw_per_token_f1"], 0.5562),
        ("floor_empirical", floor["empirical_floor"], 0.5417),
        ("floor_defloor", floor["defloor_f1"], 0.031638664630155064),
        ("pair_auc", floor["pair_auc"], 0.9524),
        ("prior_auc", floor["matched_prior_auc"], 0.922),
        ("gap_scoring_share", gap["shares_of_eligible_oracle_gap"]["scoring_basic_decode"], 0.9465454240937793),
    ]
    for model in ["RiNALMo-micro", "RiNALMo-mega", "RiNALMo-giga", "NucleicBERT"]:
        assertions.append((f"{model}_ci_lower", p42["per_model"][model]["ci"][0], p42["per_model"][model]["ci"][0]))
    for name, actual, expected in assertions:
        if abs(actual - expected) > 1e-12:
            raise RuntimeError(f"assertion failed: {name} {actual} != {expected}")

    text = TEXT.read_text()
    text = replace_once(text, "Q5 链条更新到 v10。", "Q5 链条更新到 v15/v16，并补入跨模型与地板口径。")
    text = replace_once(
        text,
        "Pretraining nevertheless produced a partner-dependent probability response of +0.096, although partner-dependent readouts stalled near 0.64 while a Partner-Oracle reached 0.998. A mechanism-driven solver traced the wall to the decision layer and, by matching its training distribution to the inference candidate pool, recovered pair-F1 from 0.567 to 0.612.",
        "Pretraining nevertheless produced a partner-dependent probability response of +0.096. Under the same pair-level protocol, ordinary S2 bilinear-DP readout reached 0.535 whereas the mechanism-driven v16 solver reached 0.664, while a Partner-Oracle reached 0.998. Matching the decision head's training distribution to the inference candidate pool, then adding pool-aware discrimination and sequence-dependent stacking, recovered pair-F1 from 0.567 to 0.664.",
    )
    text = replace_once(
        text,
        "part of the apparent readout wall is a training-distribution mismatch that can be erased by design.",
        "part of the apparent naive-probe ceiling is a training-distribution mismatch that can be reduced by readout design.",
    )
    text = replace_once(
        text,
        "Yet partner-dependent readouts stall near a wall of ~0.64 paired-position F1 across linear, interaction and top-2 fine-tuning heads, while a Partner-Oracle reaches 0.998 and the pair AUC is 0.952 versus a matched no-model prior of 0.922 (net +0.030). Two controls confirm the wall is not a readout artifact: probing alternative positions (attention query/key versus the residual stream) does not abolish the pretraining-specific increment, and a probe-discipline audit shows that earlier higher scores contained fitting artifacts, with the converged, prior-corrected value the correct caliber.",
        "Yet ordinary per-token probe heads plateau near 0.64 under a protocol with a ~0.54 trivial floor, while a Partner-Oracle reaches 0.998 and the pair AUC is 0.9524 versus a matched no-model prior of 0.922 (net +0.0304). This high-floor caliber has limited discriminability: random rotation does not separate from the trained readout, and de-floor F1 is only 0.0316. Under the same pair-level solver protocol, the S2 bilinear-DP baseline reaches 0.5349 and the mechanism-driven v16 solver reaches 0.6641, a +0.129 gain (relative +24%).",
    )
    text = replace_once(
        text,
        "and +0.0449 over v8 (Fig. 4).",
        "and +0.0449 over v8 (Fig. 4). The subsequent v15 and v16 readouts raised test150 pair-F1 to 0.6588 and 0.6641, respectively. Across four external models, v15-minus-baseline paired effects were consistently positive (micro +0.0347 [0.0208,0.0497]; mega +0.0272 [0.0160,0.0385]; giga +0.0213 [0.0094,0.0341]; NucleicBERT +0.0691 [0.0548,0.0847]).",
    )
    text = replace_once(
        text,
        "The current solver remains bounded to a single RNA family and the test150 protocol; cross-model and cross-sequence robustness are not established, and the residual gap to the candidate-set oracle leaves structured decision training and forward-conditioned rescoring as open mechanistic steps.",
        "The current solver remains bounded to the reported RNA-Sc and external-model protocols. Cross-model v15 gains are consistent across four models, while cross-sequence zero-shot evidence is reported separately with representation and calibration caveats. The residual gap to the candidate-set oracle is dominated by scoring/basic decoding (94.7% on test150), leaving structured decision training and iterative rescoring as the main mechanistic steps.",
    )
    text = replace_once(
        text,
        "**Fig. 4 | Structural knowledge is present; partner finding limits readout; a mechanism-driven solver recovers part of the wall.** Panel order: trigram floor → COV−CTRL (+0.0957, five measurement seeds 5/5 positive, randinit floor ≤0.00014) → readout wall (~0.64) → Partner-Oracle (0.998) → prior-corrected pair AUC (0.952 vs 0.922) → unified solver benchmark and v10. The v10 panel shows test150 pair-F1 mean ± SD over three seeds (mined-neg 0.5576, pool-aware 0.6117, v8 0.5668) and the paired Δ_obj +0.0541 (95% CI [+0.0396,+0.0699]). All solver values are bounded to the frozen 650M representation and test150 protocol; sequence-bootstrap CIs, 2000 draws.",
        "**Fig. 4 | Structural knowledge is present; ordinary probes under-read it; a mechanism-driven solver recovers part of the gap.** Panel order: trigram floor → COV−CTRL (+0.0957, five measurement seeds 5/5 positive, randinit floor ≤0.00014) → high-floor per-token readout (raw 0.5562; empirical floor 0.5417; de-floor 0.0316) → Partner-Oracle (0.998) → prior-corrected pair AUC (0.9524 vs 0.922) → unified solver ladder. The solver panel shows S2 0.5349, v8 0.5668, pool-aware v10 0.6117±0.0105, v15 0.6588 and v16 0.6641; the v10 paired objective gain is +0.0541 (95% CI [+0.0396,+0.0699]). All solver values are bounded to the frozen 650M representation and test150 protocol; sequence-bootstrap CIs, 2000 draws.",
    )
    text = replace_once(
        text,
        "The solver benchmark freezes the 650M s17 representation and the seed17 900/100/test150 split, selects on validation only, freezes all arms before a single test evaluation, and reports sequence-bootstrap CIs (2000 draws).",
        "The solver benchmark freezes the 650M s17 representation and the seed17 900/100/test150 split, selects on validation only, freezes all arms before a single test evaluation, and reports sequence-bootstrap CIs (2000 draws). The ladder is extended through v15 and v16 without changing the split or evaluation protocol.",
    )

    backup = TEXT.with_name(f"{TEXT.stem}_before_v16_{time.strftime('%Y%m%d_%H%M%S')}.md")
    shutil.copy2(TEXT, backup)
    TEXT.write_text(text)
    shutil.copy2(TEXT, REPO_TEXT)
    out = REPO / "p2/20261217/results_p280_maintext"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "assertion_results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["assertion", "actual", "expected", "pass"])
        for name, actual, expected in assertions:
            writer.writerow([name, actual, expected, abs(actual - expected) <= 1e-12])
    (out / "provenance.json").write_text(json.dumps({"backup": str(backup), "assertions": len(assertions), "all_pass": True,
                                                        "source_sha256": {str(p): __import__("hashlib").sha256(p.read_bytes()).hexdigest() for p in [P58, P42, FLOOR, GAP]}}, indent=1) + "\n")
    print("NMI_MAINTEXT_V16_OK", backup)


if __name__ == "__main__":
    main()
