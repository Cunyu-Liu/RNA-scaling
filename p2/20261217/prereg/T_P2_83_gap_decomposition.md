# T-P2.83 stage-1 solver selection-gap decomposition — frozen preregistration (2026-12-17)

## Question

For the current best RNA-Sc v16 solver on bpRNA test150, how much of the gap to the candidate-set oracle is attributable to candidate recall, scoring/basic decoding, and global stacking/MEA decoding?

## Frozen diagnostic definitions

For each sequence and seed:

1. **Eligible oracle**: predict every true pair with legal distance `j−i≥4`; score against all true pairs.
2. **Candidate oracle**: predict true pairs that are present in the K20 candidate pool; score against all true pairs.
3. **No-stack solver**: the existing P2.45 FT20F focal K20 prediction with calibrated decision-matrix Nussinov decoding, without GC stacking.
4. **Stacked solver**: the existing P2.58 FT20Fstack prediction with GC stacking.

The additive decomposition of the eligible-oracle gap is:

- protocol/ineligible-pair residual = eligible oracle − candidate oracle;
- candidate-recall loss = eligible oracle − candidate oracle;
- scoring/basic-decoding loss = candidate oracle − no-stack solver;
- global-decoding loss = no-stack solver − stacked solver (negative means stacking improves F1).

The first two lines are the same quantity by construction; the protocol residual is reported separately so the three requested sources sum exactly to `eligible oracle − stacked solver`. The gap to perfect F1=1 is reported as `eligible oracle gap + protocol/ineligible residual`.

## Inputs and integrity gates

- P2.58 `predictions.jsonl`, SHA-256 `68bebab58294c91c91feb029ee696be48a1896f210812cf6819d878d42b9e91b`.
- P2.45 `predictions.jsonl`, SHA-256 `eaeb07ed2fbae838fa9aef88b6105e70eb2ae2b14eedc82de07ddb458a5c5ebf`.
- P2.25 `candidate_recall.json`, SHA-256 `0ef56046efee03f62da22b51a101ffaa62915756bb77b58937bdc537120de0b5`.
- Exactly 150 sequences × 3 seeds × 2 arms must be present; indices and true-pair sets must match between P2.45 and P2.58.
- Recompute v16 mean F1 and require agreement with `0.6640884470` within 1e-9.

## Decision rule

If scoring/basic-decoding loss is ≥70% of the eligible-oracle gap, prioritize hard-negative/listwise/pairwise readout training and iterative rescoring. If candidate-recall loss is ≥20%, candidate expansion is a parallel priority. Global decoding is interpreted from its signed contribution; a negative loss is a decoder gain, not a failure.

## Eight-dataset extension

After T-P2.78 produces representation-matched giga target caches, repeat the same decomposition on the eight target datasets using the corrected K20 candidate pool, no-stack MFE and K20+GC+MEA outputs. No additional encoder forward pass is needed. The extension is diagnostic and does not change the frozen test150 endpoint.

## Outputs

NFS `results/P2_83_gap_decomposition/`, pulled locally with SHA-256 verification: `summary.json`, `report.md`, `numbers.csv`, `provenance.json`, and a three-source attribution figure.
