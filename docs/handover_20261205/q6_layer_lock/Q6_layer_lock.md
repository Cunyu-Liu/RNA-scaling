# Q6 layer-lock reanalysis

## Purpose

Separate a budget-associated change in the frozen representation from a change in the layer selected by the downstream probe. The current P2.11/P2.12 analysis scans every layer on `family_test` and reports the highest F1, so its budget difference mixes representation, layer migration and test-set selection.

## Frozen inputs

- Models and checkpoints already used by P2.11/P2.12.
- The recovered family split used by those paired measurements.
- The same 2B and 5.9B exposure arms, probe seeds and data-subset seeds.
- The same probe architecture, optimizer, epochs and class mapping.

## Fixed evaluation split

Use one deterministic sequence-level split of `family_test` into `layer_selection` and `locked_evaluation`, with the same sequence indices for every budget arm, model scale and probe seed. Stratify by class when the class count permits. Record the indices and their hash in the output manifest.

## Procedure

1. Fit the probe for every candidate layer on `family_validation` and use `layer_selection` only to choose the layer and threshold for each model scale and probe seed.
2. Freeze that selected layer and threshold.
3. Recompute F1 on `locked_evaluation` for both exposure arms using the same sequences.
4. Report the locked-layer paired difference `F1(5.9B) − F1(2B)` with sequence bootstrap confidence intervals and the ten measurement pairs per scale.
5. Report the current best-layer result separately as a sensitivity analysis. It cannot replace the locked-layer result.

## Decision rule

- If the locked-layer effect keeps its sign and its paired interval excludes zero at a scale, the result supports a stronger supply-side interpretation at that scale.
- If the locked-layer effect changes sign or loses the direction seen under best-layer selection, rewrite the result as exposure-dependent readout accessibility.
- If the locked-layer interval is wide, retain the direction as exploratory and do not claim a scale law.

## Reporting boundary

This reanalysis tests layer-selection bias. It does not create training-seed replication, repair the recovered split into an exact original split, or identify a universal optimal budget.

## Implementation status (2026-12-06, revised before run)

The implementation is in `补证_P2_20261125/staging/q6_layer_lock.py`, with paired aggregation in `补证_P2_20261125/staging/q6_layer_lock_pair.py`. Before execution, the scripts were corrected to match P2.11 exactly: 20k validation and 4k test subsets with the same `data_seed`/`data_seed+1000` sampling, class-stratified selection/locked halves, saved sequence indices and per-sequence predictions, and sequence-level bootstrap 95% CIs for both locked-layer and best-full paired effects. Pairing now checks the index hash and truth order for every `(data_seed, probe_seed)` key rather than only one top-level hash.

Local syntax checks, a synthetic bootstrap test, and remote syntax checks all pass. The scripts have not been run because both remote GPUs are occupied by the active 650M s29 and s43 training jobs. The existing best-layer summaries must not be relabeled as locked-layer results. The output remains pending until a GPU is released and the eight 2B/5.9B arm runs finish with matching per-key index hashes.
