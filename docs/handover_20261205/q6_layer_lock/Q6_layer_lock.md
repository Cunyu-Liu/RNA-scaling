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

A class with exactly one sequence in a 4k subset is assigned deterministically to the selection half and recorded as `singleton_classes_assigned_to_selection`; such classes are absent from the locked half and are therefore skipped by the existing macro-F1 convention. This implements the preregistered “stratify when class count permits” rule without changing any sequence indices across arms.

Local syntax checks, a synthetic bootstrap test, and remote syntax checks all pass. The first 30M_2B run stopped before writing output because data_seed=29 contained a singleton class; the deterministic singleton rule above was added. The 30M/100M/300M arms then completed, but the first 650M_2B attempt hit CUDA OOM during full-layer state collection with the default `batch_nt=8192`. State collection now uses `batch_nt=2048`; this changes only batching, not sequence indices or pooled states. The driver skips existing complete JSON files and resumes with the two 650M arms. The existing best-layer summaries must not be relabeled as locked-layer results. The output remains pending until a GPU is released and the eight 2B/5.9B arm runs finish with matching per-key index hashes.
