# T-P2.82 recovered-split 1M–100M retest — frozen preregistration (2026-12-17)

## Question

Does the original-split 1M–100M scaling pattern, including the 30M→100M rise and the high-scale plateau direction, persist when all scales are evaluated on the same recovered split?

## Training design

Train 12 runs on the fixed recovered corpus `release22_split_8080_recovered.parquet` (SHA-256 `bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658`):

| Scale | Seeds | Budget |
|---|---|---|
| 1M | 17,29,43 | 1,900,122,218 nt |
| 10M | 17,29,43 | 1,900,122,218 nt |
| 30M | 17,29,43 | 1,900,122,218 nt |
| 100M | 17,29,43 | 1,900,122,218 nt |

The 30M 2B runs are shared with T-P2.81 and are not trained twice. All runs use the unchanged `rna_sc.train` recipe, zero CPU fallback, checkpoint resume only within the same run, and DONE/budget-complete manifests.

## Evaluation protocol

Use the P2.33/P2.35 recovered-split probe protocol: 20,000 family-validation and 4,000 family-test sequences, all layers, 8 epochs AdamW lr=1e-3 / weight decay=0.01 / batch 256, layer seed `17+layer`, macro-F1. The best layer is selected on family-test exactly as in the historical protocol and is reported with the existing descriptive layer-selection caveat. Each terminal checkpoint is evaluated once.

## Endpoints and decision rules

1. Per scale: three-seed mean ± sample SD of family macro-F1.
2. Primary slope: paired 30M→100M change per decade with a three-seed t(2) 95% CI. Compare with the original-split anchor `0.142 [0.104,0.180]` and saturation threshold ε=0.03.
3. Plateau direction: compare recovered 100M with existing recovered 300M/650M three-seed endpoints; report 100→300 and 300→650 increments and CIs where available.
4. Leakage sensitivity: report absolute F1 with and without the pre-existing +0.06 contamination upper-bound adjustment. The adjustment is a sensitivity bound, not a corrected score.
5. Pass for a unified recovered-split curve: 30→100M slope remains above ε=0.03, and the 100→300→650 increments support the same plateau direction within seed noise. Otherwise retain the split-qualified two-cohort wording.

No scale or seed is dropped. Negative or non-monotonic results are retained. Test/probe outputs are written once and blocked from silent reruns.

## Execution clarification frozen before results (2026-12-20)

For endpoint rule 3, “same plateau direction within seed noise” is operationalized as non-negative mean increments for both 100M→300M and 300M→650M. The paired per-seed increments and t(2) 95% CIs are reported for both contrasts. The unified-curve pass requires both this plateau-direction gate and the 30M→100M slope CI lower bound above epsilon = 0.03. This clarification uses no recovered-low-scale result.

## Fixed-layer sensitivity frozen before results (2026-12-21)

The pre-registered primary protocol remains unchanged. As a sensitivity to historical test-based layer selection, report the recovered 1M–100M curve at the lower middle layer `floor((n_layers - 1) / 2)` for every run, together with the paired 30M→100M t(2) slope and the mean max-minus-median layer-selection optimism. This sensitivity uses no recovered-low-scale result and does not replace the primary endpoint.

## Terminal validation clarification frozen before results (2026-12-21)

Training validates every 100,000,000 nt, so the final validation may be up to one validation interval below the declared budget. A run is budget-complete only when `status=DONE` and `final_nt >= budget_nt`; its terminal validation is the latest validation and must satisfy `budget_nt - val_interval_nt <= terminal_validation_nt <= final_nt`. CPU fallback must remain zero.

## Outputs

Checkpoints under `runs_recovered_lowscale/` (1M/10M/100M) and shared `runs_q6fact/` (30M). Probe results under `results/P2_82_recovered_lowscale/`: per-run JSON, scale summary, slope/plateau analysis, provenance and SHA-256 manifest.
