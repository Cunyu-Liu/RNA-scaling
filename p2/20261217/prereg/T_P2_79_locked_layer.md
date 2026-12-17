# T-P2.79 locked-layer reanalysis — frozen preregistration (2026-12-17)

## Scope and question

Reanalyse the existing Q4 layer evidence without new training or inference. The three preregistered questions are: (i) whether the high-scale shallow-readout pattern survives layer locking, (ii) whether the P1 de-rRNA layer shift survives cross-task layer transport and fixed-layer contrasts, and (iii) whether the 10M time-axis erosion survives a layer selected at the trajectory peak and then held fixed.

This is a reanalysis of aggregate per-layer macro-F1 profiles. It does not create new test-set evaluations of model checkpoints and does not select model hyperparameters.

## Frozen inputs and integrity gates

- P2.33 recovered-split profiles: `depth_profiles.json`, expected SHA-256 `70e3785391bdfa3e49e0c63615f66f615c22ce06c4dfdbd56911e9cae459fa54`; provenance must be `validated` and all six P2.18 consistency gates must pass.
- Original-split per-layer ledger: `probe_results.jsonl`, expected SHA-256 `a9bc5f93232ed51d094e66634e2609794e1221af6667d20beafc5a778e0e0315`.
- P1 de-rRNA profiles: `p1_derna_discriminator.json`, expected SHA-256 `d3d42da799f9c6db772c7ab205d1f2315a1f9cebead45eaad8af07a33fd5daea`.
- Original-split scale verdict: `s1_final_verdict.json`, expected SHA-256 `757b78ab77f2609ac294826b287d3bb6885fcb2a82e64de6d4a622800e460018`.
- The script must reproduce the adjudicated best-layer/F1 anchors for 1M/10M/30M/100M/650M s17, the P1 anchors (100M L16, 300M L18, 650M L27), and the 10M peak/terminal anchors (0.2549 at 0.5B nt; 0.1731 at 1.9B nt).

## Analyses

### A. Recovered 300M/650M cross-seed layer lock

For each target training seed, select the layer that maximizes the mean profile of the other two seeds on a common relative-depth grid, map that relative depth to the target model's nearest absolute layer, and evaluate the held-out seed at that locked layer. Report selected layer, locked F1, own-best F1, and transport loss. Also report the all-seed mean-profile layer as a descriptive sensitivity analysis.

### B. Fixed-layer controls

Report recovered 300M/650M F1 at pre-specified L7, L24 and L27 where the layer exists. Report original-split 650M s17 at L8 and L27. The purpose is to test whether the shallow endpoint is a stable model property or a seed/split-dependent argmax.

### C. Original-split scale heatmap lock

For 1M/10M/30M/100M, perform the same leave-one-seed-out lock within scale. For 300M/650M, only original-split s17 is available; report fixed-layer values and explicitly mark cross-seed locking as unavailable. Do not merge original-split and recovered-split profiles.

### D. P1 cross-task transport and fixed layers

For each scale, select the full-class best layer and evaluate the de-rRNA profile at that same layer; then select the de-rRNA best layer and evaluate the full-class profile at that layer. Report both transport losses and the pre-specified L8/L27 contrast. This is a cross-task transport analysis, not an independent sample split, because both profiles use the same evaluation pool.

### E. 10M trajectory temporal lock

Select L11, the best layer at the 0.5B-nt peak, before examining later checkpoints; hold L11 fixed across the full 10M s17 trajectory and report peak-to-terminal change. L1 and L16 are descriptive fixed-layer sensitivities. Only one training seed has a full trajectory; no three-seed temporal claim is made.

### F. Sample split-half status

Sample split-half locked-layer evaluation requires per-sample predictions, which are absent from the aggregate profiles. This arm is therefore `NOT_EXECUTABLE_FROM_EXISTING_AGGREGATES`; no synthetic split-half result will be produced.

## Decision rules

- Preserve the high-scale shallow-readout statement only if the direction is consistent across recovered seeds at pre-specified fixed layers and is not primarily a single-seed/split argmax effect.
- Preserve the P1 shift statement if the de-rRNA L27 advantage over L8 remains positive and the full-to-de-rRNA cross-task transport loss is reported.
- Preserve the 10M erosion statement if the locked-L11 peak-to-terminal change is negative; retain the single-seed temporal caveat.
- Any weakened statement is reported as `layer-selection sensitive`; changing the main paper remains subject to user review.

## Outputs

`summary.json`, `report.md`, `numbers.csv`, and `provenance.json` under `results/P2_79_locked_layer/`. The script is deterministic and fail-closed. Results are written to the shared NFS, pulled locally, and verified by SHA-256 before documentation or PPT updates.
