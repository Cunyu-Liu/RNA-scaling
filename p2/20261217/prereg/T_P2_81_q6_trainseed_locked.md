# T-P2.81 30M training-seed budget arm — execution addendum (2026-12-17)

This addendum supersedes the endpoint paragraph of `docs/prereg/P2_35_Q6_trainseed_factorial.md` while preserving its six-run design. It implements the user-selected 30M cell with a locked-layer primary endpoint.

## Shared runs and non-duplication

- 30M 2B runs for seeds 17/29/43 are stored in `runs_q6fact/RNA-Sc-30M_s{seed}_b2B/` and are shared with T-P2.82. They are trained once.
- 30M 5.9B runs for seeds 17/29/43 are stored in `runs_q6fact/RNA-Sc-30M_s{seed}_b59/`.
- Existing s17 weights outside this recovered-split queue are not relabeled as recovered-split replicates.

## Training

Fixed recovered corpus `release22_split_8080_recovered.parquet` (SHA-256 `bc6dc8772040866b874a8e1367ff868aac525466b5255bf3d010dbf17ca2f658`), same `rna_sc.train` recipe, budgets 1,900,122,218 and 5,900,000,000 nt, seeds 17/29/43. Resume is allowed only from the latest checkpoint in the same run directory. Manifests must be DONE/budget-complete with zero CPU fallback. Because validation runs every 100,000,000 nt, the terminal validation may be up to one interval below budget; it is accepted only when `budget_nt - val_interval_nt <= terminal_validation_nt <= final_nt`.

## Primary locked-layer endpoint

Use the existing Q6 layer-lock protocol: 30k validation / 6k test pools, 20k/4k subsets, data seeds 17/29, probe seeds 17/29/43/61/79, class-stratified selection/locked halves with identical indices across budget arms. For each measurement pair, select the layer on the selection half and evaluate the locked half. The primary effect is the training-seed-paired `5.9B − 2B` locked-half macro-F1 difference.

Report per-seed effects, mean ± sample SD, sign count, and per-pair sequence-bootstrap 95% CIs. The best-full result is sensitivity only.

## Decision rule

Preserve the Q6 causal/gating wording for the 30M cell only if all three training-seed effects have the same sign as the existing measurement-repeat direction (negative), or if the mean training-seed effect has a 95% CI lower bound above zero for a positive claim. Otherwise downgrade to measurement-repeat-level evidence and report the exact signs. No test-driven retuning is allowed.

## Outputs

`results/P2_81_Q6_trainseed_locked/` with six arm JSON files, paired summary, provenance and SHA-256 manifest. Training checkpoints remain under `runs_q6fact/` on NFS.
