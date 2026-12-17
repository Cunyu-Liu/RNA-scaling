# T-P2.78 ordinary probes vs mechanism-driven solvers — frozen preregistration (2026-12-17)

## Scope

Compare ordinary probe heads with mechanism-driven solvers under matched frozen representations and zero-shot protocols. The primary backbone is RiNALMo-giga; RNA-Sc-650M is the second anchor. Cross-model ordinary-probe controls are added for RiNALMo-micro/mega/giga and NucleicBERT on bpRNA test150.

## Protocol audit and correction

A pre-run audit found that the historical P2.65 giga fast/MEA scripts trained and calibrated on the P2.42 cache layers `[29,30,31,32]` but encoded target datasets with `[11,16,22,32]`. The source hashes are `52cac324…4fc51f` and `237101b0…a5ae3a`; the cache manifest hash is `0050ec1f…95a3ae`. This is a representation mismatch.

Before the confirmatory T-P2.78 comparison, the giga solver arms will be re-evaluated on target hidden states encoded with the same `[29,30,31,32]` layers as the frozen training/calibration cache. Historical P2.65 numbers remain in provenance as superseded for this comparison. RNA-Sc P2.65 already uses matching frozen layers `[9,14,18,27]` for candidate generation and baseline; v15/v16 additionally fine-tune top-4 layers and are therefore reported as the authorized second anchor with that caveat.

## Frozen ordinary-probe arms

All heads are trained on the existing bpRNA 900/100 split and selected on validation only.

1. **S0 linear position probe**: two-class linear position head, 3 epochs, AdamW lr=1e-3, weight decay=0.01, batch size 4096; constructive all-legal-pairs decode between predicted paired positions.
2. **S2 bilinear + DP**: bilinear scorer with distance prior, 3 epochs, 4 negatives per positive, validation-BCE epoch selection, validation-only threshold grid `[0,0.5,1,1.5,2,2.5]`, Nussinov DP.
3. **Naive pair-MLP (v7 recipe)**: JointMLP on pair features, hard-negative mining (3 negatives per positive), up to 60 epochs with patience 6, validation-BCE selection, validation-only threshold grid `[0,0.5,1,1.5,2]`, soft complementarity bonus 0.5 and DP. It has no pool-aware candidate restriction and no stacking/MEA.

Each arm uses seeds `{2701,2702,2703}`. Model and head initialization, negative sampling and data order are seeded per arm.

## Solver arms

- **Primary giga frozen solver**: re-evaluated `K20+GC+MEA` using the corrected target representation. `K10+GC` and `K20+GC` are secondary pre-specified arms.
- **RNA-Sc second anchor**: existing v16 focal K20+GC per-sequence results, with the top-4 fine-tuning caveat stated.
- **Cross-model primary same-frozen comparison**: `v10_frozen` pool-aware head versus each ordinary probe on test150. Historical `v15_ft_stack−baseline` remains a secondary observational anchor because v15 includes encoder fine-tuning.

## Evaluation and statistics

- Eight target datasets: ArchiveII, testsetB, Rfam-temporal, bpRNA-TS0, PDB-TS1/2/3/hard.
- Metrics: per-sequence pair-F1 macro mean; seed-mean per-sequence values are used for paired bootstrap CIs (2000 draws).
- For each dataset and probe arm, report solver−probe mean Δ and 95% paired CI.
- The 8-dataset mean Δ is the unweighted macro mean over datasets; its CI is a 2000-draw bootstrap over the eight dataset-level Δ values.
- Cross-model CIs use per-sequence paired bootstrap on test150.

## Pass criteria

- Primary giga comparison against S2 and against naive pair-MLP separately: solver F1 > probe F1 on at least 7/8 datasets, and the 8-dataset mean Δ CI lower bound >0.
- Cross-model same-frozen `v10_frozen` comparison: 4/4 models with Δ CI lower bound >0 against S2 and against naive pair-MLP separately.
- RNA-Sc v16 is descriptive as the second anchor; no additional pass threshold is imposed.
- Any failed criterion is reported as fail; no test-driven retuning or arm switching.

## Outputs

`results/P2_78_probe_solver/` on NFS, pulled locally with SHA-256 verification: `summary.json`, per-dataset/per-model JSON with per-seed and per-sequence F1, `report.md`, `numbers.csv`, `provenance.json`, and a comparison figure. Existing P2.65/P2.42 artifacts are never overwritten.
