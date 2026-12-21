# Supplementary material: knowledge supply, evaluation protocol and readout access shape transfer in RNA language models

Version 2026-12-20. This supplement records the completed evidence used by the main text. Ongoing experiments are listed separately and are not used to support any claim.

## S1. Controlled model family

| Nominal tier | Hidden width | Transformer layers | Main exposure | Factorial exposure |
|---|---:|---:|---:|---:|
| 1M | 64 | 18 | 2.0B nt | n/a |
| 10M | 192 | 20 | 2.0B nt | n/a |
| 30M | 480 | 12 | 2.0B nt | 5.9B nt |
| 100M | 576 | 23 | 2.0B nt | 5.9B nt |
| 300M | 1024 | 24 | 2.0B nt | 5.9B nt |
| 650M | 1408 | 28 | 2.0B nt | 5.9B nt |

All models used single-nucleotide ACGU tokenization, a 1024-nt context, 15% masking and the 80/10/10 replacement rule. Architecture, tokenizer and optimizer rule were fixed within each comparison.

## S2. Split cohorts and provenance

| Cohort | Scales | Training seeds | Evaluation pool | Permitted claim |
|---|---|---|---|---|
| Original split | 1M, 10M, 30M, 100M | s17, s29, s43 | original release22 cluster split | within-cohort scale trend |
| Original split | 300M, 650M | s17 | original release22 cluster split | single-seed descriptive endpoint |
| Recovered split | 300M, 650M | s17, s29, s43 | recovered cluster split | split-qualified extension |
| Recovered low-scale retest | 1M, 10M, 30M, 100M | s17, s29, s43 | recovered cluster split | in progress; not used in current claims |

The original and recovered splits differ in cluster topology. They are never concatenated into one causal curve. The original split had zero clusters and zero exact sequences spanning training, family-validation and family-test partitions. The recovered split is a declared extension with a known topology difference.

## S3. Family-classification results

| Scale | Cohort | Mean macro-F1 | Sample SD | Seeds |
|---|---|---:|---:|---|
| 1M | original | 0.1650 | 0.0131 | 3 |
| 10M | original | 0.1535 | 0.0173 | 3 |
| 30M | original | 0.2651 | 0.0162 | 3 |
| 100M | original | 0.3394 | 0.0147 | 3 |
| 300M | recovered | 0.3531 | 0.0046 | 3 |
| 650M | recovered | 0.3642 | 0.0092 | 3 |

The 10M decrease is a mean-level observation, with two of three paired seeds negative. The pre-registered 30M-to-100M slope is 0.142 macro-F1 per decade, 95% CI [0.104, 0.180]. Trained-minus-randinit differences range from +0.059 to +0.169, and trained-minus-moment-matched differences range from +0.029 to +0.147.

## S4. Protocol attribution

| Quantity | Value | Interpretation |
|---|---:|---|
| balanced random-minus-family gap at larger scales | approximately +0.44 | protocol-visible dividend |
| k-mer random-minus-family gap | +0.355 | reproduces most of the dividend |
| k-mer coverage of random dividend | approximately 105% | composition/family visibility dominates |
| initialization attribution | 11–18% | separable learned contribution remains |
| family LM minus LightGBM, 1M/10M | negative | classical baseline is competitive at small scale |
| family LM minus LightGBM, 30M–100M | positive | learned increment emerges at larger scale |

Balanced and mean-pool are bundled probe protocols. Their difference is not interpreted as a single class-weighting effect.

## S5. Locked-layer and supply interventions

| Intervention | Locked-layer result | Interpretation |
|---|---|---|
| P1 de-rRNA | L27 − L8 = +0.0625 | supported corpus-channel effect on readout location |
| 10M 0.5B to 1.9B | locked L11 Δ = −0.1398; own-best Δ = −0.0818 | supported task-specific attrition |
| 650M L24 − L7 | +0.0025 / +0.0468 / −0.0180 | seed-sensitive; layer-selection effect |
| corpus recipe, 30M | +7.93 pp | positive supply intervention |
| corpus recipe, 100M | +2.33 pp | positive, attenuated |
| corpus recipe, 300M | +0.63 pp | positive, attenuated |
| locked budget, 30M | −3.31 ± 2.15 pp | most consistent negative direction |
| locked budget, 100M | −2.46 ± 3.90 pp | exploratory |
| locked budget, 300M | +4.79 ± 3.07 pp | layer-selection sensitive |
| locked budget, 650M | +3.60 ± 3.58 pp | confidence interval crosses zero |

The current budget evidence uses fixed-weight measurement repeats. A 30M three-training-seed budget arm is in progress and is not used to strengthen the current claim.

## S6. Structural diagnostics

| Diagnostic | Value | Boundary |
|---|---:|---|
| 650M COV−CTRL, s17 | 0.0937 ± 0.0097 | five measurement seeds |
| 650M COV−CTRL, s29 | 0.0611 ± 0.0062 | five measurement seeds |
| 650M COV−CTRL, s43 | 0.0594 ± 0.0102 | five measurement seeds |
| randinit COV maximum | 0.0000796 | near-zero floor |
| pair-AUC | 0.9524 | matched no-model prior 0.922 |
| net pair-AUC | +0.0304 | prior-corrected signal |
| Partner-Oracle | approximately 0.998 | candidate-partner upper bound |
| candidate recall, K=10 | 0.893 | eligible true-partner recall |
| candidate recall, all | 0.993 | candidate supply is not the main bottleneck |

COV direction is positive across training seeds, but magnitude is seed-sensitive. The main text does not claim training-seed-invariant magnitude.

## S7. Unified solver benchmark

| Arm | test150 pair-F1 | Note |
|---|---:|---|
| S2 bilinear-DP | 0.5349 | ordinary readout baseline |
| v8 calibrated | 0.5668 | validation-only calibration |
| mined-negative objective | 0.5576 | P2.32 control |
| pool-aware objective | 0.6117 | P2.32 intervention |
| v15 | 0.6588 | extension |
| v16 | 0.6641 | numerical maximum; v16−v15 CI crosses zero |

The pool-aware-minus-mined-negative effect is +0.0541, 95% CI [+0.0396, +0.0699], with three of three seeds favoring pool-aware. The v16-minus-v15 effect is +0.0053, 95% CI [−0.0062, +0.0178].

## S8. Corrected RiNALMo-giga eight-dataset comparison

All values are three-seed macro pair-F1. Training, calibration and target encoding used layers [29, 30, 31, 32].

| Dataset | n | baseline | S2 | naive | K20+GC | MEA |
|---|---:|---:|---:|---:|---:|---:|
| ArchiveII | 2466 | 0.8059 | 0.8033 | 0.8176 | 0.8330 | 0.7822 |
| testsetB | 428 | 0.6422 | 0.5904 | 0.6267 | 0.6702 | 0.5636 |
| Rfam-temporal | 436 | 0.7049 | 0.6971 | 0.7214 | 0.7569 | 0.7021 |
| bpRNA-TS0 | 1171 | 0.5224 | 0.4930 | 0.5166 | 0.5607 | 0.4726 |
| PDB-TS1 | 63 | 0.5914 | 0.5808 | 0.6144 | 0.6169 | 0.6081 |
| PDB-TS2 | 39 | 0.5749 | 0.6006 | 0.6418 | 0.6970 | 0.7054 |
| PDB-TS3 | 19 | 0.5017 | 0.4933 | 0.5079 | 0.5427 | 0.5544 |
| PDB-TS-hard | 28 | 0.5134 | 0.4842 | 0.5412 | 0.5624 | 0.5107 |

K20+GC exceeds S2 in 8/8 datasets, macro Δ = +0.0621, 95% CI [+0.0472, +0.0766]. It exceeds the naive pair-MLP in 8/8 datasets, macro Δ = +0.0315, 95% CI [+0.0197, +0.0423]. MEA exceeds S2 in 5/8 datasets and its macro confidence interval crosses zero.

Per-sequence paired bootstrap gave the following intervals after averaging the three seeds within each dataset:

| Dataset | K20+GC−S2 mean [95% CI] | K20+GC−naive mean [95% CI] |
|---|---|---|
| ArchiveII | +0.0297 [+0.0275,+0.0319] | +0.0154 [+0.0134,+0.0172] |
| testsetB | +0.0798 [+0.0718,+0.0880] | +0.0435 [+0.0367,+0.0501] |
| Rfam-temporal | +0.0597 [+0.0522,+0.0668] | +0.0355 [+0.0293,+0.0416] |
| bpRNA-TS0 | +0.0677 [+0.0615,+0.0740] | +0.0441 [+0.0383,+0.0499] |
| PDB-TS1 | +0.0361 [+0.0143,+0.0581] | +0.0025 [−0.0226,+0.0268] |
| PDB-TS2 | +0.0965 [+0.0473,+0.1487] | +0.0553 [+0.0138,+0.0992] |
| PDB-TS3 | +0.0494 [+0.0093,+0.0844] | +0.0347 [+0.0119,+0.0603] |
| PDB-TS-hard | +0.0782 [+0.0450,+0.1110] | +0.0212 [−0.0181,+0.0618] |

BPfold and RNAfold remain stronger overall in the dedicated-model comparison. The table below reports every dataset rather than relying on the macro mean. Current corrected-giga K20+GC values are three-seed means; RNAfold is the deterministic MFE baseline and BPfold is the reported dedicated-model baseline. Deltas are descriptive and do not constitute a paired test against deterministic external models. Small n values for PDB-TS1/2/3/hard limit the precision of per-dataset inference.

| Dataset | n | Giga K20+GC | RNAfold-MFE | BPfold | Giga−RNAfold | Giga−BPfold |
|---|---:|---:|---:|---:|---:|---:|
| ArchiveII | 2466 | 0.8330 | 0.6796 | 0.8953 | +0.1533 | -0.0624 |
| testsetB | 428 | 0.6702 | 0.5430 | 0.7939 | +0.1273 | -0.1237 |
| Rfam-temporal | 436 | 0.7569 | 0.8259 | 0.8693 | -0.0691 | -0.1124 |
| bpRNA-TS0 | 1171 | 0.5607 | 0.5172 | 0.7336 | +0.0435 | -0.1729 |
| PDB-TS1 | 63 | 0.6169 | 0.7244 | 0.7749 | -0.1075 | -0.1580 |
| PDB-TS2 | 39 | 0.6970 | 0.8505 | 0.8173 | -0.1535 | -0.1203 |
| PDB-TS3 | 19 | 0.5427 | 0.7738 | 0.7485 | -0.2311 | -0.2058 |
| PDB-TS-hard | 28 | 0.5624 | 0.7480 | 0.7007 | -0.1856 | -0.1383 |

Macro means are 0.6550, 0.7078 and 0.7917 for giga K20+GC, RNAfold-MFE and BPfold. Giga exceeds RNAfold in 3/8 datasets and BPfold in 0/8 datasets.

## S9. Selection-gap decomposition

| Component | test150 share | Eight-dataset share | Decision |
|---|---:|---:|---|
| candidate recall loss | 9.0% | 2.3% | secondary lever |
| scoring/basic decode loss | 94.7% | 89.7% | primary lever |
| global stacking | +0.0119 gain | +0.0311 gain | small positive contribution |

The decomposition supports decision discrimination and calibration as the main targets. It does not support continued candidate-pool expansion as the primary strategy.

## S10. Reproduction and protocol gates

The frozen-artifact gate re-computed v15/v16 macro-F1, precision and recall from 900 prediction rows and corrected-giga per-dataset and macro means from eight datasets, five arms and three seeds. All 1,393 checks passed.

The sequence-overlap gate compared parsed P2.65 records for bpRNA test150 and bpRNA-TS0 after ACGU encoding, non-ACGU removal and 256-nt truncation. ID overlap, exact-sequence overlap and both reverse-complement overlap directions were all zero. Test150 and TS0 contained 150 and 1,171 unique sequences, with median lengths 79 and 102 nt, respectively.

Per-sequence paired bootstrap was applied to corrected-giga K20+GC minus S2 and minus the naive pair-MLP. The macro confidence intervals were [+0.0470, +0.0757] and [+0.0200, +0.0420], respectively. The naive comparison crossed zero on PDB-TS1 and PDB-TS-hard, consistent with their small sample sizes.

Calibration-set size was evaluated on RiNALMo-giga test150. The stored val[:25] calibration gave K20+GC F1 0.8022 ± 0.0152, whereas full 100-sequence validation calibration gave 0.8114 ± 0.0090. The mean paired difference was +0.0092 ± 0.0075 across three seeds. Seed-specific paired 95% confidence intervals were [−0.0064,+0.0161], [+0.0008,+0.0083] and [+0.0046,+0.0317]. The effect is therefore a small positive exploratory shift with mixed seed-level interval support.

## S11. Ongoing experiments excluded from current claims

| Task | Status at 2026-12-20 02:00 | Output not yet used |
|---|---|---|
| T-P2.82 recovered 1M–100M | 4/15 unique runs complete; 10M s29 running | unified recovered low-scale curve |
| T-P2.81 30M budget arm | shares 2B weights with T-P2.82; 5.9B arm queued | training-seed budget effect |

Current manuscript claims use only completed, frozen artifacts.

## S12. Provenance and code

- GitHub: https://github.com/Cunyu-Liu/RNA-scaling
- Reproduction gate: `p2/20261220/reproduction_gate.py`
- Reproduction report: `p2/20261220/results_reproduction_gate/reproduction_gate.md`
- Sequence-overlap audit: `p2/20261220/sequence_overlap_audit.py`
- Sequence-overlap report: `p2/20261220/results_protocol_audit/sequence_overlap_audit.json`
- Giga paired-CI audit: `p2/20261220/giga_paired_ci.py`
- Giga paired-CI report: `p2/20261220/results_protocol_audit/giga_paired_ci.json`
- Figure asset manifest: `p2/20261220/results_protocol_audit/figure_manifest.json`
- Composed main figures: `paper/main_figures_20261220/NMI_Figure_1.pdf` through `NMI_Figure_5.pdf`
- Compiled manuscript: `paper/NMI_MainText_主线重构_20261220.pdf`
- Review PDF with figures: `paper/NMI_Preprint_Review_20261220.pdf`
- PPT builder: `p2/20261220/build_mainline_deck.py`
- Shared result root: `/teams/HoulabData_1788502323/liucuniu/rna-sc-p2/results/`
- Local result mirror: `补证_P2_20261125/results/` and `p2/2026121x/`
