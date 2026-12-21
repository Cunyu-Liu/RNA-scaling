# Knowledge supply, evaluation protocol and readout access shape transfer in RNA language models

## Abstract

Downstream scores of RNA language models combine information formed during pre-training with sequence similarity exposed by the evaluation split and limitations of the downstream readout. Here, using a controlled RNA-Sc model family, we separate these sources through family-isolated and random splits, composition baselines, initialization controls and structural readout diagnostics. A k-mer model reproduces a random-minus-family gap of approximately +0.355, whereas random-initialization and moment-matched controls explain only about 11–18% of the dividend. Pre-training therefore creates a real but bounded learned signal, while random-split scores largely reflect family and composition visibility. Covariation response, matched-prior pair-AUC and a partner oracle reveal detectable partner-dependent information in a frozen representation. Matching the decision-head training distribution to the inference candidate pool increases test150 pair-F1 from 0.5576 to 0.6117, with a paired gain of +0.0541 and a 95% confidence interval of [+0.0396, +0.0699]. Our findings provide a framework for interpreting RNA language-model transfer as a gated observable shaped by knowledge supply, evaluation protocol and readout access. The structural result is bounded to the frozen representation and test150 protocol and does not establish general structure-prediction superiority.

## Introduction

RNA language models learn representations from large unlabeled sequence collections and are increasingly evaluated on downstream classification and structure tasks1–4. A common interpretation is that a higher downstream score reflects more transferable knowledge. This interpretation is difficult to sustain when evaluation sequences remain related to training sequences, when simple composition statistics reproduce the split contrast, or when the downstream head cannot access information present in the representation5–8.

Three factors must therefore be distinguished. The evaluation protocol determines which sequence and family similarities are visible. Pre-training determines which signals are supplied. The readout determines which supplied signals become predictions. These factors can coexist within one benchmark score, making it unsafe to attribute the entire score to pre-training.

Current RNA benchmarks compare many models and tasks, but they rarely hold these factors fixed9–13. Family isolation, composition baselines, initialization controls and candidate-set upper bounds are seldom reported together14–17. This leaves two ambiguities. A random-split gain may reflect family visibility rather than family-level generalization. A low structural-probe score may reflect missing information or a readout that cannot use information already present. Scaling laws for language models provide a useful baseline, but their application to RNA transfer requires separate measurement of protocol and readout effects18–20.

Here we address these ambiguities in a controlled RNA-Sc family. We use family-isolated and random evaluation worlds, matched composition and initialization controls, scale and corpus interventions, covariation-based structural diagnostics and a frozen-representation solver benchmark. We ask whether observed transfer can be decomposed into protocol visibility, knowledge supply and readout access. We find that each factor can be intervened on separately and produces a distinguishable result within the tested protocols.

## Results

### Scale gains are learned but split-dependent

We first asked whether larger models provide more family-level transfer and whether the gain is produced by pre-training. In the original family split, three training seeds gave macro-F1 values of 0.1650 ± 0.0131, 0.1535 ± 0.0173, 0.2651 ± 0.0162 and 0.3394 ± 0.0147 for 1M, 10M, 30M and 100M models (Fig. 1). The 10M decrease is a mean-level observation, with two of three paired seeds negative. The pre-registered 30M-to-100M slope was 0.142 macro-F1 per decade, with a 95% confidence interval of [0.104, 0.180].

The 300M and 650M three-seed extensions use a recovered split and are reported as a separate cohort, with means of 0.3531 ± 0.0046 and 0.3642 ± 0.0092. The original and recovered splits differ in cluster topology and cannot be concatenated into one six-scale causal curve. The high-scale result is therefore a split-qualified extension.

Across the tested range, trained models outperform random-initialization and moment-matched controls. Trained-minus-randinit differences range from +0.059 to +0.169, and trained-minus-moment-matched differences range from +0.029 to +0.147. Random-model stress tests at 650M, 1.2B and 2.5B remain below the corresponding pre-trained 650M signal under the tested protocol. These comparisons show that pre-training forms a weight structure that cannot be replaced by architecture, initialization or low-order weight statistics. They do not imply that every component of the downstream score represents biological knowledge.

### Random-split gains are largely composition-level visibility

We next asked whether the random-split dividend represents family-level generalization. The random and family worlds contain the same sequences, but only the family world isolates test families from training families. The balanced-probe random-minus-family difference increases from approximately +0.055 at 1M to approximately +0.44 at larger scales (Fig. 2). A k-mer baseline reproduces a gap of about +0.355, approximately the full dividend under the corresponding protocol. Random-initialization and moment-matched controls explain only about 11–18% of the dividend.

The combined evidence supports a two-part interpretation. The random split makes family and composition similarity visible, which accounts for most of the large split dividend. Pre-training adds a smaller, separable learned contribution that is detectable in the trained-versus-control comparison. The family-level advantage over the classical baseline is negative at the two smallest scales and positive from 30M onward under the primary mean-pool protocol, but the exact values depend on the baseline and probe protocol. Balanced and mean-pool results are treated as bundled protocol comparisons rather than as a single class-weighting effect.

This result changes the meaning of a scale curve. A larger random-split score does not by itself establish stronger family-level transfer. The remaining question is where the learned family signal is accessible and how training exposure changes the readout location.

### Training exposure and corpus channels alter readout accessibility

The 10M training trajectory reaches a family-transfer maximum of 0.2549 near 0.5B nucleotides and declines to approximately 0.173 at the late checkpoint (Fig. 3). The corresponding structure task does not show the same collapse, indicating task-specific attrition under the tested probes. Removing the rRNA class shifts the 650M best layer from an early layer to the deepest layer and increases the non-rRNA score.

Best-layer selection is sensitive to split, seed and evaluation protocol. Across recovered-split 650M training seeds, the best layer ranges from L7 to L25, whereas the best-F1 sample standard deviation is only 0.0092. The six best layers span an F1 range of 0.0096, so the argmax coordinate can change while performance remains similar. We therefore treat layer migration as a selection coordinate rather than a stable model property.

The locked-layer reanalysis preserves two interventions. For P1, de-rRNA L27 minus L8 is +0.0625. For the 10M trajectory, locking L11 gives a 0.5B-to-1.9B change of −0.1398, compared with −0.0818 under own-best selection. The 650M back-shallow pattern is not stable: fixed L24 minus L7 is +0.0025, +0.0468 and −0.0180 across three seeds. We therefore report P1 and 10M attrition as supported interventions and the 650M pattern as layer-selection sensitivity.

Corpus-recipe replacement changes family F1 by +7.93, +2.33 and +0.63 percentage points at 30M, 100M and 300M. Layer-locked exposure effects are −3.31 ± 2.15, −2.46 ± 3.90, +4.79 ± 3.07 and +3.60 ± 3.58 percentage points at 30M, 100M, 300M and 650M. The 30M direction is the most consistent. The 300M and 650M results remain layer- or seed-limited and do not establish an optimal budget law. These observations show that supply interventions project differently onto family, structure and random readout channels.

### Structural information is detectable but ordinary readouts under-use it

A low structural-probe score does not distinguish missing knowledge from inaccessible knowledge. We therefore measured partner-dependent responses before evaluating a full structure decoder. At 650M, the covariation response after the composition control is approximately +0.0957 across five measurement seeds, whereas the random-initialization floor is at most 0.00014 (Fig. 4). The pair-AUC is 0.9524 against a matched no-model prior of 0.922. A partner oracle reaches approximately 0.998 when the correct candidate partner is supplied.

The COV direction is positive across three training seeds, but its magnitude is seed-sensitive. The s17, s29 and s43 means are 0.0937 ± 0.0097, 0.0611 ± 0.0062 and 0.0594 ± 0.0102, respectively. All three seeds show five positive measurement repeats, but s29 and s43 lie below the s17 ±2SD interval. The result supports a consistent direction and does not support training-seed-invariant magnitude.

These diagnostics show that partner-dependent information is detectable in the frozen representation and candidate set. They do not show that the representation contains a complete or domain-independent structure model. Candidate recall reaches 0.893 at K=10 and 0.993 when all candidates are available, while the candidate-set oracle remains above the actual solver. The residual gap therefore includes candidate scoring, calibration and global matching decisions.

### Matching the decision-head training distribution repairs part of the readout loss

We treat the solver as a diagnostic instrument for this readout problem. Under one frozen 650M representation, one 900/100/test150 split, validation-only selection and a single test evaluation, the unified benchmark gives 0.5349 for the S2 bilinear-DP baseline and 0.5668 for the calibrated v8 arm (Fig. 4). The pool-aware objective compares the same decision-head recipe trained on mined negatives with a head trained on the full candidate pool encountered at inference. It increases test150 pair-F1 from 0.5576 to 0.6117, with a paired gain of +0.0541 and a 95% confidence interval of [+0.0396, +0.0699] across three seeds.

Later v15 and v16 values are 0.6588 and 0.6641. The v16 value is numerically highest, but the paired v16-minus-v15 difference is +0.0053 with a 95% confidence interval of [−0.0062, +0.0178]. We therefore do not claim a statistically separated v16 improvement. The supported causal claim is narrower: training the decision head on its inference candidate distribution removes one source of readout mismatch under the frozen representation.

The remaining gap is concentrated in candidate scoring and basic decoding. On test150, recall loss accounts for 9.0% of the perfect-F1 gap, scoring/basic decode for 94.7%, and global stacking for a small negative loss, corresponding to a +0.0119 gain. The corresponding eight-dataset decomposition assigns 2.3% to recall, 89.7% to scoring/basic decode and 8.0% to global decode. Candidate expansion is therefore a secondary lever, whereas decision discrimination and calibration are the primary targets.

### The readout lever replicates across models and datasets within explicit boundaries

The mechanism was next tested beyond the RNA-Sc 650M representation. On four external RNA language models, RiNALMo-micro, RiNALMo-mega, RiNALMo-giga and NucleicBERT, v15 exceeds the frozen baseline in four of four models, and the paired confidence-interval lower bound is above zero in all four (Fig. 5). The gains range from +0.021 to +0.069. This supports a cross-model readout mechanism under matched in-domain protocols.

A corrected RiNALMo-giga comparison was then evaluated on eight structure datasets. Training, calibration and target encoding used the same layers, [29, 30, 31, 32]. K20+GC exceeds S2 and the naive pair-MLP in eight of eight datasets. The macro gains are +0.0621 with a 95% confidence interval of [+0.0472, +0.0766] against S2, and +0.0315 with [+0.0197, +0.0423] against the naive pair-MLP. The MEA primary arm does not pass: it exceeds S2 in five of eight datasets and its macro confidence interval crosses zero.

The absolute performance boundary remains important. Dedicated structure models are stronger overall in the reported eight-dataset comparison, with BPfold leading22 and RNAfold21 also exceeding the proposed readout. The corresponding macro F1 values are 0.7917 for BPfold, 0.7078 for RNAfold and 0.6550 for the corrected giga readout; the per-dataset boundary is reported in the Supplementary Information. The solver therefore serves as a representation-and-readout diagnostic rather than a general structure-prediction method. Small datasets, domain shift and validation-only calibration limit the precision of the cross-dataset estimates. A sequence-level audit found zero ID, exact-sequence or reverse-complement overlap between test150 and bpRNA-TS0. Per-sequence paired bootstrap gave macro confidence intervals of [+0.0470, +0.0757] against S2 and [+0.0200, +0.0420] against the naive pair-MLP.

Calibration-set size had a small positive effect in the test150 sensitivity analysis. Replacing val[:25] with the full 100-sequence validation set increased K20+GC from 0.8022 ± 0.0152 to 0.8114 ± 0.0090. The mean paired difference was +0.0092 ± 0.0075 across three seeds. Two seed-specific confidence intervals excluded zero and one crossed zero. This supports an exploratory calibration-size effect, not a uniformly significant improvement.

A random-normalized representation score improves with scale but does not track family transfer across models. Its association with the structural covariation response is weak. The pre-registered confidence-bell test is negative within the sampled RNA language-model likelihood range. These boundary results limit the use of representation-quality proxies and prevent protein-domain patterns from being transferred to RNA without additional evidence.

## Discussion

The experiments support a gated interpretation of RNA language-model transfer. Evaluation protocol determines which sequence and family similarities are visible. Pre-training determines which signal is supplied. The readout determines which supplied signal becomes a downstream prediction. A benchmark score therefore measures the combined action of these factors rather than knowledge alone.

The first consequence is methodological. Random-split scaling curves should not be used as direct evidence of family-level transfer when k-mer composition can reproduce most of the split dividend. Initialization controls remain necessary because a protocol effect and a learned weight structure can coexist. The second consequence concerns structural evaluation. Covariation, matched-prior pair-AUC and a partner oracle can reveal information that ordinary probes under-use. A low probe score should therefore be interpreted jointly with a candidate-set upper bound and a readout calibration analysis.

The third consequence is practical. When a frozen representation is used for a structured downstream task, the training distribution of the decision head should match the candidate distribution encountered at inference. This intervention improves the reported pair-level score, but the improvement is bounded to the frozen representation and test150 protocol. The cross-dataset comparison shows why the boundary matters. A constructive readout gain does not imply a general structure-prediction advantage.

Four limitations define the scope of the study. The high-scale extension uses a recovered split and cannot be merged with the original split. Some layer and budget conclusions remain sensitive to locked-layer analysis and training-seed coverage. The structural solver is evaluated on a finite zero-shot task suite and is weaker than dedicated structure models overall. External-model covariation results are observational anchors rather than controlled causal comparisons. Ongoing unified-split and 30M training-seed experiments are not used to support any claim in this manuscript.

The contribution is a measurement and mechanism framework for RNA language-model transfer. It separates protocol visibility, pre-training supply and readout access, and provides a constructive intervention that recovers part of a readout loss without changing the representation. Future work should focus on cross-domain upper-bound decomposition, unified-split scale experiments, training-seed replication of budget interventions and sequence-level audit of calibration sensitivity.

## Methods

### Controlled model family and pre-training

Standard bidirectional Transformer masked-language-model encoders were trained with ALiBi relative-position biases and a tied embedding/output head. No architectural component was introduced as a contribution. The nominal model tiers were 1M, 10M, 30M, 100M, 300M and 650M parameters. Hidden widths were 64, 192, 480, 576, 1024 and 1408, and Transformer layer counts were 18, 20, 12, 23, 24 and 28, respectively.

Sequences were tokenized as single nucleotides over ACGU. Pre-training used a 1024-nt context and masked 15% of positions with the standard 80/10/10 replacement rule. Main-line runs received 2.0B valid nucleotides, and the separate factorial arm received 5.9B nucleotides. Architecture, tokenizer, optimizer rule and evaluation task were held fixed within each comparison. Exposure, rather than epoch count, was the controlled unit.

The main corpus was the non-coding RNA subset of RNAcentral release 22, comprising 29,012,227 sequences grouped into 3,357,201 MMseqs2 80-80 clusters. Corpus interventions included a RiNALMo-recipe replica, an Rfam-enriched arm with a per-family cap of 4,000 sequences, and a family-frequency flattening arm. The recipe replica was not an exact sequence-set reproduction because the original manifest was unavailable. Budget interventions repeated matched models at 5.9B nucleotides.

### Family isolation and evaluation worlds

Whole MMseqs2 clusters were assigned to training, family-validation and family-test partitions. The original split had zero clusters and zero exact sequences spanning these partitions. The recovered split used for high-scale extension differed in cluster topology and was analyzed as a separate cohort.

The family world trained probes on family-validation sequences and evaluated them on family-test sequences. The random world drew probe-training and evaluation sequences from the same pre-training-held-out pool, allowing family overlap by construction. The random-minus-family difference was computed only within the same model and readout protocol.

The mean-pool protocol averaged non-padding token states and fitted a linear head. The balanced protocol used the same pooled representations with a class-weighted linear head and deterministic ordering. Balanced and mean-pool scores were analyzed as separate protocol cells.

### Family probes and initialization controls

For RNA-type classification, each layer was probed on 20,000 training and 4,000 evaluation sequences, and performance was macro-F1 over 19 classes. Headline values used the terminal checkpoint and the best layer under the specified protocol. Cross-layer maxima were not pooled across checkpoints or readout protocols.

Randinit replaced the trained encoder with an untrained encoder of identical architecture. Moment-matched reinitialization then matched the mean and variance of each eligible tensor to the corresponding trained tensor. Classical baselines comprised k-mer features of orders one to six with logistic regression or LightGBM, a supervised one-hot CNN and a random-embedding readout. External-model rows were observational anchors and did not enter controlled corpus, budget or architecture contrasts.

### Structural diagnostics and solver benchmark

The secondary-structure task used bpRNA paired and unpaired targets. Per-position probes, pair-AUC, covariation response and candidate recall were analyzed as distinct measurements. Paired-position F1, two-class macro-F1 and contact top-L precision were not substituted for one another.

The solver benchmark used a frozen RNA-Sc-650M seed-17 four-layer average representation and a seed-17 split of 900 training, 100 validation and 150 test sequences. New decision heads shared initialization seed 2801, three epochs and AdamW with learning rate 0.001 and weight decay 0.01. Best epochs and thresholds were selected on validation only. All arms were frozen before a single test150 evaluation. The v7 and v8 arms reused frozen checkpoints and passed the reproduction gate.

The pool-aware attribution compared mined-negative pair-BCE with candidate-pool BCE under the same representation, split, seeds and calibration. The corrected RiNALMo-giga comparison used layers [29, 30, 31, 32] for training, calibration and target encoding. Eight datasets were evaluated: ArchiveII, testsetB, Rfam-temporal, bpRNA-TS0, PDB-TS1, PDB-TS2, PDB-TS3 and PDB-TS-hard. BPfold and RNAfold were evaluated as external dedicated-model baselines.

### Locked-layer and training-seed analyses

Locked-layer analysis used leave-one-seed-out layer selection and fixed-layer comparisons. The 650M back-shallow pattern was evaluated at fixed L24 and L7. P1 was evaluated at fixed L27 and L8. The 10M trajectory was evaluated at fixed L11 and compared with own-best selection. Sample split-half analysis was not executable from existing aggregates because per-sample predictions were unavailable.

COV training-seed replication used 650M seeds s17, s29 and s43. Each seed was measured with five measurement repeats, {17, 29, 43, 61, 79}. Mean, sample standard deviation and t-based 95% confidence intervals were computed within each training seed. Training-seed invariance was not assumed.

### Statistical analysis and reproduction gate

Multi-seed summaries are reported as mean ± sample standard deviation with ddof=1. Training seeds, probe seeds, measurement repeats and sequence bootstraps are treated as different replication units. Paired sequence bootstraps used 2,000 draws. The test150 slope decision used a pre-registered 30M-to-100M log-parameter slope with epsilon = 0.03.

A frozen-artifact reproduction gate re-computed v15/v16 macro-F1, precision and recall from 900 prediction rows and re-computed corrected-giga per-dataset and macro means from eight datasets, five arms and three seeds. All 1,393 checks passed. The gate did not retrain, re-encode or select parameters on test data. A separate parsed-record audit found zero ID, exact-sequence and bidirectional reverse-complement overlap between test150 and bpRNA-TS0. For K20+GC calibration sensitivity, full-validation calibration gave 0.8114 ± 0.0090 versus 0.8022 ± 0.0152 for val[:25] on test150. The paired full-validation-minus-val[:25] increase was 0.0092 ± 0.0075, with sequence-bootstrap confidence intervals above zero for two of three seeds.

### Data and code availability

The code, preregistrations, frozen predictions, provenance manifests, figure scripts and reproduction reports are available at <https://github.com/Cunyu-Liu/RNA-scaling.> The active manuscript source is distributed with this package. Final experimental artifacts are stored on the shared server path `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/` and mirrored locally with SHA256 verification. Public dataset accessions are those of RNAcentral release 22, Rfam and bpRNA.

## Figure legends

**Fig. 1 | Scale gains are learned but split-dependent.** a, Original-split family macro-F1 for 1M, 10M, 30M and 100M models across three training seeds. b, Recovered-split 300M and 650M extension across three training seeds, shown as a separate cohort. c, Trained, random-initialization and moment-matched controls. Points are training-seed means and error bars are sample standard deviations.

**Fig. 2 | Random-split gains are largely composition-level visibility.** a, Random-minus-family macro-F1 under balanced and mean-pool protocols. b, k-mer and LightGBM composition baselines. c, Initialization attribution of the split dividend. Balanced and mean-pool are bundled probe protocols and are not interpreted as a single class-weighting effect.

**Fig. 3 | Training exposure and corpus channels alter readout accessibility.** a, 10M training-time trajectory. b, Scale-by-depth profiles. c, P1 rRNA removal and fixed-layer contrasts. d, Locked-layer sensitivity of the 650M back-shallow pattern. Error units identify training seeds, measurement repeats or fixed-layer contrasts.

**Fig. 4 | Structural information is detectable but ordinary readouts under-use it.** a, COV minus composition control across training and measurement seeds. b, Matched-prior pair-AUC. c, Candidate recall and candidate-set oracle. d, Unified frozen-representation solver ladder and pool-aware paired attribution. The solver comparison uses one 900/100/test150 split and validation-only selection.

**Fig. 5 | The readout lever replicates across models and datasets within explicit boundaries.** a, Cross-model in-domain v15-minus-baseline effects. b, Corrected RiNALMo-giga eight-dataset comparison of ordinary probes, K20+GC and MEA. c, Dedicated-model boundary. Points are dataset or model means, and confidence intervals use paired sequence or dataset bootstrap as stated in the panel.

## References

1. Rives, A. et al. Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. *Proc. Natl Acad. Sci. USA* 118, e2015679118 (2021).
2. Li, H. et al. Feature reuse and scaling: understanding transfer learning with protein language models. *Proc. Mach. Learn. Res.* 235, 27351–27375 (2024).
3. Hou, C., Liu, D., Zafar, A. & Shen, Y. Understanding language model scaling for protein fitness prediction. *Nat. Comput. Sci.* <https://doi.org/10.1038/s43588-026-01010-z> (2026).
4. Prabakaran, R. & Bromberg, Y. Quantifying uncertainty in protein representations across models and tasks. *Nat. Methods* 23, 796–804 (2026).
5. Simon, E. & Zou, J. InterPLM: discovering interpretable features in protein language models via sparse autoencoders. *Nat. Methods* 22, 2107–2117 (2025).
6. Vishniakov, D. et al. Tokenization to transfer: do genomic foundation models learn good representations? *ICLR* (2026).
7. DenAdel, A. et al. Evaluating the role of pretraining dataset size and diversity on single-cell foundation model performance. *Nat. Methods* <https://doi.org/10.1038/s41592-026-03120-y> (2026).
8. Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* 379, 1123–1130 (2023).
9. Penić, R. J., Vlašić, T., Huber, R. G., Wan, Y. & Šikić, M. RiNALMo: general-purpose RNA language models can generalize well on structure prediction tasks. *Nat. Commun.* 16, 5671 (2025).
10. Chen, J. et al. Interpretable RNA foundation model from unannotated data for highly accurate RNA structure and function predictions. arXiv:2204.00300 (2022).
11. Yin, W. et al. ERNIE-RNA: an RNA language model with structure-enhanced representations. *Nat. Commun.* 16, 10076 (2025).
12. Wang, N. et al. Multi-purpose RNA language modelling with motif-aware pretraining and type-guided fine-tuning. *Nat. Mach. Intell.* 6, 548–557 (2024).
13. Papazoglou, I. et al. Predicting RNA structure utilizing attention from pretrained language models. *J. Chem. Inf. Model.* 65, 6483–6498 (2025).
14. BEACON: a comprehensive benchmark for RNA language models. *NeurIPS Datasets and Benchmarks* arXiv:2406.10391 (2024).
15. Multi-model fine-tuning benchmark: unified evaluation of genomic language models. *Nat. Commun.* <https://doi.org/10.1038/s41467-025-66899-y> (2025).
16. Zero-shot 21-model RNA benchmark. *Brief. Bioinform.* <https://doi.org/10.1093/bib/bbag098> (2026).
17. Zablocki, D. et al. Comparative evaluation of RNA LLMs on secondary-structure prediction. *Brief. Bioinform.* 26, bbaf137 (2025).
18. Muennighoff, N. et al. Scaling data-constrained language models. *NeurIPS* (2023).
19. Hoffmann, J. et al. Training compute-optimal large language models. arXiv:2203.15556 (2022).
20. Kaplan, J. et al. Scaling laws for neural language models. arXiv:2001.08361 (2020).
21. Lorenz, R. et al. ViennaRNA Package 2.0. *Algorithms Mol. Biol.* 6, 26 (2011).
22. Zhu, H., Tang, F., Quan, Q., Chen, K., Xiong, P. & Zhou, S. K. Deep generalizable prediction of RNA secondary structure via base pair motif energy. *Nat. Commun.* 16, 5856 (2025). <https://doi.org/10.1038/s41467-025-60048-1.>
