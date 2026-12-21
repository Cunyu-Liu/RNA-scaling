# Preprint submission checklist: RNA-LM transfer mechanism

Date: 2026-12-20. Target: a complete preprint package by 2027-01-20.

## Ready

- [x] Main question and contribution are fixed: protocol visibility, knowledge supply and readout access.
- [x] Main text drafted in Nature-style English: 3,985 words; abstract 178 words.
- [x] Five main figures and standalone legends are defined.
- [x] Methods describe model family, splits, probes, controls, structural diagnostics, solver protocol and statistics.
- [x] Main manuscript compiles to an 11-page PDF; the 16-page review PDF appends all five main figures.
- [x] The complete 20-page package combines the manuscript, five main figures and four-page supplement.
- [x] Supplementary material compiles to a 4-page PDF with no missing-character or overfull warnings.
- [x] All 22 references are cited in the text; no citation-number gaps.
- [x] Anti-AI phrase scan: 0 hits; em-dash count: 0.
- [x] Frozen-artifact reproduction gate: 1,393/1,393 checks pass.
- [x] Corrected giga layer mismatch is documented; historical numbers are marked superseded.
- [x] v16 is described as numerical maximum with unresolved difference from v15.
- [x] COV training-seed magnitude sensitivity is reported.
- [x] Main PPT rebuilt as 23 pages and rendered to PDF; the dedicated-model per-dataset boundary is included as appendix A2b.
- [x] Reproduction code and report are available on GitHub; the exact release commit is recorded in `GIT_HEAD.txt`.

## In progress

- [ ] T-P2.82 recovered-split 1M–100M three-training-seed retest.
- [ ] T-P2.81 30M three-training-seed budget arm.
- [x] Sequence-ID, exact-sequence and reverse-complement overlap between test150 and bpRNA-TS0 are all zero.
- [x] Corrected-giga per-sequence paired confidence intervals are computed; macro intervals exclude zero.
- [x] val[:25] versus full-validation calibration sensitivity is complete: mean Δ=+0.0092, two of three seed CIs positive.
- [x] Five composed main figures are exported as PNG/PDF under `paper/main_figures_20261220/`.
- [x] Final panel-label audit passes: all five composed PDFs are single-page with expected A/B/C labels.

## Requires external input or verification

- [ ] Confirm author list, affiliations, corresponding author and ORCIDs.
- [ ] Confirm arXiv account and submission category.
- [ ] Confirm data-release policy for derived split manifests and frozen predictions.
- [x] Final reference DOI check and license statement.

## Release gates

- [ ] All manuscript numbers trace to a frozen result file or preregistration.
- [x] No original/recovered split values are combined in one causal curve.
- [x] No solver result is described as general structure-prediction SOTA.
- [x] No non-significant budget direction is described as a universal law.
- [x] PPT, PDF, manuscript, supplement and figure files share the same numbers.
- [x] GitHub local HEAD equals origin/main.
- [ ] Final package is visible on the 29375 shared path.
- [x] PDF compiles and all figures render at submission resolution.

## Current package files

- `论文/NMI_MainText_主线重构_20261220.md`
- `论文/NMI_MainText_主线重构_20261220.pdf`
- `论文/NMI_Preprint_Review_20261220.pdf`
- `论文/NMI_Preprint_FullPackage_20261220.pdf`
- `论文/SUPPLEMENT_主线重构_20261220.md`
- `论文/SUPPLEMENT_主线重构_20261220.pdf`
- `论文/ARXIV_SUBMISSION_METADATA_20261220.md`
- `paper/RELEASE_MANIFEST_20261220.json`
- `交接文档/规模的两道门_组会汇报_主线重构_20261220.pptx`
- `交接文档/规模的两道门_组会汇报_主线重构_20261220.pdf`
- `p2/20261220/build_mainline_deck.py`
- `p2/20261220/reproduction_gate.py`
- `p2/20261220/results_reproduction_gate/reproduction_gate.md`
