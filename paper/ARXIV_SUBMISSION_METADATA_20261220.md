# arXiv submission metadata template

Date: 2026-12-20. Replace all bracketed fields before submission.

## Title

Knowledge supply, evaluation protocol and readout access shape transfer in RNA language models

## Authors

- [Author 1 full name] — [ORCID]
- [Author 2 full name] — [ORCID]
- [Author 3 full name] — [ORCID]

## Affiliations

1. [Department, Institution, City, Country]
2. [Department, Institution, City, Country]

## Corresponding author

- [Name]
- [Email]
- [ORCID]

## Abstract

Downstream scores of RNA language models combine information formed during pre-training with sequence similarity exposed by the evaluation split and limitations of the downstream readout. Here, using a controlled RNA-Sc model family, we separate these sources through family-isolated and random splits, composition baselines, initialization controls and structural readout diagnostics. A k-mer model reproduces a random-minus-family gap of approximately +0.355, whereas random-initialization and moment-matched controls explain only about 11–18% of the dividend. Pre-training therefore creates a real but bounded learned signal, while random-split scores largely reflect family and composition visibility. Covariation response, matched-prior pair-AUC and a partner oracle reveal detectable partner-dependent information in a frozen representation. Matching the decision-head training distribution to the candidate pool used at inference increases test150 pair-F1 from 0.5576 to 0.6117, with a paired gain of +0.0541 and a 95% confidence interval of [+0.0396, +0.0699]. Our findings provide a framework for interpreting RNA language-model transfer as a gated observable shaped by knowledge supply, evaluation protocol and readout access. The structural result is bounded to the frozen representation and test150 protocol and does not establish general structure-prediction superiority.

## arXiv categories

- Primary: [q-bio.GN, q-bio.BM, cs.LG, or stat.ML]
- Secondary: [q-bio.BM, cs.LG, stat.ML]

## Keywords

RNA language models; transfer learning; family split; readout; secondary structure; covariation; evaluation protocol

## Data availability

The code, preregistrations, frozen predictions, provenance manifests, figure scripts and reproduction reports are available at https://github.com/Cunyu-Liu/RNA-scaling. Final experimental artifacts are stored on the shared server path `/teams/HoulabData_1788502323/liucunyu/rna-sc-p2/results/` and mirrored locally with SHA256 verification. Public dataset accessions are those of RNAcentral release 22, Rfam and bpRNA. [Add any public DOI or repository release URL before submission.]

## Code availability

Custom code is available at https://github.com/Cunyu-Liu/RNA-scaling. The preprint release manifest is `paper/RELEASE_MANIFEST_20261220.json`.

## Competing interests

[Declare competing interests, or state: The authors declare no competing interests.]

## Author contributions

[Define author contributions using CRediT or the journal's preferred format.]

## Acknowledgements

[Add funding, computational resources and colleagues to acknowledge.]
