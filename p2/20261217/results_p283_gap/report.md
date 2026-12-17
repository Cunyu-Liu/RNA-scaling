# T-P2.83 test150 selection-gap decomposition

| Quantity | Value |
|---|---:|
| Eligible oracle F1 | 0.9904 |
| K20 candidate oracle F1 | 0.9611 |
| No-stack FT20F F1 | 0.6522 |
| Stacked v16 F1 | 0.6641 |
| Candidate-recall loss | 0.0293 |
| Scoring/basic-decoding loss | 0.3089 |
| Global-decoding loss (negative = gain) | -0.0119 |
| Eligible-oracle gap | 0.3263 |
| Perfect-F1 gap | 0.3359 |

Shares of the eligible-oracle gap: candidate recall 9.0%, scoring/basic decoding 94.7%, global decoding -3.6%.

Decision: scoring/basic decoding is the dominant loss; candidate recall is secondary; GC stacking provides a small gain over no-stack decoding. Prioritize hard-negative/listwise/pairwise readout training and iterative rescoring.
