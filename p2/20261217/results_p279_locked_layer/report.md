# T-P2.79 locked-layer reanalysis

All values are family macro-F1 on the existing aggregate layer profiles. Original-split and recovered-split cohorts are kept separate.

## A. Recovered 300M/650M cross-seed lock

| Scale | Target seed | Locked layer | Locked F1 | Own best | Transport loss |
|---|---:|---:|---:|---:|---:|
| 300M | s17 | L11 | 0.3323 | 0.3496 | +0.0173 |
| 300M | s29 | L11 | 0.3398 | 0.3515 | +0.0117 |
| 300M | s43 | L17 | 0.3489 | 0.3583 | +0.0094 |
| 650M | s17 | L24 | 0.3562 | 0.3676 | +0.0114 |
| 650M | s29 | L25 | 0.3470 | 0.3713 | +0.0243 |
| 650M | s43 | L24 | 0.3358 | 0.3538 | +0.0180 |

## B. Fixed-layer controls

| Scale | Seed | L7 | L24 | L27 |
|---|---|---:|---:|---:|
| 300M | s17 | 0.3168 | NA | NA |
| 300M | s29 | 0.3327 | NA | NA |
| 300M | s43 | 0.3140 | NA | NA |
| 650M | s17 | 0.3537 | 0.3562 | 0.3279 |
| 650M | s29 | 0.3223 | 0.3691 | 0.3108 |
| 650M | s43 | 0.3538 | 0.3358 | 0.2794 |

Original-split 650M s17: L8=0.3632, L27=0.3443, L8−L27=+0.0189.

## C. Original-split scale lock

| Scale | Seed | Locked layer | Locked F1 | Own best | Transport loss |
|---|---:|---:|---:|---:|---:|
| 1M | s17 | L8 | 0.1604 | 0.1604 | +0.0000 |
| 1M | s29 | L8 | 0.1798 | 0.1798 | +0.0000 |
| 1M | s43 | L8 | 0.1549 | 0.1549 | +0.0000 |
| 10M | s17 | L3 | 0.1504 | 0.1731 | +0.0227 |
| 10M | s29 | L1 | 0.1296 | 0.1403 | +0.0107 |
| 10M | s43 | L1 | 0.1472 | 0.1472 | +0.0000 |
| 30M | s17 | L11 | 0.2372 | 0.2466 | +0.0094 |
| 30M | s29 | L8 | 0.2308 | 0.2720 | +0.0412 |
| 30M | s43 | L11 | 0.2443 | 0.2767 | +0.0324 |
| 100M | s17 | L17 | 0.3150 | 0.3263 | +0.0113 |
| 100M | s29 | L19 | 0.2999 | 0.3365 | +0.0366 |
| 100M | s43 | L21 | 0.3125 | 0.3553 | +0.0428 |

Original-split 300M/650M have only s17, so no cross-seed lock is reported for them.

## D. P1 cross-task transport

| Scale | Full best | de-rRNA best | de-rRNA at full layer | Full→de-rRNA loss | de-rRNA L27−L8 |
|---|---:|---:|---:|---:|---:|
| 100M | L21 (0.3263) | L16 (0.3192) | 0.3018 | +0.0174 | NA |
| 300M | L22 (0.3445) | L18 (0.4026) | 0.3768 | +0.0258 | NA |
| 650M | L8 (0.3632) | L27 (0.4585) | 0.3960 | +0.0625 | +0.0625 |

## E. 10M temporal lock

Peak-selected layer: L11. Own-best peak→terminal: -0.0818; locked-L11 peak→terminal: -0.1398.

## F. Decision-rule readout

- recovered_650M_L24_minus_L7_per_seed: [0.0025000000000000022, 0.04680000000000001, -0.018000000000000016]
- recovered_650M_deep_positive_seeds: 2
- original_650M_shallow_endpoint_preserved_at_fixed_L8_vs_L27: True
- p1_650_deep_shift_preserved_at_fixed_L27_vs_L8: True
- trajectory_10M_erosion_preserved_at_locked_L11: True
- main_paper_downgrade_requires_user_review: True

Sample split-half locked-layer evaluation is not executable from the existing aggregate profiles because per-sample predictions are unavailable.
