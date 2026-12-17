# T-P2.80 floor-corrected readout table

| Metric | Value |
|---|---:|
| Raw per-token paired-position F1 | 0.5562 |
| Randinit F1 | 0.5356 |
| Random-rotation F1 | 0.5478 |
| Empirical floor (mean of randinit and rotation) | 0.5417 |
| De-floor F1 | 0.0316 |
| Paired rate | 0.3874 |
| Theoretical majority-class floor | 0.5585 |
| De-floor F1 using majority floor | -0.0051 |
| Pair AUC | 0.9524 |
| Matched prior AUC | 0.9220 |
| Net AUC | +0.0304 |

The raw per-token F1 is slightly below the theoretical majority-class floor and only about 0.032 above the empirical floor. Random rotation does not separate from the trained readout. This protocol is therefore reported as a high-floor, low-discriminability caliber; it is not the solver benchmark baseline.
