# T-P2.78 ordinary probes vs solvers

Primary arm is K20+GC+MEA; K20+GC and K10+GC are pre-specified secondary arms.

## Giga K20+GC+MEA vs ordinary probes

| Probe | Wins/8 | Macro Δ | 95% CI | Pass |
|---|---:|---:|---|---|
| S2_bilinear_DP | 5/8 | +0.0195 | [-0.0079,+0.0505] | False |
| naive_pair_MLP | 2/8 | -0.0111 | [-0.0377,+0.0204] | False |

## Giga K20+GC vs ordinary probes

| Probe | Wins/8 | Macro Δ | 95% CI | Pass |
|---|---:|---:|---|---|
| S2_bilinear_DP | 8/8 | +0.0621 | [+0.0472,+0.0766] | True |
| naive_pair_MLP | 8/8 | +0.0315 | [+0.0197,+0.0423] | True |

## Giga K10+GC vs ordinary probes

| Probe | Wins/8 | Macro Δ | 95% CI | Pass |
|---|---:|---:|---|---|
| S2_bilinear_DP | 8/8 | +0.0508 | [+0.0383,+0.0652] | True |
| naive_pair_MLP | 8/8 | +0.0201 | [+0.0083,+0.0335] | True |

## Cross-model v10_frozen vs ordinary probes

| Probe | Models passing | Pass |
|---|---:|---|
| S2_bilinear_DP | 4/4 | True |
| naive_pair_MLP | 3/4 | False |

Overall primary pass: False
