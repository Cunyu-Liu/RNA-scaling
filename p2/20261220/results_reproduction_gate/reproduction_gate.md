# Test150 / corrected-giga reproduction gate

- Status: PASS
- Checks: 1393/1393
- Scope: frozen predictions and frozen per-sequence F1 caches only; no retraining or re-encoding.

## RNA-Sc v15/v16

- v15 macro-F1: 0.6587967158
- v16 macro-F1: 0.6640884470
- v16−v15 paired Δ: +0.0052917312, reproduced 95% CI [-0.0051569378, +0.0155050962]
- Stored CI: [-0.0062438978, +0.0177689809]

## Corrected RiNALMo-giga, eight datasets

- K20+GC macro-F1: 0.6549724681
- Baseline macro-F1: 0.6070881153
- K20+GC−baseline: +0.0478843528, reproduced 95% CI [+0.0323691124, +0.0706977436]
- MEA−baseline: +0.0052929509, reproduced 95% CI [-0.0325693492, +0.0480822102]

## Remaining gates

- Sequence-ID zero-overlap check requires the original parsed records and split manifest.
- val[:25] versus full-validation calibration sensitivity requires frozen calibration predictions.
