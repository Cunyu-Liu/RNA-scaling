# Dedicated-model boundary by dataset

Current corrected RiNALMo-giga K20+GC values are three-seed means. RNAfold is the deterministic MFE baseline; BPfold is the reported dedicated-model baseline. Deltas are descriptive and do not constitute a paired test against deterministic external models.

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

Macro means: giga 0.6550, RNAfold-MFE 0.7078, BPfold 0.7917.
Giga exceeds RNAfold in 3/8 datasets and BPfold in 0/8 datasets.
