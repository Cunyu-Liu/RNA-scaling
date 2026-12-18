# T-P2.83 eight-dataset giga gap decomposition

| Dataset | Eligible oracle | Candidate oracle | No-stack | MEA | Recall loss | Scoring loss | Global decode loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| archiveii | 1.0000 | 0.9957 | 0.8258 | 0.7822 | 0.0043 | 0.1699 | 0.0435 |
| testsetb | 1.0000 | 0.9706 | 0.6626 | 0.5636 | 0.0294 | 0.3080 | 0.0990 |
| rfam_temporal | 1.0000 | 0.9983 | 0.7480 | 0.7021 | 0.0017 | 0.2503 | 0.0459 |
| bprna_ts0 | 1.0000 | 0.9848 | 0.5544 | 0.4726 | 0.0152 | 0.4304 | 0.0817 |
| pdb_ts1 | 1.0000 | 0.9951 | 0.6078 | 0.6081 | 0.0049 | 0.3873 | -0.0003 |
| pdb_ts2 | 1.0000 | 0.9964 | 0.6603 | 0.7054 | 0.0036 | 0.3362 | -0.0451 |
| pdb_ts3 | 1.0000 | 0.9956 | 0.5367 | 0.5544 | 0.0044 | 0.4589 | -0.0177 |
| pdb_ts_hard | 1.0000 | 0.9933 | 0.5522 | 0.5107 | 0.0067 | 0.4412 | 0.0415 |

## Macro mean

Eligible oracle 1.0000; candidate oracle 0.9912; no-stack 0.6435; MEA 0.6124.
Recall loss 0.0088 (2.3%); scoring/basic decode loss 0.3478 (89.7%); global decode loss 0.0311 (8.0%).

Negative global-decoding loss indicates a decoder gain.
