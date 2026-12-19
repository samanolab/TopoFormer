# CRC coverage and PH scales

For token j = 0,…,13 use u = clip((j + 0.5)m/14 − 0.5, 0, m − 1). A 64-pixel window gives m = 3 across the upper-left 192 × 192 crop. Centers are 32, 96 and 160. Center 216 receives the value at 160. The single descriptor at 128 px broadcasts to 196 positions. Both supply crop context. No additional coverage-aware model was evaluated.

## S3 · Foreground threshold

Three-run validation mean ± SD (%). The highest mean BACC on the fixed 10% training holdout selects 180 for CRC and 200 for DeepHisto. AUROC uses one-vs-rest. These are validation scores, distinct from test performance.

| Dataset | Threshold | ACC | BACC | Macro F1 | Weighted F1 | AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| CRC | 160 | 99.64 ± 0.05 | 99.64 ± 0.04 | 99.64 ± 0.04 | 99.64 ± 0.04 | 100.00 ± 0.00 |
| CRC | 180 | 99.70 ± 0.02 | 99.71 ± 0.02 | 99.70 ± 0.02 | 99.70 ± 0.02 | 100.00 ± 0.00 |
| CRC | 200 | 99.67 ± 0.01 | 99.67 ± 0.01 | 99.67 ± 0.00 | 99.67 ± 0.01 | 100.00 ± 0.00 |
| DeepHisto | 160 | 99.89 ± 0.01 | 99.94 ± 0.03 | 99.77 ± 0.08 | 99.89 ± 0.01 | 100.00 ± 0.00 |
| DeepHisto | 180 | 99.90 ± 0.04 | 99.94 ± 0.03 | 99.82 ± 0.04 | 99.91 ± 0.04 | 100.00 ± 0.00 |
| DeepHisto | 200 | 99.89 ± 0.01 | 99.97 ± 0.00 | 99.79 ± 0.02 | 99.89 ± 0.01 | 100.00 ± 0.00 |

[Download CSV](data/S3.csv)

## S13 · PH scales and aggregation

DeepHisto mean ± SD. AUROC ranges from 0 to 1. Other scores are percentages. Each L0–L3 variant injects one map at the matching stage and uses DFDA. The full model keeps four stages. Direct concatenation supplies the concatenated maps to all stages. Both use LR. Cross-head comparisons cannot isolate scale effects.

| Component | Configuration | ACC | BACC | Macro precision | Macro F1 | AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| PH Feature Level | L0 | 96.65 ± 0.63 | 82.54 ± 5.95 | 96.29 ± 1.10 | 84.53 ± 6.80 | 0.9963 ± 0.0003 |
| PH Feature Level | L1 | 97.08 ± 0.67 | 84.38 ± 4.02 | 95.80 ± 1.59 | 87.04 ± 4.37 | 0.9969 ± 0.0021 |
| PH Feature Level | L2 | 97.19 ± 0.59 | 82.79 ± 3.96 | 97.21 ± 0.24 | 85.09 ± 4.92 | 0.9974 ± 0.0017 |
| PH Feature Level | L3 | 95.90 ± 0.75 | 81.09 ± 2.34 | 94.50 ± 1.22 | 83.58 ± 2.98 | 0.9919 ± 0.0024 |
| PH Feature Level | Multi-scale TopoFPN (full-model reference) | 97.23 ± 0.36 | 86.78 ± 2.41 | 96.11 ± 0.24 | 89.70 ± 2.18 | 0.9985 ± 0.0005 |
| Aggregation | Direct concatenation | 96.35 ± 0.90 | 84.25 ± 3.59 | 94.03 ± 2.34 | 87.00 ± 3.72 | 0.9971 ± 0.0016 |

[Download CSV](data/S13.csv)

[Back to index](README.md)
