# CRC coverage and PH scales

## Section 20. Coordinate mapping for coarse CRC topology maps

For a 224 by 224 CRC image, the 14 visual tokens on each axis have centers $x_j = 16(j+1/2)$ pixels, with $j=0,\ldots,13$. The [bilinear resampling step](../../topoformer/model/four_stage_cti.py#L40) uses `align_corners=False`. On a topology grid of width $m$, the zero-based sampling coordinate is

```math
u_m(j) = \min\Bigl(m-1,\ \max\bigl(0,\ \frac{(j+1/2)m}{14} - \frac{1}{2}\bigr)\Bigr)
```

The same mapping applies on each axis. For a window size and stride of $w$ pixels, the corresponding coordinate among the window centers is $w(u_m(j)+1/2)$ pixels.

- **3 by 3 map.** The 64-pixel windows cover the upper-left 192 by 192 crop. The three window centers are 32, 96 and 160 pixels. Clipping maps the last token (216 pixels) to the last window center (160 pixels).
- **1 by 1 map.** The single 128-pixel window covers the upper-left 128 by 128 crop. Every sampling coordinate is zero, so all 196 tokens receive the same crop descriptor.

Both maps supply crop-level context. Resampling cannot recover topology outside either crop.

### Coordinates along either axis

The table gives the analytical mapping, rounded for display. Fractional indices interpolate between neighboring cells. No additional coverage-aware model was evaluated.

| Token index | Visual center (px) | Grid index (3 by 3) | Window-center coordinate (px) | Grid index (1 by 1) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 0 | 32 | 0 |
| 1 | 24 | 0 | 32 | 0 |
| 2 | 40 | 0.0357 | 34.29 | 0 |
| 3 | 56 | 0.25 | 48 | 0 |
| 4 | 72 | 0.4643 | 61.71 | 0 |
| 5 | 88 | 0.6786 | 75.43 | 0 |
| 6 | 104 | 0.8929 | 89.14 | 0 |
| 7 | 120 | 1.1071 | 102.86 | 0 |
| 8 | 136 | 1.3214 | 116.57 | 0 |
| 9 | 152 | 1.5357 | 130.29 | 0 |
| 10 | 168 | 1.75 | 144 | 0 |
| 11 | 184 | 1.9643 | 157.71 | 0 |
| 12 | 200 | 2 | 160 | 0 |
| 13 | 216 | 2 | 160 | 0 |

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

DeepHisto mean ± SD. AUROC ranges from 0 to 1. Other scores are percentages. In the TopoFPN comparison (manuscript Section III-D), each L0–L3 variant injects one map at the matching stage and uses DFDA. The full model keeps four stages. Direct concatenation supplies the concatenated maps to all stages. Both use LR. Cross-head comparisons cannot isolate scale effects.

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
