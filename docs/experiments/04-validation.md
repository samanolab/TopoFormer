# Split audit and uncertainty

The benchmark test sets were used during earlier development. Revised model and threshold selection used validation data alone. The official DeepHisto train/test split is patient-wise. Within the training partition, 1,313 of 3,855 validation patches (34.1%) overlapped spatially with training patches. This may inflate validation scores and bias model selection. Comparing only two epochs per run may have limited additional selection bias. The [overlap audit](../../reproducibility/README.md) uses source identifiers and coordinates from the public split.

The denominator is the number of internal validation patches in each class. Overlap rates ranged from 97.55% to 100% across the four non-normal classes.

| DeepHisto class | Overlapping patches | Validation patches | Rate |
| --- | ---: | ---: | ---: |
| Astrocytoma | 375 | 376 | 99.73% |
| Glioblastoma | 159 | 163 | 97.55% |
| Necrosis | 39 | 39 | 100.00% |
| Normal brain tissue | 402 | 2,939 | 13.68% |
| Oligodendroglioma | 338 | 338 | 100.00% |

## S5 · Conditional uncertainty

DH has 4,174 test patches and CRC 7,180. Mean ± SD across three runs (%). The bootstrap (BS) columns average the lower and upper limits separately across three run-specific 95% percentile intervals (2,000 patch resamples per run). They describe within-run uncertainty. The 95% t interval uses two degrees of freedom and critical value 4.303. Neither accounts for patient clustering.

The one-page supplement gives accuracy and balanced accuracy. The remaining metrics are shown below.

| Metric | DH mean ± SD | DH avg. BS limits | DH 95% t CI | CRC mean ± SD | CRC avg. BS limits | CRC 95% t CI |
| --- | --- | --- | --- | --- | --- | --- |
| Macro Precision | 96.11 ± 0.24 | [94.73,97.16] | [95.51,96.71] | 95.98 ± 0.33 | [95.43,96.51] | [95.15,96.80] |
| Macro F1 | 89.70 ± 2.18 | [87.55,91.65] | [84.28,95.12] | 95.67 ± 0.61 | [95.09,96.21] | [94.14,97.19] |
| Macro AUROC (OvR) | 99.85 ± 0.05 | [99.79,99.90] | [99.73,99.97] | 99.80 ± 0.04 | [99.74,99.85] | [99.71,99.88] |

[Download S5 results (CSV)](data/S5.csv)

## S6 · Class-wise performance

Final four-scale model on 4,174 DeepHisto test patches. Mean ± sample SD (%) over seeds 42, 123 and 666. In each confusion matrix rows are true labels, columns are predictions and cells are patch counts.

[Download S6 results (CSV)](data/S6.csv)

## S6-42 · Seed 42



| True class | Astro. | GBM | Necrosis | Normal | Oligo. |
| --- | --- | --- | --- | --- | --- |
| Astrocytoma | 435 | 0 | 0 | 0 | 30 |
| Glioblastoma | 1 | 240 | 0 | 0 | 0 |
| Necrosis | 0 | 0 | 43 | 47 | 0 |
| Normal brain | 1 | 0 | 1 | 2940 | 5 |
| Oligodendroglioma | 32 | 0 | 0 | 0 | 399 |

[Download CSV](data/S6-42.csv)

## S6-123 · Seed 123



| True class | Astro. | GBM | Necrosis | Normal | Oligo. |
| --- | --- | --- | --- | --- | --- |
| Astrocytoma | 440 | 0 | 0 | 0 | 25 |
| Glioblastoma | 0 | 241 | 0 | 0 | 0 |
| Necrosis | 0 | 0 | 34 | 56 | 0 |
| Normal brain | 1 | 0 | 1 | 2941 | 4 |
| Oligodendroglioma | 43 | 0 | 0 | 0 | 388 |

[Download CSV](data/S6-123.csv)

## S6-666 · Seed 666



| True class | Astro. | GBM | Necrosis | Normal | Oligo. |
| --- | --- | --- | --- | --- | --- |
| Astrocytoma | 440 | 0 | 0 | 0 | 25 |
| Glioblastoma | 1 | 240 | 0 | 0 | 0 |
| Necrosis | 0 | 0 | 53 | 37 | 0 |
| Normal brain | 1 | 0 | 2 | 2938 | 6 |
| Oligodendroglioma | 28 | 0 | 0 | 0 | 403 |

[Download CSV](data/S6-666.csv)

## S7 · Paired comparison with Virchow2

Mean ± SD (%). Δ = TopoFormer minus Virchow2 in pp. Use 10,000 common patch resamples across all six runs (seed 20261110). Unadjusted 95% percentile CIs and centered two-sided tests condition on these runs and omit patient clustering. Holm correction covers six metrics per dataset. Virchow2 leads on DH balanced accuracy. The CRC accuracy difference is nonsignificant.

The following comparisons complement the accuracy and balanced accuracy results in S7.

| Dataset | Metric | TopoFormer | Virchow2 | Δ (pp) | 95% CI | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| DeepHisto | Macro Precision | 96.11 ± 0.24 | 93.77 ± 0.97 | +2.34 | [+1.02,+3.49] | 0.003 |
| DeepHisto | Macro Specificity (OvR) | 98.87 ± 0.19 | 98.99 ± 0.23 | -0.12 | [-0.37,+0.11] | 0.299 |
| DeepHisto | Macro F1 | 89.70 ± 2.18 | 91.38 ± 2.91 | -1.68 | [-3.75,+0.18] | 0.192 |
| DeepHisto | Macro AUROC (OvR) | 99.85 ± 0.05 | 99.21 ± 0.29 | +0.64 | [+0.49,+0.81] | 0.001 |
| CRC | Macro Precision | 95.98 ± 0.33 | 95.04 ± 0.77 | +0.94 | [+0.39,+1.49] | 0.005 |
| CRC | Macro Specificity (OvR) | 99.64 ± 0.03 | 99.62 ± 0.03 | +0.02 | [-0.03,+0.06] | 1.000 |
| CRC | Macro F1 | 95.67 ± 0.61 | 95.14 ± 0.64 | +0.53 | [-0.05,+1.13] | 0.301 |
| CRC | Macro AUROC (OvR) | 99.80 ± 0.04 | 99.49 ± 0.21 | +0.31 | [+0.23,+0.39] | 0.001 |

[Download S7 results (CSV)](data/S7.csv)

[Back to index](README.md)
