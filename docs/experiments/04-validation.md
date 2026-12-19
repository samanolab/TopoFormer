# Split audit and uncertainty

The benchmark test sets were used during earlier development. Revised model and threshold selection used validation data alone. The official DeepHisto train/test split is patient-wise. Within the training partition, 1,313 of 3,855 validation patches (34.1%) overlapped spatially with training patches. This may inflate validation scores. The [overlap audit](../../reproducibility/README.md) uses source identifiers and coordinates from the public split.

## S5 · Conditional uncertainty

DH has 4,174 test patches and CRC 7,180. Mean ± SD across three runs (%). Bootstrap (BS) CIs average the lower and upper limits of three run-specific 95% percentile intervals (2,000 resamples per run). The 95% t interval uses two degrees of freedom and critical value 4.303. Neither accounts for patient clustering.

| Metric | DH mean ± SD | DH BS | DH t | CRC mean ± SD | CRC BS | CRC t |
| --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 97.23 ± 0.36 | [96.73,97.71] | [96.33,98.12] | 97.06 ± 0.24 | [96.66,97.44] | [96.46,97.66] |
| Balanced Accuracy (Macro Recall) | 86.78 ± 2.41 | [84.64,88.96] | [80.80,92.77] | 95.69 ± 0.78 | [95.14,96.22] | [93.76,97.62] |
| Macro Precision | 96.11 ± 0.24 | [94.73,97.16] | [95.51,96.71] | 95.98 ± 0.33 | [95.43,96.51] | [95.15,96.80] |
| Macro F1 | 89.70 ± 2.18 | [87.55,91.65] | [84.28,95.12] | 95.67 ± 0.61 | [95.09,96.21] | [94.14,97.19] |
| Macro AUROC (OvR) | 99.85 ± 0.05 | [99.79,99.90] | [99.73,99.97] | 99.80 ± 0.04 | [99.74,99.85] | [99.71,99.88] |

[Download CSV](data/S5.csv)

## S6 · Class-wise performance

Final four-scale model on 4,174 DeepHisto test patches. Mean ± sample SD (%) over seeds 42, 123 and 666. In each confusion matrix rows are true labels, columns are predictions and cells are patch counts.

| Class | Patches | Recall | F1 |
| --- | --- | --- | --- |
| Astrocytoma | 465 | 94.27 ± 0.62 | 93.33 ± 0.71 |
| Glioblastoma | 241 | 99.72 ± 0.24 | 99.86 ± 0.12 |
| Necrosis | 90 | 48.15 ± 10.56 | 63.89 ± 9.35 |
| Normal brain | 2,947 | 99.75 ± 0.05 | 99.09 ± 0.13 |
| Oligodendroglioma | 431 | 92.03 ± 1.80 | 92.31 ± 0.84 |

[Download CSV](data/S6.csv)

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

| Dataset | Metric | TopoFormer | Virchow2 | Δ (pp) | 95% CI | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| DeepHisto | Accuracy | 97.23 ± 0.36 | 95.63 ± 0.81 | +1.60 | [+1.01,+2.19] | 0.001 |
| DeepHisto | Balanced Accuracy | 86.78 ± 2.41 | 91.15 ± 4.43 | -4.37 | [-6.46,-2.33] | 0.001 |
| DeepHisto | Macro Precision | 96.11 ± 0.24 | 93.77 ± 0.97 | +2.34 | [+1.02,+3.49] | 0.003 |
| DeepHisto | Macro Specificity (OvR) | 98.87 ± 0.19 | 98.99 ± 0.23 | -0.12 | [-0.37,+0.11] | 0.299 |
| DeepHisto | Macro F1 | 89.70 ± 2.18 | 91.38 ± 2.91 | -1.68 | [-3.75,+0.18] | 0.192 |
| DeepHisto | Macro AUROC (OvR) | 99.85 ± 0.05 | 99.21 ± 0.29 | +0.64 | [+0.49,+0.81] | 0.001 |
| CRC | Accuracy | 97.06 ± 0.24 | 96.86 ± 0.28 | +0.20 | [-0.18,+0.59] | 0.948 |
| CRC | Balanced Accuracy | 95.69 ± 0.78 | 95.60 ± 0.65 | +0.09 | [-0.45,+0.64] | 1.000 |
| CRC | Macro Precision | 95.98 ± 0.33 | 95.04 ± 0.77 | +0.94 | [+0.39,+1.49] | 0.005 |
| CRC | Macro Specificity (OvR) | 99.64 ± 0.03 | 99.62 ± 0.03 | +0.02 | [-0.03,+0.06] | 1.000 |
| CRC | Macro F1 | 95.67 ± 0.61 | 95.14 ± 0.64 | +0.53 | [-0.05,+1.13] | 0.301 |
| CRC | Macro AUROC (OvR) | 99.80 ± 0.04 | 99.49 ± 0.21 | +0.31 | [+0.23,+0.39] | 0.001 |

[Download CSV](data/S7.csv)

[Back to index](README.md)
