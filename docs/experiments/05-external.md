# TCGA-UT and paired uncertainty

Normalized BACC was 58.14%, case-weighted accuracy 62.92% and oligodendroglioma recall 9.58% [3.17, 16.57]. Transfer remained limited. See S17 in the fusion section for both GV comparisons.

The [external TopoFormer files and verification command](../../reproducibility/external/) cover all 786 patches under both image conditions and all three seeds.

## Table III · Paired case contrasts

Differences in percentage points (pp) with 95% percentile intervals. TopoFormer and LoRA-adapted DINOv3 use the same stratified bootstrap draws. Resample cases within institution and diagnosis 10,000 times, keeping patches, three runs, both models and both image conditions together. Uncertainty is conditional on these runs and strata. Source confounding remains possible.

| Contrast | Δ ACC (pp) [95% CI] | Δ BACC (pp) [95% CI] |
| --- | ---: | ---: |
| TopoFormer minus DINOv3, original | 7.21 [4.44, 10.14] | 5.40 [3.40, 7.48] |
| TopoFormer minus DINOv3, normalized | 8.40 [5.71, 11.28] | 6.68 [4.43, 9.13] |
| Normalized minus original, TopoFormer | 15.35 [11.67, 19.11] | 13.08 [9.92, 16.52] |
| Normalized minus original, DINOv3 | 14.16 [11.13, 17.14] | 11.80 [9.40, 14.27] |

[Download paired contrasts for Table III (CSV)](data/Table-III.csv)

## S1 · Institutional cohort

We matched TCGA-UT image identifiers in the [cohort manifest](../../assets/TCGA_UT_786_sample_manifest.csv) to the WHO 2021 glioma labels in [Matrix_WHO2021.csv](https://github.com/sysbiomed/MONET/blob/177a5a42cd6abe17b9debbead59edb5d61d2bfd1/Final-outputs/Matrix_WHO2021.csv) from [Leiria de Mendonça et al. (2025)](https://doi.org/10.1038/s41597-025-05117-2). The field `classification.2021_simplified.labels` agrees with all 83 cases and 786 patches.

Case / patch counts by diagnosis. TCGA-UT comprises 83 cases, 187 whole slides and 786 patches from six institutions. Astro. denotes astrocytoma, GBM glioblastoma and Oligo. oligodendroglioma.

| Institution (TSS) | Total | Astro. | GBM | Oligo. |
| --- | --- | --- | --- | --- |
| Emory University (14) | 21 / 299 | 2 / 29 | 19 / 270 | 0 / 0 |
| University of Florida (26, DH) | 26 / 118 | 9 / 35 | 11 / 50 | 6 / 33 |
| Memorial Sloan Kettering Cancer Center (HW) | 13 / 56 | 6 / 25 | 1 / 4 | 6 / 27 |
| University of North Carolina (OX) | 1 / 4 | 0 / 0 | 1 / 4 | 0 / 0 |
| University of New South Wales (TM) | 16 / 100 | 8 / 50 | 2 / 16 | 6 / 34 |
| Huntsman Cancer Institute (VM) | 6 / 209 | 4 / 143 | 0 / 0 | 2 / 66 |
| Pooled | 83 / 786 | 29 / 282 | 34 / 344 | 20 / 160 |

[Download CSV](data/S1.csv)

## S15 · Institutional performance

Table III predictions from three runs matched to S1 by manifest ID. Case accuracy averages within-case patch accuracy. Recall is patch-level by diagnosis. Values are percentages with 95% case-bootstrap CIs. A dash indicates an absent class and † a single case without a CI. Small strata limit comparisons. Pooled BACC rose from 45.06 [41.58, 48.82] to 58.14 [53.76, 62.61] after Reinhard normalization. Oligodendroglioma recall remained 9.58 [3.17, 16.57].

| Condition | Institution | Case ACC | Astrocytoma | GBM | Oligodendroglioma |
| --- | --- | --- | --- | --- | --- |
| Original | Emory University (14) | 42.00 [29.16, 55.59] | 70.11 [3.70, 100.00] | 39.63 [28.05, 53.15] | — |
| Original | University of Florida (26, DH) | 46.56 [39.96, 53.82] | 98.10 [95.83, 100.00] | 28.00 [12.67, 44.00] | 2.02 [0.00, 6.06] |
| Original | Memorial Sloan Kettering Cancer Center (HW) | 46.52 [46.15, 47.25] | 100.00 [100.00, 100.00] | 0.00† | 1.23 [0.00, 3.23] |
| Original | University of North Carolina (OX) | 100.00† | — | 100.00† | — |
| Original | University of New South Wales (TM) | 54.13 [53.05, 55.21] | 99.33 [97.73, 100.00] | 35.42 [29.17, 41.67] | 0.00 [0.00, 0.00] |
| Original | Huntsman Cancer Institute (VM) | 66.67 [66.67, 66.67] | 100.00 [100.00, 100.00] | — | 0.00 [0.00, 0.00] |
| Original | Pooled | 48.95 [45.06, 52.97] | 96.57 [92.41, 99.89] | 37.98 [28.97, 48.49] | 0.62 [0.00, 1.54] |
| Reinhard | Emory University (14) | 73.47 [61.73, 84.61] | 68.97 [0.00, 100.00] | 72.84 [61.06, 84.82] | — |
| Reinhard | University of Florida (26, DH) | 58.18 [44.29, 71.58] | 79.05 [57.78, 100.00] | 63.33 [38.46, 83.33] | 25.25 [0.00, 55.56] |
| Reinhard | Memorial Sloan Kettering Cancer Center (HW) | 51.89 [47.25, 57.75] | 100.00 [100.00, 100.00] | 0.00† | 16.05 [3.17, 28.89] |
| Reinhard | University of North Carolina (OX) | 100.00† | — | 100.00† | — |
| Reinhard | University of New South Wales (TM) | 62.46 [60.28, 65.33] | 99.33 [97.73, 100.00] | 89.58 [83.33, 95.83] | 7.84 [0.00, 15.91] |
| Reinhard | Huntsman Cancer Institute (VM) | 65.48 [63.43, 66.67] | 98.14 [95.04, 100.00] | — | 0.00 [0.00, 0.00] |
| Reinhard | Pooled | 62.92 [57.59, 68.17] | 93.14 [87.26, 98.33] | 71.71 [62.11, 81.40] | 9.58 [3.17, 16.57] |

[Download CSV](data/S15.csv)

[Back to index](README.md)
