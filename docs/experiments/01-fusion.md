# Matched fusion and transfer

With GV, DeepHisto BACC fell from 87.06% to 86.78%. The CRC difference was under 0.01 pp before rounding. On TCGA-UT the change was −0.39 pp before normalization and +0.37 pp afterward.

## Table IV · Matched LR comparison

Six frozen checkpoints, three per dataset. Both inputs include TopoCTI. Z-score the same pre-DNFD visual features using training statistics. Min–max scale the 1,600-D global PH vector on training data. L2-normalize each block separately, weight PH by 0.3 and concatenate when present. Both arms fit class-balanced L2-regularized LR with C = 1, L-BFGS, tolerance 10⁻⁴ and at most 2,000 iterations. Results are mean ± sample SD (%). The unrounded changes on CRC were each below 0.01 pp. DINOv3 + Global Vector uses frozen CLS features and seeded training-set bootstraps. The external DINOv3 comparator in Table III uses LoRA.

The channel-wise visual gate is g = sigmoid(Wg LN([topology-conditioned DINO features, ConvNeXt features]) + bg). This gate precedes the matched LR comparison.

| Dataset | LR input | ACC | BACC |
| --- | --- | --- | --- |
| DeepHisto | Fused visual features | 97.36 ± 0.29 | 87.06 ± 2.01 |
| DeepHisto | Fused visual features + PH | 97.23 ± 0.36 | 86.78 ± 2.41 |
| CRC | Fused visual features | 97.05 ± 0.27 | 95.68 ± 0.84 |
| CRC | Fused visual features + PH | 97.06 ± 0.24 | 95.69 ± 0.78 |

[Download CSV](data/Table-IV.csv)

## S17 · External global vector

Three frozen three-class DeepHisto checkpoints. Both LR arms were fitted on DeepHisto training data and held fixed on the same 786 TCGA-UT patches. Three-run means (%). Differences (+GV minus −GV, pp) precede rounding. Resample cases within institution and diagnosis 10,000 times, keeping conditions, arms, runs and patches together. Intervals are unadjusted for multiple comparisons. The direction differs between original and normalized images.

| Condition | Metric | −GV | +GV | Δ (pp) | 95% CI |
| --- | --- | --- | --- | --- | --- |
| Original | Accuracy | 51.91 | 51.40 | -0.51 | [-0.83,-0.20] |
| Original | Balanced accuracy | 45.45 | 45.06 | -0.39 | [-0.63,-0.15] |
| Original | Case-weighted accuracy | 49.50 | 48.95 | -0.54 | [-0.93,-0.20] |
| Original | Oligodendroglioma recall | 0.62 | 0.62 | 0.00 | [0.00,0.00] |
| Reinhard normalized | Accuracy | 66.33 | 66.75 | +0.42 | [+0.17,+0.69] |
| Reinhard normalized | Balanced accuracy | 57.78 | 58.14 | +0.37 | [+0.11,+0.65] |
| Reinhard normalized | Case-weighted accuracy | 62.57 | 62.92 | +0.35 | [-0.19,+0.90] |
| Reinhard normalized | Oligodendroglioma recall | 9.17 | 9.58 | +0.42 | [0.00,+0.99] |

[Download CSV](data/S17.csv)

[Back to index](README.md)
