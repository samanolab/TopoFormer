# Matched fusion and transfer

With GV, DeepHisto BACC fell from 87.06% to 86.78%. The CRC difference was under 0.01 pp before rounding. On TCGA-UT the change was −0.39 pp before normalization and +0.37 pp afterward.

## Table IV · Matched LR comparison

Six frozen checkpoints, three per dataset. Both inputs include TopoCTI. Z-score the same pre-DNFD visual features using training statistics. Min–max scale the 1,600-D global PH vector on training data. L2-normalize each block separately, weight PH by 0.3 and concatenate when present. Both arms fit class-balanced L2-regularized LR with C = 1, L-BFGS, tolerance 10⁻⁴ and at most 2,000 iterations. Results are mean ± sample SD (%). Table IV differences are calculated before rounding. Both CRC changes for GV were below 0.01 pp. DINOv3 + Global Vector uses frozen CLS features and seeded training-set bootstraps. The external DINOv3 comparator in Table III uses LoRA.

The channel-wise visual gate is g = sigmoid(Wg LN([topology-conditioned DINO features, ConvNeXt features]) + bg). This gate precedes the matched LR comparison.

[Download the matched GV comparison from Table IV (CSV)](data/Table-IV.csv)

## S17 · External global vector

Three frozen three-class DeepHisto checkpoints. Both LR arms were fitted on DeepHisto training data and held fixed on the same 786 TCGA-UT patches. Three-run means (%). Differences (+GV minus −GV, pp) precede rounding. Resample cases within institution and diagnosis 10,000 times, keeping conditions, arms, runs and patches together. Intervals are unadjusted for multiple comparisons. The direction differs between original and normalized images.

[Download S17 results (CSV)](data/S17.csv)

[Back to index](README.md)
