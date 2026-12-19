# Attribution and model controls

The DFDA explanation precedes late fusion. Only the global vector was recomputed in S8. S16 compares all five models on the same nonzero-CAM patches.

## S16 · Zero-CAM and common patches

DFDA before late fusion. Zero-CAM exclusions are patch counts in class order. DH uses astrocytoma, glioblastoma, necrosis, normal brain and oligodendroglioma. CRC uses ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR and TUM. Mean faithfulness gaps (pp) use the same patches for all five models (176/200 DH, 169/198 CRC). Occlusion recomputed PH. On CRC at 5%, the ordering between TopoFormer and the model without DNFD reversed from 0.22 vs 0.30 on model-specific subsets to 0.34 vs 0.29 on the intersection.

| Model | DH excluded | CRC excluded | DH 5% | DH 10% | DH 20% | CRC 5% | CRC 10% | CRC 20% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TopoFormer (DFDA) | 2,2,0,0,1 | 0,1,2,1,0,0,1,1,1 | 0.72 | 2.19 | 4.49 | 0.34 | 0.88 | 1.13 |
| Without ConvNeXt | 0,4,0,4,0 | 0,1,0,0,0,0,0,0,1 | -0.01 | -0.01 | -0.55 | -0.06 | 0.46 | -0.20 |
| Without DNFD | 0,14,0,0,0 | 0,0,0,0,0,1,0,1,0 | 0.37 | 1.84 | 2.81 | 0.29 | 0.28 | -0.62 |
| Without TopoCTI | 0,1,0,0,0 | 4,10,0,1,1,0,1,1,1 | 0.25 | 1.59 | 3.10 | -0.14 | 0.08 | 0.00 |
| DINOv3 | 0,0,0,0,0 | 0,0,0,0,0,0,0,0,0 | 0.16 | 1.52 | 1.89 | 1.20 | 0.39 | 1.44 |

[Download CSV](data/S16.csv)

## S8 · Background and defocus

Only the global PH vector changed. The visual features and fitted LR stayed fixed. D is the median L2 distance between the clean and perturbed vectors divided by the sum of their L2 norms. ΔBA is the mean change in balanced accuracy across three seeds (pp). Paired class-stratified 95% intervals use 2,000 patch resamples.

Background replacement used 16 × 16 bright, low-saturation training tiles on edge-connected areas outside a guarded HSV tissue mask (at least 5% of the patch and 25% of one edge). DH used 64 patches from two classes and CRC 171 from seven. Blur and shuffle used 32 patches per class except CRC BACK. Shuffle blocks measured 8 px on DH and 14 px on CRC. No predictions or CRC masks changed under background replacement. The 90th percentile of D on DH was 0.170. This test cannot establish end-to-end invariance.

| Perturbation | DH D | DH ΔBA | CRC D | CRC ΔBA |
| --- | --- | --- | --- | --- |
| Background replacement | 0.010 [0.001, 0.018] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] |
| Blur (σ=0.8 px) | 0.383 [0.315, 0.432] | 0.00 [0.00, 0.00] | 0.281 [0.262, 0.292] | 0.13 [0.00, 0.39] |
| Blur (σ=1.6 px) | 0.706 [0.685, 0.735] | 0.21 [0.00, 0.63] | 0.634 [0.609, 0.658] | 0.13 [0.00, 0.39] |
| Tissue block shuffle | 0.192 [0.167, 0.209] | 0.00 [0.00, 0.00] | 0.144 [0.133, 0.162] | -0.13 [-0.39, 0.00] |

[Download CSV](data/S8.csv)

## S10 · Decoder heads

DeepHisto mean ± sample SD (%) for the two trained heads before late fusion. Neither head is the visual-only LR control in Table IV. AUROC uses one-vs-rest.

| Decoder | ACC | BACC | Macro precision | Macro F1 | AUROC |
| --- | --- | --- | --- | --- | --- |
| DFDA | 96.48 ± 0.44 | 80.66 ± 2.91 | 96.25 ± 0.21 | 82.91 ± 3.81 | 99.67 ± 0.29 |
| NFDA | 13.74 ± 6.79 | 23.31 ± 7.59 | 18.76 ± 14.51 | 8.27 ± 4.08 | 54.43 ± 4.12 |

[Download CSV](data/S10.csv)

## S9 · DNFD loss ablations

DeepHisto mean ± SD (%) across seeds 42, 123 and 666. Single-loss ablations set one weight to zero with the same data splits, schedule and late fusion. Removing DNFD removes both terms.

| Configuration | Decoupling | Auxiliary | ACC | BACC | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| TopoFormer (Ours) | On | On | 97.23 ± 0.36 | 86.78 ± 2.41 | 89.70 ± 2.18 |
| w/o Decoupling Loss | Off | On | 97.01 ± 0.47 | 85.03 ± 0.50 | 88.03 ± 0.63 |
| w/o Auxiliary Loss | On | Off | 95.87 ± 2.23 | 81.80 ± 5.06 | 84.55 ± 5.44 |
| w/o DNFD | -- | -- | 96.74 ± 0.96 | 84.24 ± 4.83 | 86.95 ± 4.96 |

[Download CSV](data/S9.csv)

## S11 · Branch probes and HSIC

Frozen 256-D branches. Multinomial LR used standardized features and a stratified 10% training holdout (split seed 42). Test set size 4,174. HSIC sampled up to 300 unstandardized test features per class without replacement for each seed (n = 1,231). The RBF bandwidth is the square root of the median pairwise squared distance. K is the RBF Gram matrix, L is the label equality matrix and H centers observations. HSIC = tr(KHLH)/(n − 1)².

Information concentration is the branch share of the sum of mean HSIC values. All six label permutation tests gave zero exceedances in 200 permutations each (one-sided p = 1/201). AUROC is on the 0–1 scale.

| Metric | Discriminative | Nuisance |
| --- | --- | --- |
| Accuracy (%) | 96.50 ± 0.45 | 93.68 ± 4.32 |
| Balanced Accuracy (%) | 80.55 ± 2.24 | 76.41 ± 7.79 |
| Macro F1 (%) | 82.63 ± 2.99 | 78.43 ± 10.39 |
| Macro AUROC (OvR) | 0.9965 ± 0.0010 | 0.9464 ± 0.0364 |
| HSIC(f,y) | 0.0630 ± 0.0005 | 0.0163 ± 0.0027 |
| Information Concentration (%) | 79.5 | 20.5 |

[Download CSV](data/S11.csv)

## S12 · Stain probes

Three-seed mean ± sample SD (%). Binary LR (C = 1) used frozen 256-D features. Five class-stratified folds kept original/shifted pairs together. Centering by diagnosis and standardization used training folds only. One CRC patch lacked sufficient stained tissue. Δ is NFDA minus DFDA accuracy in pp with paired class-stratified 95% CIs (2,000 patch resamples). Both branches encoded stain shift.

Macenko used an optical-density threshold of 0.15, angular percentiles 1 and 99, and residual factor 1.0. Targets used 32 DeepHisto test patches (seed 2026) or CRC input patches with fixed checkpoints.

| Dataset | Pairs | DFDA ACC | NFDA ACC | DFDA AUROC | NFDA AUROC | Δ ACC (pp) [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| DeepHisto | 4,174 | 77.84 ± 0.73 | 74.44 ± 1.88 | 85.75 ± 0.83 | 81.78 ± 2.15 | -3.40 [-3.94, -2.88] |
| CRC | 7,179 | 65.53 ± 0.60 | 65.25 ± 0.88 | 72.92 ± 0.84 | 72.04 ± 1.90 | -0.28 [-0.61, 0.06] |

[Download CSV](data/S12.csv)

## S14 · Feature separation

Frozen public baseline weights and the validation-selected seed-42 TopoFormer. High-dimensional metrics use class-balanced cosine distances on L2-normalized features from the full test sets. Ratio = Inter/Intra. T15 is trustworthiness and O15 is 15-neighbor overlap. t-SNE uses perplexity 30 and shared stratified subsets (570 DH, 1,080 CRC). Entries give median [min, max] over initialization seeds 0–4. DINOv3 has the highest CRC ratio.

| Dataset | Model | Silhouette | Intra | Inter | Ratio | T15 | O15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepHisto | TopoFormer | 0.5817 | 0.2499 | 0.8280 | 3.3133 | 0.9870 [0.9867, 0.9872] | 0.640 [0.637, 0.645] |
| DeepHisto | DINOv3 | 0.3429 | 0.0416 | 0.0841 | 2.0214 | 0.9756 [0.9750, 0.9767] | 0.583 [0.581, 0.589] |
| DeepHisto | DINOv2 | 0.3052 | 0.0675 | 0.1185 | 1.7560 | 0.9758 [0.9744, 0.9770] | 0.589 [0.589, 0.592] |
| DeepHisto | SwinV2 | 0.3654 | 0.2286 | 0.4540 | 1.9860 | 0.9796 [0.9793, 0.9797] | 0.631 [0.630, 0.634] |
| CRC | TopoFormer | 0.4831 | 0.4271 | 0.9273 | 2.1713 | 0.9929 [0.9928, 0.9931] | 0.678 [0.676, 0.680] |
| CRC | DINOv3 | 0.1546 | 0.1357 | 0.3126 | 2.3029 | 0.9778 [0.9771, 0.9780] | 0.589 [0.586, 0.590] |
| CRC | DINOv2 | 0.1920 | 0.1692 | 0.3611 | 2.1340 | 0.9804 [0.9796, 0.9809] | 0.585 [0.585, 0.589] |
| CRC | SwinV2 | 0.2115 | 0.4418 | 0.7379 | 1.6703 | 0.9847 [0.9845, 0.9852] | 0.617 [0.616, 0.617] |

[Download CSV](data/S14.csv)

[Back to index](README.md)
