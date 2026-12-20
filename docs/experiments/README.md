# TopoFormer experimental results

The [five-page supplement](supplementary-tables.pdf) contains the full tables and numbered methods sections. The [command index](../../reproducibility/TABLE-COMMANDS.md) distinguishes public computations from analyses requiring the study archive. Use the identifiers below to find complete tables, controls and statistical details. DH = DeepHisto. ACC = accuracy. BACC = balanced accuracy. Δ is measured in percentage points unless specified.

| Question | Results | Included tables |
| --- | --- | --- |
| 1 | [Matched fusion and transfer](01-fusion.md) | Table IV · S17 |
| 2 | [CRC coverage and PH scales](02-geometry.md) | III-D and III-E · S3 · S13 |
| 3 | [Attribution and model controls](03-attribution.md) | Fig. 3 · S8–S12 · S14 · S16 |
| 4 | [Split audit and uncertainty](04-validation.md) | S5–S7 |
| 5 | [TCGA-UT and paired uncertainty](05-external.md) | Table III · S1 · S15 |
| 6 | [Profiling and reproducibility](06-resources.md) | S2 · S4 · VI |

The one-page supplement presents the main results of S5–S8, S16 and S17 and the paired contrasts for Table III. These chapters give the additional metrics, site-level estimates and confusion matrices. The CSVs for Tables III and IV contain the paired contrasts and the matched global vector comparison, respectively. [Public benchmark records](../../reproducibility/benchmarks/) include TopoFormer's per-image test predictions, checkpoint SHA-256 checksums and fitted fusion parameters for DeepHisto and CRC. [External records](../../reproducibility/external/) cover both TCGA-UT image conditions.

The [manuscript bibliography](references.bib) lists the cited works in order of first citation. Table I uses the publication years for DINOv2 (2024) and Inception-ResNetV2 (2017). Section IV-D groups CRCCN-Net with CNNs and DINOv3-FD with Transformers.
