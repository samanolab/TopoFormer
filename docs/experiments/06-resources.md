# Profiling and reproducibility

The [PH environment](../../reproducibility/requirements.lock) pins GUDHI 3.10.0. The [reproducibility guide](../../reproducibility/README.md) separates this environment from model training. [Public benchmark records](../../reproducibility/benchmarks/) include TopoFormer's per-image test predictions, checkpoint SHA-256 checksums and fitted fusion parameters for DeepHisto and CRC.

## S2 · A40 profiling

NVIDIA A40. Original and input sizes are in pixels. One forward pass per FLOP estimate. GB denotes peak inference memory. Latency uses batch 1 and throughput batch 8, both model-only. Training excludes backbone pretraining. Full-model parameter counts were measured with v2.0-jbhi and are unchanged in v2.1-jbhi. Trainable counts include LoRA and associated trainable modules.

| Dataset | Model | Original px | Input px | Parameters | Trainable | GFLOPs | Train h | GB | ms | img/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepHisto | TopoFormer | 512² | 224² | 6.870B | 66.189M | 3249.4 | 2.15 | 28.57 | 221.2 | 5.8 |
| DeepHisto | DINOv3 | 512² | 224² | 6.732B | 15.75M | 2,731.81 | 2.22 | 13.57 | 61.80 | 24.19 |
| DeepHisto | DINOv2 | 512² | 224² | 87.47M | 888.58K | 46.78 | 0.07 | 0.20 | 6.96 | 621.70 |
| CRC | TopoFormer | 224² | 224² | 6.870B | 66.190M | 3249.4 | 5.63 | 28.57 | 220.9 | 5.8 |
| CRC | DINOv3 | 224² | 224² | 6.732B | 15.77M | 2,731.81 | 5.81 | 13.58 | 62.15 | 23.79 |
| CRC | DINOv2 | 224² | 224² | 87.47M | 891.66K | 46.78 | 0.32 | 0.21 | 7.22 | 621.34 |

[Download CSV](data/S2.csv)

## S4 · PH preprocessing

Time per image in milliseconds. PH generation is approximate. Cached end-to-end timing uses offline PH. Online timing includes generation. End-to-end and model-only measurements were independent.

| Dataset | PH ms | Cached ms | Online ms |
| --- | --- | --- | --- |
| DeepHisto | ≈2350.0 | 209.9 | 2563.2 |
| CRC | ≈1850.0 | 206.6 | 2057.4 |

[Download CSV](data/S4.csv)

[Model parameter counts and profiling configuration](../../README.md#computational-considerations)

[Back to index](README.md)
