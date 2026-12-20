# Reproducing TopoFormer results

The [command index](TABLE-COMMANDS.md) lists the inputs and computation for each table. [Supplementary results](../docs/experiments/README.md) include printable tables and aggregate CSVs. The [benchmark records](benchmarks/) provide TopoFormer test predictions, checkpoint SHA-256 values and fitted fusion parameters for three runs each on DeepHisto and CRC. The [TCGA-UT records](external/) provide the same items for the three-class TopoFormer evaluated on original and Reinhard-normalized patches (Table III). Additional study records remain on the study server. Public commands use your local datasets and model files.

## PH extraction environment

Use a fresh **Linux x86-64, CPython 3.11** environment at the repository root. The lock covers the four native PH maps and pooled 1,600-component vector computed by `ph.features.extract`. It isolates PH extraction from the GPU training stack.

```bash
python3.11 -m venv .venv-ph
source .venv-ph/bin/activate
python -m pip install -r reproducibility/requirements.lock
python -m pip check
python -m reproducibility.check_ph briancancer path/to/patch.png
python -m reproducibility.check_ph crc path/to/patch.tif
deactivate
```

The checks use thresholds 200 and 180, respectively. The single-tile command prints array dimensions and SHA-256 hashes of contiguous array bytes. Compare only identical source images and preprocessing. A successful shape check alone cannot establish model accuracy.

For whole-dataset cache materialization, training and evaluation, use the [project environment](../README.md#environment-and-installation) in a separate environment. The dataset loader in `prepare_ph.py` imports training modules. Both environments pin GUDHI 3.10.0.

## PH cache settings

| Setting | DeepHisto | CRC |
| --- | --- | --- |
| Grayscale input size | 128 × 128 | 224 × 224 |
| Selected threshold | 200 | 180 |
| Windows and strides, pixels | 16, 32, 64, 128 | 16, 32, 64, 128 |
| Native map widths | 8, 4, 2, 1 | 14, 7, 3, 1 |

Use area resizing, one dilation with a 2 × 2 kernel, complete windows from the upper left, alpha-complex H1, 20 × 20 persistence images and bandwidth 1.0. The pyramid uses nearest-neighbor upsampling and addition. Global pooling precedes grid expansion. The CRC coarse grids supply crop context. Keep separate cache paths for each dataset and threshold.

## Overlap audit

Run `python -m reproducibility.overlap` from the repository root. The public DeepHisto split stores source prefixes and tile coordinates. Count each internal validation patch once if any same-source training patch overlaps its 512 × 512 footprint. This check uses the training partition only. It does not infer patient IDs from filenames.

## Version history

The reported model implementation and original parameter counts are from `v2.0-jbhi`. The reproducibility revision aligns the GUDHI dependency with the manuscript and adds documentation and verification tools. The model and training algorithms are unchanged.
