# TCGA-UT external validation

[Per-patch probabilities](TCGA_UT.csv) cover the full three-class TopoFormer in Table III. Each of the 786 patches appears once per seed (42, 123, 666) and condition (`original`, `reinhard`), giving 4,716 rows. The same checkpoint and classifier were used for both conditions within a seed. Training and fitting used DeepHisto, with no fitting on TCGA-UT.

- `image_index` is the zero-based row in the [public manifest](../../assets/TCGA_UT_786_sample_manifest.csv), excluding the header and preserving file order.
- `y_true` and `y_pred` use 0 for astrocytoma, 1 for glioblastoma and 2 for oligodendroglioma. The probability columns follow this order.
- [Checkpoint SHA-256 values](checkpoint_checksums.csv) identify the three selected weights. They are distinct from the five-class DeepHisto checkpoints.
- [Fitted classifiers](fusion/) contain the training statistics, class order, PH weight (0.3), LR coefficients and intercepts. Use the [same prediction function](../benchmarks/#checkpoints-and-fusion) with `TCGA_UT_<seed>.npz`, the matching 4,096 visual features and the 1,600 PH values. The reconstructed classifiers reproduced the saved probabilities for all 4,716 rows.

## Subtype labels

The images come from TCGA-UT. Join the first 12 characters of `WSI_ID` in the manifest to `Patient_ID` in [Matrix_WHO2021.csv](https://github.com/sysbiomed/MONET/blob/177a5a42cd6abe17b9debbead59edb5d61d2bfd1/Final-outputs/Matrix_WHO2021.csv) from [Leiria de Mendonça et al. (2025)](https://doi.org/10.1038/s41597-025-05117-2). The field `classification.2021_simplified.labels` matches `OriginalFolder` for all 786 patches. The corresponding `MappedLabel5to3` values are `astro`, `gbm` and `oligo`.

## Recompute Table III

Run from the repository root. Compute the six metrics per run, then report their mean and sample standard deviation in percent.

```bash
python - <<'PY'
import numpy as np
from report import METRICS, measures

data = np.genfromtxt("reproducibility/external/TCGA_UT.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
for condition in ("original", "reinhard"):
    runs = []
    for seed in (42, 123, 666):
        rows = data[(data["condition"] == condition) & (data["seed"] == seed)]
        np.testing.assert_array_equal(rows["image_index"], np.arange(786))
        p = np.column_stack([rows[k] for k in ("p_astro", "p_gbm", "p_oligo")])
        np.testing.assert_array_equal(p.argmax(1), rows["y_pred"])
        runs.append(measures(rows["y_true"], p))
    scores = 100 * np.array(runs)
    for metric, mean, sd in zip(METRICS, scores.mean(0), scores.std(0, ddof=1)):
        print(f"{condition} {metric} {mean:.2f} +/- {sd:.2f}")
PY
```

The [paired model contrasts](../../docs/experiments/05-external.md) also require DINOv3 predictions. The [GV comparison](../../docs/experiments/01-fusion.md) also requires the visual-only classifier. These controls are outside this full-model release.
