# TopoFormer benchmark predictions and fitted classifiers

These records cover the full TopoFormer rows of Tables I and IV. The model code is tagged [v2.1-jbhi](https://github.com/samanolab/TopoFormer/tree/v2.1-jbhi). The files here add the test outputs and the fitted late-fusion parameters.

| Test set | Patches per run | Seeds | PH threshold | CSV rows |
| --- | ---: | --- | ---: | ---: |
| [DeepHisto](DeepHisto.csv) | 4,174 | 42, 123, 666 | 200 | 12,522 |
| [CRC](CRC.csv) | 7,180 | 12, 42, 666 | 180 | 21,540 |

Each row gives a zero-based `image_index`, the run seed, the true and predicted class indices, and one probability per class. The `p_` columns give the class order, starting at zero. To match an index to the public split, take the `test` array from [briancancer_splits.npz](../../assets/briancancer_splits.npz) or [crc_splits.npz](../../assets/crc_splits.npz), keep the last two components of each path as `class/filename`, and sort those strings lexicographically in Python. An index identifies the same patch across all three seeds of a dataset.

## Recompute Table I

Run this from the repository root with NumPy and scikit-learn installed. The six metrics are accuracy, balanced accuracy, macro precision, macro one-vs-rest specificity, macro F1, and macro one-vs-rest AUROC. Compute each metric per seed and report the mean and sample standard deviation across seeds.

```bash
python - <<'PY'
import numpy as np
from report import METRICS, measures

for name in ("DeepHisto", "CRC"):
    data = np.loadtxt(f"reproducibility/benchmarks/{name}.csv", delimiter=",", skiprows=1)
    runs = []
    for seed in np.unique(data[:, 1]):
        rows = data[data[:, 1] == seed]
        runs.append(measures(rows[:, 2].astype(int), rows[:, 4:]))
    scores = 100 * np.array(runs)
    for metric, mean, sd in zip(METRICS, scores.mean(0), scores.std(0, ddof=1)):
        print(f"{name} {metric} {mean:.2f} +/- {sd:.2f}")
PY
```

## Checkpoints and fusion

[Checkpoint checksums](checkpoint_checksums.csv) identify the selected weights by dataset, seed, and SHA-256 of the original checkpoint file. Each run used the raw weights from the epoch with the highest validation balanced accuracy of the EMA DFDA head.

Each [fusion archive](fusion/) is named `{dataset}_{seed}.npz`. Load it with `np.load(path, allow_pickle=False)`. The training-set statistics and fitted class-balanced logistic regression parameters are sufficient to score matching pre-DNFD visual features and pooled PH vectors. The six classifiers were reconstructed from the training features and checked against every saved test probability. To apply the parameters to a batch, use the following with 4,096 visual and 1,600 PH features per patch in the order exported by [report.py](../../report.py).

```python
import numpy as np
from scipy.special import softmax
from report import unit

def predict(archive, visual, ph):
    with np.load(archive, allow_pickle=False) as m:
        v = unit((visual - m["visual_mean"]) / m["visual_sd"])
        h = unit((ph - m["ph_min"]) / m["ph_range"])
        features = np.concatenate([v, float(m["ph_weight"]) * h], axis=1)
        return m["classes"], softmax(features @ m["coef"].T + m["intercept"], axis=1)
```

The saved divisors already include the numerical safeguards used during fitting. The PH weight is 0.3. These releases cover the two full-model benchmarks. The [command index](../TABLE-COMMANDS.md) distinguishes independent checks from analyses requiring additional study records.
