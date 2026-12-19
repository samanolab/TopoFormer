"""Compute a table row from three runs on the same split."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from report import METRICS, measures

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("files", type=Path, nargs=3, metavar="NPZ")
files = parser.parse_args().files
if len({path.resolve() for path in files}) != 3:
    parser.error("Provide three distinct run files")

rows = []
for path in files:
    with np.load(path, allow_pickle=False) as data:
        ids, classes = data["paths"], data["classes"]
        y, prob = data["y_true"], data["probabilities"]
    if prob.shape != (len(y), len(classes)) or len(ids) != len(y) or len(np.unique(ids)) != len(y):
        parser.error(f"Inconsistent dimensions or duplicate image IDs in {path}")
    if (prob < 0).any() or not np.allclose(prob.sum(axis=1), 1):
        parser.error(f"Invalid probabilities in {path}")
    order = np.argsort(ids)
    if not rows:
        reference = ids[order], y[order], classes
    elif not all(np.array_equal(a, b) for a, b in zip(reference, (ids[order], y[order], classes))):
        parser.error(f"Different image IDs, labels or class order in {path}")
    rows.append([*measures(y, prob), f1_score(y, prob.argmax(axis=1), average="weighted")])

values = 100 * np.asarray(rows)
print("metric,mean_percent,sample_sd_percent")
for metric, mean, sd in zip((*METRICS, "weighted_f1"), values.mean(0), values.std(0, ddof=1)):
    print(f"{metric},{mean:.8f},{sd:.8f}")
