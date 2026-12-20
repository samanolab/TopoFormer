"""Count validation tiles intersecting any training tile from the same source."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def position(path):
    source, x, y, *_ = Path(str(path)).name.split(".")
    return source, int(x), int(y)


width = 512
cells = defaultdict(list)
with np.load("assets/briancancer_splits.npz", allow_pickle=False) as split:
    for source, x, y in map(position, split["train"]):
        cells[source, x // width, y // width].append((x, y))
    val = split["val"]
    total = Counter()
    overlapping = Counter()
    for path in val:
        source, x, y = position(path)
        label = Path(str(path)).parent.name
        total[label] += 1
        overlapping[label] += any(
            abs(a - x) < width and abs(b - y) < width
            for i in range(x // width - 1, x // width + 2)
            for j in range(y // width - 1, y // width + 2)
            for a, b in cells.get((source, i, j), ())
        )
    count = sum(overlapping.values())
    print(f"Overlapping validation tiles: {count}/{len(val)} ({count / len(val):.1%})")
    for label, n in sorted(total.items()):
        print(f"{label}: {overlapping[label]}/{n} ({overlapping[label] / n:.2%})")
