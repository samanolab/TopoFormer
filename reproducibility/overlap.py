"""Count validation tiles intersecting any training tile from the same source."""
from collections import defaultdict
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
    count = 0
    for source, x, y in map(position, val):
        count += any(
            abs(a - x) < width and abs(b - y) < width
            for i in range(x // width - 1, x // width + 2)
            for j in range(y // width - 1, y // width + 2)
            for a, b in cells.get((source, i, j), ())
        )
    print(f"Overlapping validation tiles: {count}/{len(val)} ({count / len(val):.1%})")
