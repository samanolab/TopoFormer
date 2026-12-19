"""Extract the native PH maps and global vector for one local image."""
import argparse
import hashlib

import cv2
import gudhi
import numpy as np

from ph import GV_DIM, WINDOWS
from ph.features import extract

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=("briancancer", "crc"))
parser.add_argument("image")
args = parser.parse_args()
if gudhi.__version__ != "3.10.0":
    parser.error("Use the GUDHI 3.10.0 environment in reproducibility/requirements.lock")
image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
if image is None:
    parser.error("Could not read the input image")

size, threshold = (128, 200) if args.dataset == "briancancer" else (224, 180)
maps, vector = extract(image, args.dataset, threshold)
shapes = [(400, size // width, size // width) for width in WINDOWS] + [(GV_DIM,)]
for name, array, shape in zip(("L0", "L1", "L2", "L3", "GV"), [*maps, vector], shapes, strict=True):
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {name} representation")
    print(name, shape, array.dtype, hashlib.sha256(array.tobytes()).hexdigest())
