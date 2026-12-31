"""Calibrate the scores of your own detector.

    python run.py --data <root> --scores scores.csv --out calibrated.csv

scores.csv has the columns `path` (relative to <root>) and one or more columns of anomaly scores,
one per detector. Images in a folder named train are the normal images, all others are test images.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from demo import report
from vica import ViCA

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="folder that holds the images")
    parser.add_argument("--scores", required=True, help="csv file: path,<detector>,...")
    parser.add_argument("--out", default="calibrated.csv", help="calibrated scores of the test images")
    parser.add_argument("--dinov2", help="local clone of facebookresearch/dinov2 (default: torch.hub)")
    args = parser.parse_args()

    with open(args.scores, newline="") as f:
        header, *rows = csv.reader(f)
    normal = [r for r in rows if "train" in Path(r[0]).parts]
    test = [r for r in rows if "train" not in Path(r[0]).parts]
    raw = np.array([r[1:] for r in test], float)

    vica = ViCA(args.dinov2).fit([args.data / r[0] for r in normal], np.array([r[1:] for r in normal], float))
    calibrated = vica.calibrate([args.data / r[0] for r in test], raw)

    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows([header] + [[r[0], *s] for r, s in zip(test, calibrated)])
    print(f"{len(normal)} normal and {len(test)} test images, calibrated scores in {args.out}")

    # In MVTec-style folders the name of the parent folder tells which test images are normal.
    label = np.array([Path(r[0]).parent.name != "good" for r in test])
    if label.any() and not label.all():
        report("detector", header[1:], raw, calibrated, label)
