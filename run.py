"""Calibrate detector anomaly scores stored in CSV files using ViCA.

Example:
    python run.py --ref ref.csv --test test.csv --out calibrated.csv
    python run.py --ref ref.csv --test test.csv --item-col item_id --rule top2 --out items.csv

Expected CSV columns:
    `image` (path to image file) and `score` (raw detector anomaly score).
    Optional `--item-col` groups multiple views of the same physical item after calibration.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import calibrate as C
from vica import ViCA


def load_csv(path: Path, image_col: str, score_col: str, item_col: str | None = None):
    images, scores, items = [], [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            images.append(row[image_col])
            scores.append(float(row[score_col]))
            if item_col is not None:
                items.append(row[item_col])
    return images, np.asarray(scores, dtype=np.float64), items if item_col is not None else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", type=Path, required=True, help="CSV of normal training images and reference scores")
    p.add_argument("--test", type=Path, required=True, help="CSV of test images and raw scores")
    p.add_argument("--out", type=Path, required=True, help="Output CSV path")
    p.add_argument("--image-col", default="image")
    p.add_argument("--score-col", default="score")
    p.add_argument("--item-col", default=None, help="Optional item ID column for multi-view pooling")
    p.add_argument("--rule", choices=("top2", "max", "mean"), default="top2")
    p.add_argument("--weighted", action="store_true", help="Use distance-weighted neighbors (Eq. 5)")
    p.add_argument("--dinov2", type=Path, default=None, help="Optional local clone of facebookresearch/dinov2")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    ref_imgs, ref_scores, _ = load_csv(args.ref, args.image_col, args.score_col)
    test_imgs, test_scores, items = load_csv(args.test, args.image_col, args.score_col, args.item_col)

    calibrator = ViCA(dinov2=args.dinov2, batch_size=args.batch_size).fit(ref_imgs, ref_scores)
    cal_scores = calibrator.calibrate(test_imgs, test_scores, weighted=args.weighted)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if items is not None:
            unique_ids, pooled = C.pool_views(cal_scores, np.asarray(items), rule=args.rule)
            writer.writerow([args.item_col, "score"])
            for uid, sc in zip(unique_ids, pooled):
                writer.writerow([uid, f"{sc:.8f}"])
        else:
            writer.writerow([args.image_col, "raw_score", "vica_score"])
            for img, rs, cs in zip(test_imgs, test_scores, cal_scores):
                writer.writerow([img, f"{rs:.8f}", f"{cs:.8f}"])
    print(f"Wrote calibrated scores to {args.out}")


if __name__ == "__main__":
    main()
