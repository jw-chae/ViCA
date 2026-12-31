"""One threshold for all products, before and after ViCA.

    python demo.py

scores/*.npz hold the image scores of several detectors and, for every test image, the indices of
its nearest normal images (`neighbors`, computed by nearest_normals in vica.py). The images of
MVTec AD and VisA are in sorted file order, category by category.
"""
from pathlib import Path

import numpy as np

from vica import standardize, top2


def false_positive_rate(scores, label, recall=90):
    """Share of normal images flagged by the highest threshold that finds `recall` percent of the defects."""
    defects = np.sort(scores[label])[::-1]
    threshold = defects[-(-recall * len(defects) // 100) - 1]
    return np.mean(scores[~label] >= threshold)


def auroc(scores, label):
    """Probability that a defect scores higher than a normal image; ties count half."""
    normal, defects = np.sort(scores[~label]), scores[label]
    return np.mean([np.searchsorted(normal, defects, side) for side in ("left", "right")]) / len(normal)


METRICS = {"FPR at 90% recall": false_positive_rate, "AUROC": auroc}


def report(title, detectors, before, after, label, metrics=METRICS):
    """Print each metric (%) before and after calibration. Scores are [images, detectors]."""
    print(f"\n{title:32s}" + "".join(f"{name:>19s}" for name in metrics))
    print(" " * 32 + f"{'before':>11s}{'after':>8s}" * len(metrics))
    rows = [[100 * metric(s, label) for metric in metrics.values() for s in pair] for pair in zip(before.T, after.T)]
    for name, row in zip(detectors, rows):
        print_row(name, row)
    return rows


def print_row(name, row):
    print(f"{name:32s}" + "".join(f"{v:{8 if i % 2 else 11}.2f}" for i, v in enumerate(row)))


def load(name):
    data = np.load(Path(__file__).parent / "scores" / f"{name}.npz")
    before, normal, neighbors = data["test_scores"], data["normal_scores"], data["neighbors"]
    after = np.stack([standardize(t, n, neighbors) for t, n in zip(before.T, normal.T)], axis=1)
    return data, before, after


if __name__ == "__main__":
    rows = []
    for name in ("mvtec", "visa"):
        data, before, after = load(name)
        rows += report(name, data["detectors"], before, after, data["label"])
    print_row("mean of both", np.mean(rows, axis=0))

    data, before, after = load("real_iad")  # five views per item, one score per item
    before, after = (np.stack([top2(s, data["item"]) for s in scores.T], axis=1) for scores in (before, after))
    report("real_iad", data["detectors"], before, after, data["item_label"], {"AUROC": auroc})
