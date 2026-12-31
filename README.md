# ViCA: Calibrating Anomaly Scores Across Views and Products Without Labels

Anomaly detectors trained or evaluated across multiple products and viewing angles produce scores
whose normal ranges shift by product type and camera viewpoint. Setting one shared threshold on
raw scores therefore flags normal items of high-baseline products or views while missing defects on
low-baseline ones.

ViCA calibrates each test image's anomaly score without retraining the detector or using product
or camera labels. It retrieves the *M* visually closest normal training images using frozen
DINOv2-B/14 `2x2` spatial-grid features and standardizes the test score with their mean and
standard deviation (local z-score).

This repository contains

| File | Content |
|---|---|
| `calibrate.py` | neighborhood retrieval, uniform and distance-weighted ViCA, multi-view pooling (`top2`, `max`, `mean`), AUROC/AP/F1/FPR@recall, and Eq. (1) pair decomposition (NumPy and SciPy only) |
| `demo.py`, `scores/` | reproduces Table 3, Table 4 (MVTec AD / VisA), Eq. (1), and FPR@90% recall across all 14 MVTec AD and VisA configurations on CPU |
| `vica.py` | PyTorch wrapper extracting frozen DINOv2-B/14 `2x2` spatial-grid descriptors and calibrating image or multi-view item scores |
| `run.py` | CLI to calibrate anomaly scores stored in CSV files |

## Install

```bash
pip install -r requirements.txt     # numpy and scipy are enough for the demo
```

## Demo (CPU, ~2 seconds)

```bash
python demo.py
```

```
=== MVTEC (pooled across 15 categories) ===
Detector     | Baseline (AUC/AP/F1)   | ViCA (AUC/AP/F1)       | Weighted | Label    | FPR@90 (raw->ViCA)
---------------------------------------------------------------------------------------------------------
DINOv2       |  95.99 / 98.61 / 93.01 |  97.36 / 99.07 / 95.15 |    97.91 |    97.86 | 11.13% ->  3.85%
DINOv3       |  95.64 / 98.45 / 92.39 |  97.14 / 99.00 / 94.50 |    97.84 |    97.65 | 16.06% ->  7.49%
CLIP         |  90.14 / 96.44 / 89.19 |  96.20 / 98.65 / 93.52 |    96.59 |    96.72 | 41.76% -> 10.71%
Supervised   |  86.13 / 95.02 / 87.81 |  94.89 / 98.22 / 92.12 |    95.79 |    95.52 | 51.39% -> 15.20%
WRN50        |  88.78 / 96.06 / 87.28 |  93.64 / 97.66 / 91.56 |    94.06 |    93.99 | 45.18% -> 20.34%
Dinomaly     |  98.24 / 99.41 / 96.30 |  98.90 / 99.62 / 97.33 |    98.89 |    98.93 |  0.86% ->  1.07%
INP-Former   |  97.82 / 99.27 / 95.97 |  99.16 / 99.71 / 97.46 |    99.17 |    99.19 |  1.07% ->  0.86%
Mean AUROC: ViCA=96.76%, ViCA-weighted=97.18%
Eq. (1) Dinomaly: within-pair share w=6.7%, A_in/A_cross 99.53/98.15% -> 99.54/98.85%

=== VISA (pooled across 12 categories) ===
Detector     | Baseline (AUC/AP/F1)   | ViCA (AUC/AP/F1)       | Weighted | Label    | FPR@90 (raw->ViCA)
---------------------------------------------------------------------------------------------------------
DINOv2       |  93.32 / 95.01 / 87.60 |  95.96 / 96.46 / 90.94 |    96.00 |    96.03 | 20.17% -> 11.33%
DINOv3       |  92.85 / 94.97 / 86.85 |  96.11 / 96.86 / 90.77 |    96.13 |    96.14 | 22.35% -> 11.33%
CLIP         |  87.51 / 91.42 / 81.94 |  93.52 / 95.04 / 87.48 |    93.56 |    93.72 | 45.74% -> 20.06%
Supervised   |  83.08 / 88.43 / 77.52 |  92.01 / 93.86 / 86.58 |    92.04 |    92.43 | 64.86% -> 23.80%
WRN50        |  82.33 / 85.65 / 79.23 |  84.77 / 88.37 / 79.63 |    84.74 |    85.29 | 46.57% -> 45.95%
Dinomaly     |  95.80 / 96.94 / 90.23 |  98.26 / 98.58 / 94.29 |    98.26 |    98.24 | 12.58% ->  4.47%
INP-Former   |  95.55 / 96.78 / 89.85 |  98.06 / 98.41 / 93.54 |    98.06 |    98.01 | 14.86% ->  5.20%
Mean AUROC: ViCA=94.10%, ViCA-weighted=94.11%
Eq. (1) Dinomaly: within-pair share w=8.3%, A_in/A_cross 98.59/95.54% -> 98.45/98.25%

=== SUMMARY ACROSS ALL 14 SETTINGS (MVTec AD + VisA) ===
Mean FPR@90% recall: Baseline 28.18% -> ViCA 12.98% (product label: 12.41%), reduced in 13/14 settings
```

To calibrate your own anomaly scores with pre-extracted unit-norm image features:

```python
from calibrate import vica, pool_views

# Uniform neighborhood (default) or distance-weighted neighbors (weighted=True)
calibrated = vica(test_scores, ref_scores, test_features, ref_features, weighted=False)

# Optional multi-view pooling by physical item ID ("top2", "max", or "mean")
item_ids_unique, item_scores = pool_views(calibrated, item_ids, rule="top2")
```

## Feature Extraction & CLI

`vica.py` and `run.py` extract frozen DINOv2-B/14 `2x2` spatial-grid descriptors (`3,072`-d, L2-normalized) via `torch.hub`. For offline use, pass a local clone of [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) with `--dinov2`.

```bash
# Single-image calibration
python run.py --ref ref.csv --test test.csv --out calibrated.csv

# Multi-view calibration followed by Top2 item pooling
python run.py --ref ref.csv --test test.csv --item-col item_id --rule top2 --out items.csv
```

Each input CSV requires `image` (path to the image file) and `score` (raw detector score). For memory-based detectors, reference scores on normal training images should exclude the image itself (or all views of the same physical item in multi-view datasets) to prevent self-matching.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Citation

```bibtex
@misc{chae2027vica,
  title  = {ViCA: Calibrating Anomaly Scores Across Views and Products Without Labels},
  author = {Chae, Joongwon and Luo, Lihui and Liu, Yang and Cai, Yiyi and Liu, Roger Guangxuan and Li, Wenjie and Qin, Peiwu and Chae, Ilmoon and Wang, Runming},
  year   = {2027},
  howpublished = {Preprint},
  url    = {https://github.com/jw-chae/ViCA}
}
```
