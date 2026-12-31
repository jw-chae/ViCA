<div align="center">

<img src="assets/banner.webp" alt="ViCA: View and Category Alignment" width="100%">

### <ins>Vi</ins>ew and <ins>C</ins>ategory <ins>A</ins>lignment

**Put the scores of any anomaly detector on one scale, so that one threshold fits all products and camera views.**

[Highlights](#-highlights) •
[Quick start](#-quick-start) •
[Your own detector](#-use-it-with-your-own-detector) •
[Results](#-results) •
[How it works](#-how-it-works) •
[Citation](#-citation)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Demo](https://img.shields.io/badge/Demo-CPU-013243?style=for-the-badge)](#-quick-start)
[![Labels](https://img.shields.io/badge/Labels-none-8B7BFF?style=for-the-badge)](#-how-it-works)
[![Paper](https://img.shields.io/badge/Paper-arXiv_soon-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](#-citation)
[![License](https://img.shields.io/badge/License-Apache_2.0-4F8DFF?style=for-the-badge)](LICENSE)

<br>

<img src="assets/demo.webp" alt="Scores of all VisA test images before and after ViCA, with one threshold for twelve products" width="100%">

<sub>Every dot is one VisA test image, scored by ProCon with DINOv3 ViT-B/16. Before ViCA, each product has its own score range and normal boards and gums end up above the threshold (yellow). After ViCA, the ranges line up.</sub>

</div>

<br>

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🎚️ One threshold for the whole line
With a single threshold that finds 90% of the defects, the share of flagged normal images falls **from 28.2% to 13.0%**, averaged over seven detectors on MVTec AD and VisA (ProCon with five encoders, Dinomaly and INP-Former).

</td>
<td width="50%" valign="top">

### 🔌 Works with any detector
ViCA needs image scores and the images. Memory-based or trained, **the detector stays as it is**.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🏷️ No labels
No product, camera or defect labels. On multi-view Real-IAD, ViCA **matches standardization that knows both the product and the camera**.

</td>
<td width="50%" valign="top">

### ⚡ Almost no extra time
Calibrating an image takes **one matrix-vector product and one partial sort**. The demo runs on a CPU in seconds.

</td>
</tr>
</table>

## 🚀 Quick start

```bash
git clone https://github.com/jw-chae/ViCA.git && cd ViCA
pip install numpy          # enough for the demo
python demo.py             # CPU, a few seconds
```

The repository ships the image scores of all detectors on MVTec AD, VisA and Real-IAD, so the demo reproduces the results below without images or a GPU.

<details>
<summary><b>Output of the demo</b></summary>
<br>

```
mvtec                             FPR at 90% recall              AUROC
                                     before   after     before   after
ProCon, DINOv2 ViT-B/14               11.13    3.85      95.99   97.36
ProCon, DINOv3 ViT-B/16               16.06    7.49      95.64   97.14
ProCon, CLIP ViT-B/16                 41.76   10.71      90.14   96.20
ProCon, supervised ViT-B/16           51.39   15.20      86.13   94.89
ProCon, WideResNet-50                 45.18   20.34      88.78   93.64
Dinomaly, DINOv2 ViT-B/14              0.86    1.07      98.24   98.90
INP-Former, DINOv2 ViT-B/14            1.07    0.86      97.82   99.16

visa                              FPR at 90% recall              AUROC
                                     before   after     before   after
ProCon, DINOv2 ViT-B/14               20.17   11.33      93.32   95.96
ProCon, DINOv3 ViT-B/16               22.35   11.33      92.85   96.11
ProCon, CLIP ViT-B/16                 45.74   20.06      87.51   93.52
ProCon, supervised ViT-B/16           64.86   23.80      83.08   92.01
ProCon, WideResNet-50                 46.57   45.95      82.33   84.77
Dinomaly, DINOv2 ViT-B/14             12.58    4.47      95.80   98.26
INP-Former, DINOv2 ViT-B/14           14.86    5.20      95.55   98.06
mean of both                          28.18   12.98      91.66   95.43

real_iad                                      AUROC
                                     before   after
ProCon, DINOv2 ViT-B/14               92.61   96.91
PatchCore, WideResNet-50              90.58   95.55
AnomalyDINO, DINOv2 ViT-B/14          93.85   96.43
Patch 1-NN, CLIP ViT-B/16             84.63   91.93
ProCon 896 px, DINOv2 ViT-B/14        92.52   97.16
Dinomaly, DINOv2 ViT-B/14             87.16   94.20
```

</details>

## 🔌 Use it with your own detector

```python
from vica import ViCA

vica = ViCA().fit(normal_paths, normal_scores)
calibrated = vica.calibrate(test_paths, test_scores)
```

Scores are arrays of shape `[images]` or `[images, detectors]`. A matrix of image features, one row per image, can be passed instead of the paths. For items seen in several views, `top2(calibrated, item)` returns one score per item.

**From the command line**, with a table of scores:

```bash
pip install -r requirements.txt
python run.py --data <root> --scores scores.csv --out calibrated.csv
```

```
path,my_detector
bottle/train/good/000.png,0.6374
bottle/test/good/000.png,0.6480
bottle/test/broken_large/000.png,0.8150
```

Images in a `train` folder are the normal images. If the test images are in MVTec-style folders (`test/good`, `test/<defect>`), the command also prints the metrics before and after calibration. With the stored detector scores, it gives the same MVTec AD and VisA values as the demo.

> [!IMPORTANT]
> The detector has to score the normal training images as well. If it keeps normal images in a memory, leave the image itself out of the memory when you score it, and with several views per item leave out all views of that item.

<details>
<summary><b>Image features and offline use</b></summary>
<br>

The features come from a frozen DINOv2 ViT-B/14, which `torch.hub` downloads on first use. For offline use, pass a clone of [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) with `--dinov2` and put `dinov2_vitb14_pretrain.pth` in `~/.cache/torch/hub/checkpoints`. The features of all MVTec AD images take 1.5 minutes and those of VisA 3.5 minutes on one RTX 4090 with PyTorch 2.5.1.

</details>

## 🏆 Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fpr-dark.svg">
  <img src="assets/fpr-light.svg" alt="False positive rate at 90% recall before and after ViCA for seven detectors on MVTec AD and VisA" width="100%">
</picture>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/realiad-dark.svg">
  <img src="assets/realiad-light.svg" alt="Product AUROC on Real-IAD before and after ViCA for six detectors" width="100%">
</picture>

<br>

<details open>
<summary><b>All image metrics, before → after ViCA (%)</b></summary>
<br>

**MVTec AD, all 15 products pooled**

| Detector | Encoder | Input | AUROC | AP | F1 |
|:--|:--|:-:|:-:|:-:|:-:|
| ProCon | DINOv2 ViT-B/14 | 392 | 95.99 → **97.36** | 98.61 → **99.07** | 93.01 → **95.15** |
| ProCon | DINOv3 ViT-B/16 | 448 | 95.64 → **97.14** | 98.45 → **99.00** | 92.39 → **94.50** |
| ProCon | CLIP ViT-B/16 | 448 | 90.14 → **96.20** | 96.44 → **98.65** | 89.19 → **93.52** |
| ProCon | ViT-B/16, supervised on ImageNet | 448 | 86.13 → **94.89** | 95.02 → **98.22** | 87.81 → **92.12** |
| ProCon | WideResNet-50, supervised on ImageNet | 224 | 88.78 → **93.64** | 96.06 → **97.66** | 87.28 → **91.56** |
| Dinomaly | DINOv2 ViT-B/14 with registers | 392 | 98.24 → **98.90** | 99.41 → **99.62** | 96.30 → **97.33** |
| INP-Former | DINOv2 ViT-B/14 with registers | 392 | 97.82 → **99.16** | 99.27 → **99.71** | 95.97 → **97.46** |

**VisA, all 12 products pooled**

| Detector | Encoder | Input | AUROC | AP | F1 |
|:--|:--|:-:|:-:|:-:|:-:|
| ProCon | DINOv2 ViT-B/14 | 392 | 93.32 → **95.96** | 95.01 → **96.46** | 87.60 → **90.94** |
| ProCon | DINOv3 ViT-B/16 | 448 | 92.85 → **96.11** | 94.97 → **96.86** | 86.85 → **90.77** |
| ProCon | CLIP ViT-B/16 | 448 | 87.51 → **93.52** | 91.42 → **95.04** | 81.94 → **87.48** |
| ProCon | ViT-B/16, supervised on ImageNet | 448 | 83.08 → **92.01** | 88.43 → **93.86** | 77.52 → **86.58** |
| ProCon | WideResNet-50, supervised on ImageNet | 224 | 82.33 → **84.77** | 85.65 → **88.36** | 79.23 → **79.63** |
| Dinomaly | DINOv2 ViT-B/14 with registers | 392 | 95.80 → **98.26** | 96.94 → **98.58** | 90.23 → **94.29** |
| INP-Former | DINOv2 ViT-B/14 with registers | 392 | 95.55 → **98.06** | 96.78 → **98.41** | 89.85 → **93.54** |

**Real-IAD, all 20 products and five views pooled, one score per item**

| Detector | Encoder | Input | AUROC | AP | F1 |
|:--|:--|:-:|:-:|:-:|:-:|
| ProCon | DINOv2 ViT-B/14 | 392 | 92.61 → **96.91** | 95.88 → **98.49** | 91.01 → **93.86** |
| PatchCore | WideResNet-50, supervised on ImageNet | 224 | 90.58 → **95.55** | 94.62 → **97.90** | 90.08 → **92.32** |
| AnomalyDINO | DINOv2 ViT-B/14 | 448 | 93.85 → **96.43** | 96.78 → **98.26** | 91.60 → **93.39** |
| Patch 1-NN | CLIP ViT-B/16 | 224 | 84.63 → **91.93** | 91.60 → **96.35** | 85.77 → **88.60** |
| ProCon | DINOv2 ViT-B/14 | 896 | 92.52 → **97.16** | 96.01 → **98.58** | 90.67 → **94.20** |
| Dinomaly | DINOv2 ViT-B/14 with registers | 392 | 87.16 → **94.20** | 93.77 → **97.24** | 86.07 → **90.83** |

</details>

<sub>*Detector* is the method that gives the raw score, *Encoder* its frozen backbone and *Input* the side length of the image in pixels. On MVTec AD and VisA, [ProCon](https://arxiv.org/abs/2607.04894) scores patches with one memory shared by all products, so its five rows differ only in the encoder, and Dinomaly and INP-Former are each one model trained on all products. On Real-IAD, Dinomaly is one model for all products and the others keep one memory per product. Patch 1-NN is the distance to the nearest normal patch. The false positive rate is the share of normal images above the highest threshold that finds 90% of the defects.</sub>

## 🧠 How it works

**Same raw score, opposite items.** A detector gives a defective piece of leather and a normal toothbrush almost the same score. No threshold can separate them until each score is compared with what is normal for that kind of image.

<img src="assets/pair.webp" alt="A defective leather and a normal toothbrush have raw scores 0.6954 and 0.6956, and 5.44 and 0.44 after ViCA" width="100%">

<sub>MVTec AD, ProCon with DINOv2 ViT-B/14, one memory for all 15 products.</sub>

<br>

**What score would the detector give this item if it were normal?** Similar-looking normal images know the answer, because they usually show the same product from a similar angle.

1. **Describe.** A frozen DINOv2 turns each image into one feature vector, averaged on a 2 × 2 grid so that the pose is kept.
2. **Look up.** For a test image, ViCA retrieves the most similar normal training images, up to 200.
3. **Standardize.** It subtracts the mean of their scores and divides by their standard deviation. The result means the same for every product and every view.

<div align="center">
<img src="assets/method.webp" alt="ViCA overview" width="100%">
</div>

<br>

| File | Content |
|:--|:--|
| [`vica.py`](vica.py) | the method: features, nearest normal images, standardization, pooling of views |
| [`demo.py`](demo.py), [`scores/`](scores) | results on stored scores of MVTec AD, VisA and Real-IAD |
| [`run.py`](run.py) | calibration of your own scores, starting from the images |

## 📝 Citation

```bibtex
@misc{chae2027vica,
  title  = {{ViCA}: Calibrating Anomaly Scores Across Views and Products Without Labels},
  author = {Chae, Joongwon and Luo, Lihui and Liu, Yang and Cai, Yiyi and Liu, Roger Guangxuan and
            Li, Wenjie and Qin, Peiwu and Chae, Ilmoon and Wang, Runming},
  year   = {2027},
  note   = {Preprint}
}
```

## 🙏 Acknowledgements and license

Code: [Apache License 2.0](LICENSE). The features come from [DINOv2](https://github.com/facebookresearch/dinov2). The pictures in `assets/` are derived from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (CC BY-NC-SA 4.0), [VisA](https://github.com/amazon-science/spot-diff) (CC BY 4.0) and [Real-IAD](https://realiad4ad.github.io/Real-IAD/), and keep the licence of their dataset.
