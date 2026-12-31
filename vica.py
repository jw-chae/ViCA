"""ViCA (View and Category Alignment): calibrate anomaly scores with similar normal images.

    vica = ViCA().fit(normal_images, normal_scores)
    calibrated = vica.calibrate(test_images, test_scores)

The scores may come from any detector. Images are given as file paths or as a feature matrix.
No product, camera or defect label is used, and the detector is not changed.

If the detector keeps normal images in a memory, compute the score of a normal image without
that image in the memory (and without the other views of the same item, if there are several).
Otherwise the image finds itself and its score is too low.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

EPS = 1e-12


class ViCA:
    def __init__(self, dinov2=None, device=None):
        """`dinov2` is a local clone of facebookresearch/dinov2. Without it torch.hub downloads the code."""
        self.dinov2, self.device, self.encoder = dinov2, device, None

    def fit(self, normal_images, normal_scores):
        self.normal_features, self.normal_scores = self.features(normal_images), normal_scores
        return self

    def calibrate(self, test_images, test_scores):
        neighbors = nearest_normals(self.features(test_images), self.normal_features)
        return standardize(test_scores, self.normal_scores, neighbors)

    def features(self, images, batch=64):
        """Unit-length features [images, 3072]: DINOv2 ViT-B/14 patch tokens averaged on a 2x2 grid."""
        if isinstance(images, np.ndarray) and images.ndim == 2:
            images = images.astype(np.float32)
            return images / np.linalg.norm(images, axis=1, keepdims=True)
        import torch
        import torch.nn.functional as F
        if self.encoder is None:
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.encoder = torch.hub.load(self.dinov2 or "facebookresearch/dinov2", "dinov2_vitb14",
                                          source="local" if self.dinov2 else "github").eval().to(self.device)
        mean, std = torch.tensor([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]], device=self.device)
        out = []
        with torch.inference_mode(), ThreadPoolExecutor(8) as pool:
            for i in range(0, len(images), batch):
                x = torch.from_numpy(np.stack(list(pool.map(load_image, images[i:i + batch])))).to(self.device)
                x = ((x.float() / 255 - mean) / std).permute(0, 3, 1, 2)
                tokens = self.encoder.forward_features(x)["x_norm_patchtokens"]
                cells = F.adaptive_avg_pool2d(tokens.transpose(1, 2).unflatten(2, (28, 28)), 2)
                out.append(F.normalize(cells.permute(0, 2, 3, 1).flatten(1), dim=1).cpu().numpy())
        # Half precision as in the paper's experiments. The rounding decides between almost equally similar images.
        return np.concatenate(out).astype(np.float16).astype(np.float32)


def load_image(path):
    """Resize to 448 x 448 and keep the central 392 x 392 pixels."""
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)
    return np.array(image.crop((28, 28, 420, 420)))


def nearest_normals(test_features, normal_features):
    """Indices [T, M] of the M normal images with the highest cosine similarity to each test image."""
    n = len(normal_features)
    m = min(n, 200, max(16, round(0.2 * n)))
    parts = np.array_split(test_features, len(test_features) // 2000 + 1)
    return np.concatenate([np.argpartition(-(part @ normal_features.T), m - 1, axis=1)[:, :m] for part in parts])


def standardize(test_scores, normal_scores, neighbors):
    """Subtract the mean of the neighbors' normal scores and divide by their standard deviation.

    Scores are [images] or [images, detectors]."""
    local = np.asarray(normal_scores, float)[neighbors]
    return (np.asarray(test_scores, float) - local.mean(1)) / np.maximum(local.std(1), EPS)


def top2(scores, item):
    """Score of an item seen in two or more views: the mean of its two highest view scores.

    `item` holds the item index 0, 1, ... of every image."""
    order = np.lexsort((scores, item))                              # items together, highest view last
    last = np.flatnonzero(np.diff(np.asarray(item)[order], append=-1))
    scores = np.asarray(scores)[order]
    return (scores[last] + scores[last - 1]) / 2
