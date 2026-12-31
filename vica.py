"""ViCA feature extractor (frozen DINOv2-B/14 2x2 spatial grid) and calibrator."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import calibrate as C


class _ImageDataset(Dataset):
    def __init__(self, paths: Sequence[str | Path], tf: transforms.Compose) -> None:
        self.paths = [str(p) for p in paths]
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB"))


class ViCA:
    """Extract 2x2 pooled DINOv2-B/14 features and calibrate scalar anomaly scores."""

    def __init__(
        self,
        dinov2: str | Path | None = None,
        device: str | torch.device | None = None,
        batch_size: int = 64,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.model = torch.hub.load(
            str(dinov2) if dinov2 else "facebookresearch/dinov2",
            "dinov2_vitb14",
            source="local" if dinov2 else "github",
        ).eval().to(self.device)
        self.tf = transforms.Compose([
            transforms.Resize((448, 448), antialias=True),
            transforms.CenterCrop(392),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.ref_features: np.ndarray | None = None
        self.ref_scores: np.ndarray | None = None

    @torch.inference_mode()
    def extract_features(self, paths: Sequence[str | Path]) -> np.ndarray:
        """Return unit-length `(N, 3072)` spatial-grid descriptors for a list of images."""
        dl = DataLoader(_ImageDataset(paths, self.tf), batch_size=self.batch_size, shuffle=False, num_workers=0)
        out = []
        for xb in dl:
            xb = xb.to(self.device)
            b = xb.shape[0]
            fd = self.model.forward_features(xb)
            ptoks = fd["x_norm_patchtokens"].float()
            g = int(round(ptoks.shape[1] ** 0.5))
            grid = ptoks.view(b, g, g, -1).permute(0, 3, 1, 2)
            p2 = F.adaptive_avg_pool2d(grid, (2, 2)).permute(0, 2, 3, 1).reshape(b, -1)
            out.append(F.normalize(p2, p=2, dim=-1).cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)

    def fit(self, ref_images: Sequence[str | Path], ref_scores: np.ndarray) -> "ViCA":
        """Store normal reference descriptors and detector scores."""
        self.ref_features = self.extract_features(ref_images)
        self.ref_scores = np.asarray(ref_scores, dtype=np.float64)
        return self

    def calibrate(
        self,
        test_images: Sequence[str | Path],
        test_scores: np.ndarray,
        m: int | None = None,
        weighted: bool = False,
        bandwidth_k: int = 16,
    ) -> np.ndarray:
        """Calibrate test image scores without product or camera labels."""
        if self.ref_features is None or self.ref_scores is None:
            raise RuntimeError("Call fit() before calibrate().")
        te_features = self.extract_features(test_images)
        return C.vica(
            test_scores, self.ref_scores, te_features, self.ref_features,
            m=m, weighted=weighted, bandwidth_k=bandwidth_k,
        )

    def calibrate_items(
        self,
        test_images: Sequence[str | Path],
        test_scores: np.ndarray,
        item_ids: Sequence[str],
        rule: str = "top2",
        weighted: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calibrate view scores and pool them into one score per physical item."""
        cal = self.calibrate(test_images, test_scores, weighted=weighted)
        return C.pool_views(cal, np.asarray(item_ids), rule=rule)
