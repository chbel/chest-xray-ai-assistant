"""Lung + heart segmentation with a pretrained TorchXRayVision PSPNet."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .cropping import apply_clahe, mask_to_crop


class LungSegmenter:
    """Produces a boolean mask of the lungs (and optionally the heart)."""

    def __init__(self, device: str = "cuda", keep_heart: bool = True, threshold: float = 0.5):
        import torchxrayvision as xrv

        self._xrv = xrv
        self.device = device
        self.threshold = threshold
        self.model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        targets = ["Left Lung", "Right Lung"] + (["Heart"] if keep_heart else [])
        self.idx = [self.model.targets.index(t) for t in targets]

    @torch.no_grad()
    def mask(self, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        x = torch.from_numpy(self._xrv.datasets.normalize(gray.astype(np.float32), 255))[None, None]
        x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False).to(self.device)
        prob = torch.sigmoid(self.model(x))[0, self.idx]
        m = (prob > self.threshold).any(0).float()[None, None]
        return F.interpolate(m, size=(h, w), mode="nearest")[0, 0].cpu().numpy().astype(bool)


def prepare_input(
    pil_img: Image.Image, segmenter: LungSegmenter, margin: float = 0.05, use_clahe: bool = True
) -> tuple[Image.Image, bool]:
    """The ONE preprocessing function used for training AND inference.

    Returns (lung-only grayscale crop, segmentation_ok).
    """
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    crop, box = mask_to_crop(gray, segmenter.mask(gray), margin=margin)
    if use_clahe:
        crop = apply_clahe(crop)
    return Image.fromarray(crop), box is not None
