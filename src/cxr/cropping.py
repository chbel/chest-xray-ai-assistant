"""Pure NumPy helpers to keep only the region of interest (lungs + heart)."""

from __future__ import annotations

import numpy as np

Box = tuple[int, int, int, int]  # (y0, y1, x0, x1)


def mask_to_crop(
    gray: np.ndarray,
    mask: np.ndarray | None,
    margin: float = 0.05,
    min_area_frac: float = 0.05,
) -> tuple[np.ndarray, Box | None]:
    """Black out pixels outside `mask`, then crop to the mask bounding box (+ margin).

    Returns (image, box). If the mask is missing or too small (segmentation failed),
    the full image is returned unchanged and box is None.
    """
    if gray.ndim != 2:
        raise ValueError("gray must be a 2-D array")
    h, w = gray.shape
    if mask is None or mask.shape != gray.shape or mask.sum() < min_area_frac * h * w:
        return gray.copy(), None

    ys, xs = np.where(mask)
    my, mx = int(margin * h), int(margin * w)
    y0, y1 = max(0, int(ys.min()) - my), min(h, int(ys.max()) + 1 + my)
    x0, x1 = max(0, int(xs.min()) - mx), min(w, int(xs.max()) + 1 + mx)
    masked = np.where(mask, gray, 0).astype(np.uint8)
    return masked[y0:y1, x0:x1], (y0, y1, x0, x1)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE (Contrast Limited Adaptive Histogram Equalization): local contrast boost
    that makes lung textures more visible without blowing out bright areas."""
    import cv2

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(gray.astype(np.uint8))
