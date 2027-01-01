"""Region-of-interest helpers (NumPy + OpenCV): mask clean-up, cropping, CLAHE, background."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # (y0, y1, x0, x1)

# Neutral grey used outside the lungs. It maps to ~0 in the TorchXRayVision range [-1024, 1024].
BACKGROUND = 128


def clean_mask(mask: np.ndarray, min_component: float = 0.1, dilate_frac: float = 0.01) -> np.ndarray:
    """Remove fragments, fill holes, smooth the contour and add a thin safety border.

    Dense consolidations can punch holes in a lung segmentation. Without this step the diseased
    area would be removed from the input, and the damaged outline itself would reveal the label.
    """
    if not mask.any():
        return mask.astype(bool)
    size = max(mask.shape)
    k = max(3, int(0.03 * size) | 1)
    closed = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    areas = [cv2.contourArea(c) for c in contours]
    keep = [c for c, a in zip(contours, areas, strict=True) if a >= min_component * max(areas)]
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, keep, -1, 1, thickness=cv2.FILLED)
    d = int(dilate_frac * size)
    if d > 0:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    return out.astype(bool)


def mask_box(mask: np.ndarray | None, margin: float = 0.05, min_area_frac: float = 0.05) -> Box | None:
    """Bounding box of the mask plus a margin, or None when the segmentation is unusable."""
    if mask is None or mask.sum() < min_area_frac * mask.size:
        return None
    h, w = mask.shape
    ys, xs = np.where(mask)
    my, mx = int(margin * h), int(margin * w)
    return (
        max(0, int(ys.min()) - my),
        min(h, int(ys.max()) + 1 + my),
        max(0, int(xs.min()) - mx),
        min(w, int(xs.max()) + 1 + mx),
    )


def pad_square(arr: np.ndarray, value: int = 0) -> np.ndarray:
    """Centre the array on a square canvas so that resizing does not distort the anatomy."""
    h, w = arr.shape
    s = max(h, w)
    out = np.full((s, s), value, dtype=arr.dtype)
    y, x = (s - h) // 2, (s - w) // 2
    out[y : y + h, x : x + w] = arr
    return out


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization: local contrast boost of lung texture."""
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(gray.astype(np.uint8))


def roi_crop(
    gray: np.ndarray, mask: np.ndarray | None, margin: float = 0.05, use_clahe: bool = True
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return (square crop, square mask, segmentation_ok).

    CLAHE runs on the real radiograph *before* masking, so the local histograms are never
    computed on artificial background. Pixels outside the mask are set to a neutral grey.
    If the segmentation is unusable, the full image is returned with a full mask.
    """
    if gray.ndim != 2:
        raise ValueError("gray must be a 2-D array")
    box = mask_box(mask, margin)
    if box is None:
        crop, m = gray, np.ones(gray.shape, dtype=bool)
    else:
        y0, y1, x0, x1 = box
        crop, m = gray[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(bool)
    if use_clahe:
        crop = apply_clahe(crop)
    crop = np.where(m, crop, BACKGROUND).astype(np.uint8)
    return pad_square(crop, BACKGROUND), pad_square(m.astype(np.uint8), 0).astype(bool), box is not None
