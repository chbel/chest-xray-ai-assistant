"""YOLO label geometry (NumPy only)."""

from __future__ import annotations

import os

import numpy as np


def crop_labels(labels: np.ndarray, size: tuple[int, int], box, min_visible: float = 0.5) -> np.ndarray:
    """Map YOLO labels [cls, cx, cy, w, h] (normalised) from the full image to a crop.

    `size` is (height, width) and `box` is (y0, y1, x0, x1). Boxes are clipped to the crop and
    dropped when less than `min_visible` of their area remains.
    """
    h, w = size
    y0, y1, x0, x1 = box
    out = []
    for c, cx, cy, bw, bh in labels:
        l0, r0, t0, b0 = (cx - bw / 2) * w, (cx + bw / 2) * w, (cy - bh / 2) * h, (cy + bh / 2) * h
        left, right, top, bottom = max(l0, x0), min(r0, x1), max(t0, y0), min(b0, y1)
        area = max(0.0, right - left) * max(0.0, bottom - top)
        if area <= 0 or area < min_visible * (r0 - l0) * (b0 - t0):
            continue
        cw, ch = x1 - x0, y1 - y0
        out.append([c, ((left + right) / 2 - x0) / cw, ((top + bottom) / 2 - y0) / ch,
                    (right - left) / cw, (bottom - top) / ch])
    return np.array(out, dtype=float).reshape(-1, 5)


def read_labels(path: str) -> np.ndarray:
    if not os.path.exists(path):
        return np.zeros((0, 5))
    with open(path) as f:
        rows = [[float(v) for v in line.split()[:5]] for line in f if line.strip()]
    return np.array(rows, dtype=float).reshape(-1, 5)
